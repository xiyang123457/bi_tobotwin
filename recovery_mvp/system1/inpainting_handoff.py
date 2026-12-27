"""System 1 异构控制器无缝交接（inpainting_handoff.py，v1.1 时间轴精确对齐）。

严格区分 G2/G3 与 G4 的唯一代码开关 handoff_mode：
1. handoff_mode == "hard_cut"（仅用于 G2、G3）：
   清空旧 action_queue -> 用恢复末帧静态复制填满 obs_buffer -> 从纯噪声采样新 Action Chunk；
2. handoff_mode == "inpainting"（仅用于 G4，时间轴精确对齐冻结 DP 的 n_obs_steps）：
   - 保持原语执行期间每步推入的真实连续 obs_buffer（严禁清空或静态复制）；
   - 对齐 FrozenDPRunner 的正常输出切片起点 start = n_obs_steps - 1：
     * 历史索引 [0 .. start-1] 锚定为原语末尾已执行的最近 start 步真实动作（全 14 维权重 1.0）；
     * 当前及后续过渡索引 [start .. k_prefix-1] 仅对 12 维非夹爪臂关节施加递减软掩码引导
       （默认 w=[1.0, 0.75, 0.50, 0.25]），使首步输出与原语末步/当前真实 qpos 连续衔接；
     * 严禁对夹爪通道 [6, 13] 在未来步做非法中间值软插值，避免破坏抓持状态；
   - 去噪完成后严格从 start（而非跳前 k_prefix 步）连续切片执行 n_action_steps 步！
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Sequence

import numpy as np
import torch

from .frozen_dp_runner import FrozenDPRunner

HandoffMode = Literal["hard_cut", "inpainting"]
ARM_JOINT_INDICES = (0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12)
GRIPPER_INDICES = (6, 13)


@dataclass
class HandoffResult:
    mode: HandoffMode
    enqueued_chunk: np.ndarray  # [n_exec, 14]
    first_step_jump_l2: float
    obs_buffer_preserved: bool


def compute_peak_handoff_acc(
    qpos_trace: Sequence[np.ndarray],
    handoff_step: int,
    *,
    dt_sec: float = 0.04,
) -> float:
    """按 mvp_spec_for_ai.md 4.3 节锁死公式计算交接瞬间最大关节角加速度峰值（rad/s^2）。

    PeakHandoffAcc = max_{t in [t_h - 3, t_h + 5]} || (q_{t+1} - 2 q_t + q_{t-1}) / dt^2 ||_2
    """
    n = len(qpos_trace)
    if n < 3:
        return 0.0
    dt2 = float(dt_sec) ** 2
    if dt2 <= 1e-12:
        raise ValueError(f"控制周期 dt_sec 非法: {dt_sec}")

    t_lo = max(1, int(handoff_step) - 3)
    t_hi = min(n - 2, int(handoff_step) + 5)
    if t_lo > t_hi:
        return 0.0

    peak = 0.0
    for t in range(t_lo, t_hi + 1):
        q_prev = np.asarray(qpos_trace[t - 1], dtype=np.float64).reshape(14)
        q_curr = np.asarray(qpos_trace[t], dtype=np.float64).reshape(14)
        q_next = np.asarray(qpos_trace[t + 1], dtype=np.float64).reshape(14)
        acc = (q_next - 2.0 * q_curr + q_prev) / dt2
        norm = float(np.linalg.norm(acc))
        if norm > peak:
            peak = norm
    return float(peak)


def _pad_or_slice_prefix(primitive_tail_actions: Sequence[np.ndarray], k_prefix: int, action_dim: int = 14) -> np.ndarray:
    arr = np.asarray(list(primitive_tail_actions), dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] != action_dim:
        raise ValueError(f"原语末尾前缀动作形状非法: {arr.shape}")
    if arr.shape[0] >= k_prefix:
        return arr[-k_prefix:].copy()
    pad_n = k_prefix - arr.shape[0]
    pad = np.repeat(arr[:1], pad_n, axis=0)
    return np.concatenate([pad, arr], axis=0)


class HandoffController:
    """异构恢复原语 -> 冻结扩散策略交接控制器（hard_cut / inpainting 一键切换）。"""

    def __init__(
        self,
        *,
        handoff_mode: HandoffMode = "inpainting",
        k_prefix: int = 4,
        soft_mask_weights: Sequence[float] = (1.0, 0.75, 0.50, 0.25),
    ) -> None:
        if handoff_mode not in ("hard_cut", "inpainting"):
            raise ValueError(f"非法 handoff_mode='{handoff_mode}'，仅允许 'hard_cut' 或 'inpainting'")
        self.handoff_mode: HandoffMode = handoff_mode
        self.k_prefix = int(k_prefix)
        w = [float(x) for x in soft_mask_weights]
        if len(w) != self.k_prefix:
            raise ValueError(f"soft_mask_weights 长度 ({len(w)}) 必须等于 k_prefix ({self.k_prefix})")
        self.soft_mask_weights = np.asarray(w, dtype=np.float32)

    def handoff_to_dp(
        self,
        dp_runner: FrozenDPRunner,
        *,
        post_recovery_obs: dict[str, Any],
        primitive_tail_actions: Sequence[np.ndarray],
        generator: torch.Generator | None = None,
    ) -> HandoffResult:
        """执行从通用原语到冻结 DP 的控制权交接，并将续写动作块写入 dp_runner.action_queue。"""
        dp_runner.assert_frozen()
        last_prim_act = np.asarray(primitive_tail_actions[-1], dtype=np.float64).reshape(dp_runner.action_dim)

        if self.handoff_mode == "hard_cut":
            dp_runner.reseed_static_obs(post_recovery_obs)
            chunk = dp_runner.predict_action_chunk(generator=generator)
            dp_runner.replace_action_queue(chunk)
            jump = float(np.linalg.norm(chunk[0] - last_prim_act))
            return HandoffResult(
                mode="hard_cut",
                enqueued_chunk=chunk,
                first_step_jump_l2=jump,
                obs_buffer_preserved=False,
            )

        # handoff_mode == "inpainting"：严禁清空/静态复制 obs_buffer！
        prefix = _pad_or_slice_prefix(primitive_tail_actions, self.k_prefix, action_dim=dp_runner.action_dim)
        qpos_curr = None
        if isinstance(post_recovery_obs, dict) and "qpos_14d" in post_recovery_obs:
            qpos_curr = np.asarray(post_recovery_obs["qpos_14d"], dtype=np.float64).reshape(dp_runner.action_dim)
        chunk = self._run_prefix_inpainting_chunk(dp_runner, prefix, qpos_curr=qpos_curr, generator=generator)
        dp_runner.replace_action_queue(chunk)
        jump = float(np.linalg.norm(chunk[0] - last_prim_act))
        return HandoffResult(
            mode="inpainting",
            enqueued_chunk=chunk,
            first_step_jump_l2=jump,
            obs_buffer_preserved=True,
        )

    def _run_prefix_inpainting_chunk(
        self,
        dp_runner: FrozenDPRunner,
        a_prefix: np.ndarray,
        *,
        qpos_curr: np.ndarray | None = None,
        generator: torch.Generator | None = None,
    ) -> np.ndarray:
        """时间轴对齐的冻结 DP 软掩码前缀条件 DDIM 反向去噪续写。

        时间原点严格对齐 FrozenDPRunner.predict_action_chunk():
        - start = min(max(0, n_obs_steps - 1), max(0, H - n_action_steps))
        - 索引 [0 .. start-1] 对应最新历史观测已执行的原语动作 a_prefix[-start:]（全维锚定）；
        - 索引 [start .. k-1] 对应即将执行的最初过渡步，仅对 12 维非夹爪臂关节施加递减软掩码引导，
          严禁把夹爪控制值插值到破坏抓持的非法中间值；
        - 返回切片严格从 start 开始连续取 n_action_steps 步（零时间轴跳步错位）。
        """
        k = self.k_prefix
        H = dp_runner.horizon
        Da = dp_runner.action_dim
        if k >= H:
            raise ValueError(f"k_prefix ({k}) 必须小于 horizon ({H})")

        start = min(max(0, dp_runner.n_obs_steps - 1), max(0, H - dp_runner.n_action_steps))
        end = min(H, start + dp_runner.n_action_steps)

        # 构造与 horizon 时间原点精确对齐的参考前缀 [k, Da]
        aligned_ref = np.zeros((k, Da), dtype=np.float64)
        if start > 0:
            hist_n = min(start, k)
            aligned_ref[:hist_n] = a_prefix[-hist_n:]
        # 当前时刻起手锚点：以原语末步为主，并向当前真实本体关节平滑贴合（夹爪绝不插值）
        cont_anchor = a_prefix[-1].copy()
        if qpos_curr is not None and Da == 14:
            for idx in ARM_JOINT_INDICES:
                cont_anchor[idx] = 0.5 * a_prefix[-1, idx] + 0.5 * qpos_curr[idx]
        if start < k:
            aligned_ref[start:k] = cont_anchor[None, :]

        # 构造 [k, Da] 软掩码：历史段全维 1.0；未来过渡段仅作用于非夹爪臂关节且严格递减
        mask_np = np.zeros((k, Da), dtype=np.float32)
        if start > 0:
            mask_np[: min(start, k), :] = 1.0
        if start < k:
            arm_cols = list(ARM_JOINT_INDICES) if Da == 14 else list(range(Da))
            for idx in range(start, k):
                w_val = float(np.clip(self.soft_mask_weights[idx], 0.0, 1.0))
                mask_np[idx, arm_cols] = w_val

        obs_dict = dp_runner.build_obs_tensor_dict(batch_size=1)
        with torch.no_grad():
            if dp_runner.supports_internal_diffusion() and getattr(dp_runner.policy, "obs_as_global_cond", True):
                global_cond = dp_runner.encode_global_cond(obs_dict)
                scheduler = dp_runner.get_ddim_scheduler() or dp_runner.policy.noise_scheduler
                num_steps = (
                    dp_runner.ddim_inference_steps
                    if dp_runner.use_ddim
                    else int(getattr(dp_runner.policy, "num_inference_steps", 100))
                )
                scheduler.set_timesteps(num_steps, device=dp_runner.device)

                prefix_norm = dp_runner.normalize_actions(aligned_ref).unsqueeze(0).to(
                    device=dp_runner.device, dtype=global_cond.dtype
                )
                soft_mask = torch.as_tensor(mask_np, device=dp_runner.device, dtype=global_cond.dtype).unsqueeze(0)

                traj = torch.randn(
                    (1, H, Da),
                    device=dp_runner.device,
                    dtype=global_cond.dtype,
                    generator=generator,
                )
                prefix_noise = torch.randn(
                    (1, k, Da),
                    device=dp_runner.device,
                    dtype=global_cond.dtype,
                    generator=generator,
                )

                for t in scheduler.timesteps:
                    t_batch = torch.full((1,), int(t.item()), device=dp_runner.device, dtype=torch.long)
                    noisy_prefix = scheduler.add_noise(prefix_norm, prefix_noise, t_batch)
                    traj[:, :k, :] = soft_mask * noisy_prefix + (1.0 - soft_mask) * traj[:, :k, :]

                    model_out = dp_runner.policy.model(traj, t, local_cond=None, global_cond=global_cond)
                    traj = scheduler.step(model_out, t, traj).prev_sample

                # t=0 终点对非夹爪过渡段施加无跳变递减引导，夹爪通道保持 DP 原始去噪输出（零非法中间插值）
                traj[:, :k, :] = soft_mask * prefix_norm + (1.0 - soft_mask) * traj[:, :k, :]
                full_action = dp_runner.unnormalize_actions(traj)[0]  # (H, Da)
                dp_runner.dp_infer_calls += 1
                dp_runner.chunk_cycle_idx += 1

                return full_action[start:end].copy()

            # 若测试环境注入了带 predict_action_inpainting 的轻量 Mock Policy
            if hasattr(dp_runner.policy, "predict_action_inpainting"):
                res = dp_runner.policy.predict_action_inpainting(
                    obs_dict,
                    prefix_actions=torch.as_tensor(aligned_ref, dtype=torch.float32, device=dp_runner.device).unsqueeze(0),
                    soft_mask_weights=torch.as_tensor(self.soft_mask_weights, dtype=torch.float32, device=dp_runner.device),
                )
                act_t = res["action"] if isinstance(res, dict) else res
                dp_runner.dp_infer_calls += 1
                dp_runner.chunk_cycle_idx += 1
                return act_t[0, : dp_runner.n_action_steps].detach().cpu().numpy().astype(np.float64)

            raise RuntimeError(
                "当前冻结策略既未暴露 model/obs_encoder/normalizer/noise_scheduler 内部接口，"
                "也未实现 predict_action_inpainting，无法执行 inpainting 平滑交接"
            )
