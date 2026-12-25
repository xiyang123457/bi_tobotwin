"""System 1 异构控制器无缝交接（inpainting_handoff.py）。

严格区分 G2/G3 与 G4 的唯一代码开关 handoff_mode：
1. handoff_mode == "hard_cut"（仅用于 G2、G3）：
   清空旧 action_queue -> 用恢复末帧静态复制填满 obs_buffer -> 从纯噪声采样新 Action Chunk；
2. handoff_mode == "inpainting"（仅用于 G4，借鉴 RTC 前缀条件去噪）：
   - 保持原语执行期间每步推入的真实连续 obs_buffer（严禁清空或静态复制）；
   - 取原语轨迹末尾 k_prefix=4 步前缀动作 a_prefix 归一化到 DP 动作空间；
   - 在冻结 DP 的 DDIM 反向去噪每一步 t = T_ddim -> 0 对前 k_prefix 步施加软掩码权重
     w = [1.0, 1.0, 0.85, 0.65] 的加噪前缀条件替换，让后 horizon - k_prefix 步自由条件去噪续写；
   - 丢弃前 k_prefix 步，将平滑续写的后续 n_action_steps 步直接压入 action_queue 执行！
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Sequence

import numpy as np
import torch

from .frozen_dp_runner import FrozenDPRunner

HandoffMode = Literal["hard_cut", "inpainting"]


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
        soft_mask_weights: Sequence[float] = (1.0, 1.0, 0.85, 0.65),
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
        chunk = self._run_prefix_inpainting_chunk(dp_runner, prefix, generator=generator)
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
        generator: torch.Generator | None = None,
    ) -> np.ndarray:
        """冻结 DP 的 RTC-style 软掩码前缀条件 DDIM 反向去噪续写。"""
        k = self.k_prefix
        H = dp_runner.horizon
        Da = dp_runner.action_dim
        if k >= H:
            raise ValueError(f"k_prefix ({k}) 必须小于 horizon ({H})")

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

                # 归一化前缀动作 [1, k, Da] 与递减软掩码 [1, k, 1]
                prefix_norm = dp_runner.normalize_actions(a_prefix).unsqueeze(0).to(
                    device=dp_runner.device, dtype=global_cond.dtype
                )
                soft_w = torch.as_tensor(
                    self.soft_mask_weights, device=dp_runner.device, dtype=global_cond.dtype
                ).view(1, k, 1)

                # 初始高斯噪声轨迹 [1, H, Da]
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
                    # 在当前去噪步之前施加软掩码前缀替换
                    traj[:, :k, :] = soft_w * noisy_prefix + (1.0 - soft_w) * traj[:, :k, :]

                    model_out = dp_runner.policy.model(traj, t, local_cond=None, global_cond=global_cond)
                    traj = scheduler.step(model_out, t, traj).prev_sample

                # t=0 终点软融合并反归一化
                traj[:, :k, :] = soft_w * prefix_norm + (1.0 - soft_w) * traj[:, :k, :]
                full_action = dp_runner.unnormalize_actions(traj)[0]  # (H, Da)
                dp_runner.dp_infer_calls += 1
                dp_runner.chunk_cycle_idx += 1

                # 丢弃前 k_prefix 步已走过的前缀，取后续连续 n_action_steps 步
                end = min(H, k + dp_runner.n_action_steps)
                return full_action[k:end].copy()

            # 若测试环境注入了带 predict_action_inpainting 的轻量 Mock Policy
            if hasattr(dp_runner.policy, "predict_action_inpainting"):
                res = dp_runner.policy.predict_action_inpainting(
                    obs_dict,
                    prefix_actions=torch.as_tensor(a_prefix, dtype=torch.float32, device=dp_runner.device).unsqueeze(0),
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
