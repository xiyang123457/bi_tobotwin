"""System 2 免训双源异常触发器（anomaly_detector.py）。

严格锁定 mvp_spec_for_ai.md 3.3 节全部判定公式（零权重训练，阈值仅由训练集演示统计或校准集标量范围推导）：
1. 停滞检测（stall）：连续 W_stall=15 步，双臂 12 维非夹爪关节位移 ||q[t] - q[t-15]||_inf < 0.015 rad；
2. 空抓 / 滑脱检测（empty_grasp / slip）：
   - 空抓：闭合指令持续 >= 5 步，但物理指尖开度 < d_empty（默认 0.005 m，对应物理行程归一化开度）；
   - 滑脱：成功持物后的 10 步内物理夹爪开度突降 > 0.008 m（无张爪指令）；
3. DP 多采样不确定性 OOD 预警（dp_high_variance）：
   - 每间隔 K_var=4 个动作块周期，由冻结 DP 并行采样 N_var=4 条未来动作块计算 sigma_dp；
   - tau_var 锁死为训练集演示重放 sigma_dp 的 95% 分位数 × 1.25；连续 2 次 sigma_dp > tau_var 触发；
4. 冷却期（cooldown_steps = 16）：每次恢复交回 DP 后抑制高频重复触发 16 步。
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np


ARM_JOINT_INDICES = (0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12)


@dataclass(frozen=True)
class AnomalyEvent:
    triggered: bool
    anomaly_type: str | None  # "stall" | "empty_grasp" | "slip" | "dp_high_variance" | None
    detail: str = ""
    metric_value: float = 0.0


def calibrate_tau_var_from_demos(
    demo_sigma_dp_values: Sequence[float],
    *,
    quantile: float = 0.95,
    multiplier: float = 1.25,
) -> float:
    """锁死公式：tau_var = quantile_95(demo_sigma_dp) * 1.25（仅允许从 DP 训练集演示统计推导）。"""
    arr = np.asarray(list(demo_sigma_dp_values), dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        raise ValueError("demo_sigma_dp_values 为空，无法标定 tau_var")
    q_val = float(np.quantile(arr, float(quantile)))
    return float(q_val * float(multiplier))


class DualSourceAnomalyDetector:
    """免训双源异常检测器（纯本体状态 + 冻结 DP 多采样方差）。"""

    def __init__(
        self,
        *,
        w_stall_steps: int = 15,
        stall_qpos_inf_rad: float = 0.015,
        empty_grasp_streak_steps: int = 5,
        d_empty_m: float = 0.005,
        slip_drop_window_steps: int = 10,
        slip_drop_delta_m: float = 0.008,
        gripper_max_stroke_m: float = 0.045,
        gripper_open_cmd: float = 1.0,
        gripper_close_cmd: float = 0.0,
        k_var_chunks: int = 4,
        n_var_samples: int = 4,
        tau_var: float = 0.12,
        var_consecutive_triggers: int = 2,
        cooldown_steps: int = 16,
    ) -> None:
        self.w_stall_steps = int(w_stall_steps)
        self.stall_qpos_inf_rad = float(stall_qpos_inf_rad)
        self.empty_grasp_streak_steps = int(empty_grasp_streak_steps)
        self.d_empty_m = float(d_empty_m)
        self.slip_drop_window_steps = int(slip_drop_window_steps)
        self.slip_drop_delta_m = float(slip_drop_delta_m)
        self.gripper_max_stroke_m = float(gripper_max_stroke_m)
        self.gripper_open_cmd = float(gripper_open_cmd)
        self.gripper_close_cmd = float(gripper_close_cmd)
        self.gripper_mid_cmd = 0.5 * (self.gripper_open_cmd + self.gripper_close_cmd)
        self.k_var_chunks = int(k_var_chunks)
        self.n_var_samples = int(n_var_samples)
        self.tau_var = float(tau_var)
        self.var_consecutive_triggers = int(var_consecutive_triggers)
        self.cooldown_steps = int(cooldown_steps)
        self.reset()

    @classmethod
    def from_constants(cls, constants_cfg: dict[str, Any], *, tau_var: float | None = None) -> "DualSourceAnomalyDetector":
        ad = constants_cfg.get("system2", {}).get("anomaly_detector", {})
        rc = constants_cfg.get("robot_calibration", {})
        return cls(
            w_stall_steps=int(ad.get("w_stall_steps", 15)),
            stall_qpos_inf_rad=float(ad.get("stall_qpos_inf_rad", 0.015)),
            empty_grasp_streak_steps=int(ad.get("empty_grasp_streak_steps", 5)),
            d_empty_m=float(ad.get("d_empty_default_m", 0.005)),
            slip_drop_window_steps=int(ad.get("slip_drop_window_steps", 10)),
            slip_drop_delta_m=float(ad.get("slip_drop_delta_m", 0.008)),
            gripper_open_cmd=float(rc.get("gripper_open_cmd", 1.0)),
            gripper_close_cmd=float(rc.get("gripper_close_cmd", 0.0)),
            k_var_chunks=int(ad.get("k_var_chunks", 4)),
            n_var_samples=int(ad.get("n_var_samples", 4)),
            tau_var=float(0.12 if tau_var is None else tau_var),
            var_consecutive_triggers=int(ad.get("var_consecutive_triggers", 2)),
            cooldown_steps=int(ad.get("cooldown_steps", 16)),
        )

    def reset(self) -> None:
        self.cooldown_remaining: int = 0
        self._arm_qpos_hist: deque[np.ndarray] = deque(maxlen=self.w_stall_steps + 1)
        self._close_streak: dict[str, int] = {"left": 0, "right": 0}
        self._hold_width_hist: dict[str, deque[float]] = {
            "left": deque(maxlen=self.slip_drop_window_steps),
            "right": deque(maxlen=self.slip_drop_window_steps),
        }
        self._var_high_streak: int = 0

    def on_handoff(self) -> None:
        """恢复交回 DP 后重置滑窗并启动 cooldown_steps=16 冷却期。"""
        self.cooldown_remaining = self.cooldown_steps
        self._arm_qpos_hist.clear()
        self._close_streak = {"left": 0, "right": 0}
        self._hold_width_hist["left"].clear()
        self._hold_width_hist["right"].clear()
        self._var_high_streak = 0

    def should_check_dp_variance(self, chunk_cycle_idx: int) -> bool:
        return chunk_cycle_idx > 0 and (chunk_cycle_idx % self.k_var_chunks == 0)

    def _is_close_cmd(self, cmd_val: float) -> bool:
        if self.gripper_close_cmd < self.gripper_open_cmd:
            return cmd_val < self.gripper_mid_cmd
        return cmd_val > self.gripper_mid_cmd

    def _opening_to_meters(self, opening_val: float) -> float:
        # CleanObsWrapper 暴露归一化物理开度 [0, 1]，换算为真实物理指尖间距（米）
        v = float(opening_val)
        return float(np.clip(v, 0.0, 1.0) * self.gripper_max_stroke_m)

    def update(
        self,
        clean_obs: dict[str, Any],
        *,
        last_action_14d: np.ndarray | None = None,
        sigma_dp: float | None = None,
    ) -> AnomalyEvent:
        """每步仅消耗合法白名单观测 + 上步指令 + 可选 sigma_dp，返回是否触发异常。"""
        q14 = np.asarray(clean_obs["qpos_14d"], dtype=np.float64).reshape(14)
        arm_q12 = q14[list(ARM_JOINT_INDICES)]
        self._arm_qpos_hist.append(arm_q12.copy())

        w_left_m = self._opening_to_meters(float(clean_obs["gripper_opening_left"]))
        w_right_m = self._opening_to_meters(float(clean_obs["gripper_opening_right"]))

        if self.cooldown_remaining > 0:
            self.cooldown_remaining -= 1
            return AnomalyEvent(triggered=False, anomaly_type=None, detail="in_cooldown")

        # 1. 空抓 / 滑脱检测（仅基于合法物理指尖编码器 + 控制指令）
        if last_action_14d is not None:
            act = np.asarray(last_action_14d, dtype=np.float64).reshape(14)
            for side, cmd_val, width_m in (
                ("left", float(act[6]), w_left_m),
                ("right", float(act[13]), w_right_m),
            ):
                if self._is_close_cmd(cmd_val):
                    self._close_streak[side] += 1
                    # (a) 持续闭合 >= 5 步且物理宽度 < d_empty_m -> 空抓
                    if self._close_streak[side] >= self.empty_grasp_streak_steps and width_m < self.d_empty_m:
                        self._close_streak[side] = 0
                        self._hold_width_hist[side].clear()
                        return AnomalyEvent(
                            triggered=True,
                            anomaly_type="empty_grasp",
                            detail=f"{side} 夹爪闭合持续 >= {self.empty_grasp_streak_steps} 步但物理宽度 {width_m:.4f}m < {self.d_empty_m:.4f}m",
                            metric_value=width_m,
                        )
                    # (b) 闭合成功持物后的 10 步内宽度突降 > slip_drop_delta_m -> 滑脱
                    if self._hold_width_hist[side]:
                        max_recent = max(self._hold_width_hist[side])
                        drop = max_recent - width_m
                        if max_recent >= self.d_empty_m and drop > self.slip_drop_delta_m:
                            self._hold_width_hist[side].clear()
                            return AnomalyEvent(
                                triggered=True,
                                anomaly_type="slip",
                                detail=f"{side} 夹爪持物后 {self.slip_drop_window_steps} 步内宽度突降 {drop:.4f}m > {self.slip_drop_delta_m:.4f}m",
                                metric_value=drop,
                            )
                    if width_m >= self.d_empty_m:
                        self._hold_width_hist[side].append(width_m)
                else:
                    self._close_streak[side] = 0
                    self._hold_width_hist[side].clear()

        # 2. DP 多采样方差 OOD 预警（连续 2 次 sigma_dp > tau_var）
        if sigma_dp is not None and np.isfinite(float(sigma_dp)):
            if float(sigma_dp) > self.tau_var:
                self._var_high_streak += 1
                if self._var_high_streak >= self.var_consecutive_triggers:
                    self._var_high_streak = 0
                    return AnomalyEvent(
                        triggered=True,
                        anomaly_type="dp_high_variance",
                        detail=f"DP 多采样方差连续 {self.var_consecutive_triggers} 次超阈值: sigma_dp={sigma_dp:.4f} > tau_var={self.tau_var:.4f}",
                        metric_value=float(sigma_dp),
                    )
            else:
                self._var_high_streak = 0

        # 3. 停滞检测（连续 W_stall=15 步，12 维非夹爪关节位移无穷范数 < 0.015 rad）
        if len(self._arm_qpos_hist) >= self.w_stall_steps + 1:
            q_old = self._arm_qpos_hist[0]
            q_now = self._arm_qpos_hist[-1]
            disp_inf = float(np.max(np.abs(q_now - q_old)))
            if disp_inf < self.stall_qpos_inf_rad:
                return AnomalyEvent(
                    triggered=True,
                    anomaly_type="stall",
                    detail=f"连续 {self.w_stall_steps} 步关节位移 ||dq||_inf={disp_inf:.5f} rad < {self.stall_qpos_inf_rad:.4f} rad",
                    metric_value=disp_inf,
                )

        return AnomalyEvent(triggered=False, anomaly_type=None)
