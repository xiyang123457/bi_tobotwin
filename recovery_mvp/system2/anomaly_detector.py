"""System 2 免训双源异常触发器（anomaly_detector.py，v1.1 通用物理状态机）。

严格对齐 mvp_spec_for_ai.md 3.3 节与 v1.1 防误报修复（100% 任务无关、零权重训练）：
1. 停滞检测（stall）：连续 W_stall=35 步（约 1.4 s），双臂 12 维非夹爪关节整窗峰峰值位移 < 0.015 rad；
2. 稳态持物与滑脱检测（slip）：
   - 仅当某侧夹爪在闭合指令下先完成闭合过渡并进入稳态持物（物理开度连续 >= 6 步稳定在
     [d_empty_m, gripper_max_stroke_m * 0.85] 且相邻步变化 < 0.002 m），之后在该持物稳态下
     物理开度突降 > slip_drop_delta_m 或跌破 d_empty_m 时，才判定为 slip；
   - 彻底消除“张开 -> 正常合爪夹住物体”过程中的误报；
3. 主动空抓检测（empty_grasp）：
   - 仅当夹爪从张开指令切换为闭合指令、闭合前物理处于张开态，或该侧机械臂刚经历有效关节运动
     （近窗内位移 >= arm_active_disp_rad）后，闭合持续 >= empty_grasp_streak_steps（默认 9 步）
     且物理宽度仍 < d_empty_m 时才报 empty_grasp；
   - 严禁对全程未动、处于闭爪待命的空闲臂重复误报；
4. DP 多采样不确定性 OOD 预警（dp_high_variance）：
   - 每间隔 K_var=4 个动作块周期并行采样 N_var=4 条动作块计算 sigma_dp，连续 2 次 > tau_var 触发；
5. 冷却期（cooldown_steps = 16）：每次恢复交回 DP 后抑制高频重复触发 16 步。
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np


ARM_JOINT_INDICES = (0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12)
LEFT_ARM_INDICES = (0, 1, 2, 3, 4, 5)
RIGHT_ARM_INDICES = (7, 8, 9, 10, 11, 12)


@dataclass(frozen=True)
class AnomalyEvent:
    triggered: bool
    anomaly_type: str | None  # "stall" | "oscillation" | "empty_grasp" | "slip" | "dp_high_variance" | None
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
        w_stall_steps: int = 35,
        stall_qpos_inf_rad: float = 0.015,
        osc_window_steps: int = 35,
        osc_min_path_len_rad: float = 0.15,
        osc_max_efficiency: float = 0.25,
        osc_consecutive_steps: int = 55,
        empty_grasp_streak_steps: int = 9,
        d_empty_m: float = 0.005,
        slip_drop_window_steps: int = 10,
        slip_drop_delta_m: float = 0.008,
        steady_hold_min_steps: int = 6,
        steady_hold_max_delta_m: float = 0.002,
        steady_hold_max_ratio: float = 0.85,
        arm_active_disp_rad: float = 0.04,
        arm_active_window_steps: int = 15,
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
        self.osc_window_steps = max(2, int(osc_window_steps))
        self.osc_min_path_len_rad = float(osc_min_path_len_rad)
        self.osc_max_efficiency = float(osc_max_efficiency)
        self.osc_consecutive_steps = max(1, int(osc_consecutive_steps))
        self.empty_grasp_streak_steps = int(empty_grasp_streak_steps)
        self.d_empty_m = float(d_empty_m)
        self.slip_drop_window_steps = int(slip_drop_window_steps)
        self.slip_drop_delta_m = float(slip_drop_delta_m)
        self.steady_hold_min_steps = max(2, int(steady_hold_min_steps))
        self.steady_hold_max_delta_m = float(steady_hold_max_delta_m)
        self.steady_hold_max_ratio = float(steady_hold_max_ratio)
        self.arm_active_disp_rad = float(arm_active_disp_rad)
        self.arm_active_window_steps = max(2, int(arm_active_window_steps))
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
            w_stall_steps=int(ad.get("w_stall_steps", 35)),
            stall_qpos_inf_rad=float(ad.get("stall_qpos_inf_rad", 0.015)),
            osc_window_steps=int(ad.get("osc_window_steps", 35)),
            osc_min_path_len_rad=float(ad.get("osc_min_path_len_rad", 0.15)),
            osc_max_efficiency=float(ad.get("osc_max_efficiency", 0.25)),
            osc_consecutive_steps=int(ad.get("osc_consecutive_steps", 55)),
            empty_grasp_streak_steps=int(ad.get("empty_grasp_streak_steps", 9)),
            d_empty_m=float(ad.get("d_empty_default_m", 0.005)),
            slip_drop_window_steps=int(ad.get("slip_drop_window_steps", 10)),
            slip_drop_delta_m=float(ad.get("slip_drop_delta_m", 0.008)),
            steady_hold_min_steps=int(ad.get("steady_hold_min_steps", 6)),
            steady_hold_max_delta_m=float(ad.get("steady_hold_max_delta_m", 0.002)),
            steady_hold_max_ratio=float(ad.get("steady_hold_max_ratio", 0.85)),
            arm_active_disp_rad=float(ad.get("arm_active_disp_rad", 0.04)),
            arm_active_window_steps=int(ad.get("arm_active_window_steps", 15)),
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
        self._osc_qpos_hist: deque[np.ndarray] = deque(maxlen=self.osc_window_steps + 1)
        self._osc_streak: int = 0
        self._side_arm_hist: dict[str, deque[np.ndarray]] = {
            "left": deque(maxlen=self.arm_active_window_steps + 1),
            "right": deque(maxlen=self.arm_active_window_steps + 1),
        }
        self._prev_is_close: dict[str, bool | None] = {"left": None, "right": None}
        self._prev_width_m: dict[str, float | None] = {"left": None, "right": None}
        self._active_close_attempt: dict[str, bool] = {"left": False, "right": False}
        self._empty_reported_for_attempt: dict[str, bool] = {"left": False, "right": False}
        self._close_streak: dict[str, int] = {"left": 0, "right": 0}
        self._steady_hold: dict[str, bool] = {"left": False, "right": False}
        self._steady_hold_streak: dict[str, int] = {"left": 0, "right": 0}
        self._steady_window: dict[str, deque[float]] = {
            "left": deque(maxlen=self.steady_hold_min_steps),
            "right": deque(maxlen=self.steady_hold_min_steps),
        }
        self._hold_width_hist: dict[str, deque[float]] = {
            "left": deque(maxlen=self.slip_drop_window_steps),
            "right": deque(maxlen=self.slip_drop_window_steps),
        }
        self._var_high_streak: int = 0

    def on_handoff(self) -> None:
        """恢复交回 DP 后重置异常滑窗并启动 cooldown_steps 冷却期（保留当前稳态持物记忆避免丢态）。"""
        self.cooldown_remaining = self.cooldown_steps
        self._arm_qpos_hist.clear()
        self._osc_qpos_hist.clear()
        self._osc_streak = 0
        self._side_arm_hist["left"].clear()
        self._side_arm_hist["right"].clear()
        self._active_close_attempt = {"left": False, "right": False}
        self._empty_reported_for_attempt = {"left": False, "right": False}
        self._close_streak = {"left": 0, "right": 0}
        self._hold_width_hist["left"].clear()
        self._hold_width_hist["right"].clear()
        self._steady_window["left"].clear()
        self._steady_window["right"].clear()
        self._steady_hold_streak = {"left": 0, "right": 0}
        self._var_high_streak = 0

    def is_steady_holding(self, side: str) -> bool:
        """查询某侧手臂当前是否处于物理稳态持物状态（100% 合法本体信息）。"""
        return bool(self._steady_hold.get(side, False))

    def get_steady_hold_state(self) -> dict[str, bool]:
        """返回双臂当前物理稳态持物状态字典。"""
        return {"left": bool(self._steady_hold["left"]), "right": bool(self._steady_hold["right"])}

    def _side_moved_recently(self, side: str) -> bool:
        hist = self._side_arm_hist[side]
        if len(hist) < 2:
            return False
        arr = np.stack(list(hist), axis=0)
        return float(np.max(np.ptp(arr, axis=0))) >= self.arm_active_disp_rad

    def _update_steady_hold_tracker(self, side: str, *, is_close: bool, width_m: float) -> None:
        """更新单侧夹爪的物理稳态持物状态机（要求整段稳态窗跨度 < steady_hold_max_delta_m，杜绝慢速合爪误判）。"""
        hold_max_m = self.gripper_max_stroke_m * self.steady_hold_max_ratio
        if not is_close:
            self._steady_hold[side] = False
            self._steady_hold_streak[side] = 0
            self._steady_window[side].clear()
            self._hold_width_hist[side].clear()
            return

        in_hold_band = self.d_empty_m <= width_m <= hold_max_m
        if not self._steady_hold[side]:
            if in_hold_band:
                self._steady_window[side].append(width_m)
                win = self._steady_window[side]
                if len(win) >= self.steady_hold_min_steps and (max(win) - min(win)) < self.steady_hold_max_delta_m:
                    self._steady_hold[side] = True
                    self._steady_hold_streak[side] = len(win)
                    self._hold_width_hist[side].clear()
                    self._hold_width_hist[side].append(float(np.mean(list(win))))
                else:
                    self._steady_hold_streak[side] = len(win)
            else:
                self._steady_hold_streak[side] = 0
                self._steady_window[side].clear()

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
        self._osc_qpos_hist.append(arm_q12.copy())
        self._side_arm_hist["left"].append(q14[list(LEFT_ARM_INDICES)].copy())
        self._side_arm_hist["right"].append(q14[list(RIGHT_ARM_INDICES)].copy())

        w_left_m = self._opening_to_meters(float(clean_obs["gripper_opening_left"]))
        w_right_m = self._opening_to_meters(float(clean_obs["gripper_opening_right"]))

        if self.cooldown_remaining > 0:
            self.cooldown_remaining -= 1
            if last_action_14d is not None:
                act = np.asarray(last_action_14d, dtype=np.float64).reshape(14)
                for side, cmd_val, width_m in (
                    ("left", float(act[6]), w_left_m),
                    ("right", float(act[13]), w_right_m),
                ):
                    is_close = self._is_close_cmd(cmd_val)
                    self._update_steady_hold_tracker(side, is_close=is_close, width_m=width_m)
                    if is_close and self._steady_hold[side] and width_m >= self.d_empty_m:
                        self._hold_width_hist[side].append(width_m)
                    self._prev_is_close[side] = is_close
                    self._prev_width_m[side] = width_m
            return AnomalyEvent(triggered=False, anomaly_type=None, detail="in_cooldown")

        # 1. 滑脱 / 主动空抓检测（严格区分正常合爪过渡、稳态持物与空闲待命臂）
        if last_action_14d is not None:
            act = np.asarray(last_action_14d, dtype=np.float64).reshape(14)
            for side, cmd_val, width_m in (
                ("left", float(act[6]), w_left_m),
                ("right", float(act[13]), w_right_m),
            ):
                is_close = self._is_close_cmd(cmd_val)
                prev_close = self._prev_is_close[side]
                prev_w = self._prev_width_m[side]
                moved_recently = self._side_moved_recently(side)

                if is_close:
                    # (a) 若已经处于稳态持物，先检测真实滑脱（开度突降或跌破 d_empty_m）
                    if self._steady_hold[side]:
                        max_recent = max(self._hold_width_hist[side]) if self._hold_width_hist[side] else (prev_w or width_m)
                        drop = max_recent - width_m
                        if width_m < self.d_empty_m or drop > self.slip_drop_delta_m:
                            self._steady_hold[side] = False
                            self._steady_hold_streak[side] = 0
                            self._steady_window[side].clear()
                            self._hold_width_hist[side].clear()
                            self._close_streak[side] = 0
                            self._active_close_attempt[side] = False
                            self._prev_is_close[side] = is_close
                            self._prev_width_m[side] = width_m
                            return AnomalyEvent(
                                triggered=True,
                                anomaly_type="slip",
                                detail=(
                                    f"{side} 夹爪稳态持物后发生滑脱: width={width_m:.4f}m, "
                                    f"drop={drop:.4f}m (thr={self.slip_drop_delta_m:.4f}m, d_empty={self.d_empty_m:.4f}m)"
                                ),
                                metric_value=float(max(drop, self.d_empty_m - width_m)),
                            )
                        self._hold_width_hist[side].append(width_m)
                    else:
                        # 尚未稳态持物：更新稳态持物状态机（合拢过渡期绝不误报 slip）
                        self._update_steady_hold_tracker(side, is_close=True, width_m=width_m)

                    # (b) 判断是否属于主动尝试闭合的臂（消除空闲闭爪待命臂误报）
                    if not self._active_close_attempt[side] and not self._steady_hold[side]:
                        open_to_close = prev_close is False
                        was_phys_open = prev_w is not None and prev_w >= self.d_empty_m
                        active_arm_close = moved_recently and not self._empty_reported_for_attempt[side]
                        if open_to_close or was_phys_open or active_arm_close:
                            self._active_close_attempt[side] = True
                            self._empty_reported_for_attempt[side] = False
                            self._close_streak[side] = 0

                    if self._active_close_attempt[side] and not self._steady_hold[side]:
                        self._close_streak[side] += 1
                        if self._close_streak[side] >= self.empty_grasp_streak_steps and width_m < self.d_empty_m:
                            self._close_streak[side] = 0
                            self._active_close_attempt[side] = False
                            self._empty_reported_for_attempt[side] = True
                            self._hold_width_hist[side].clear()
                            self._prev_is_close[side] = is_close
                            self._prev_width_m[side] = width_m
                            return AnomalyEvent(
                                triggered=True,
                                anomaly_type="empty_grasp",
                                detail=(
                                    f"{side} 主动闭合持续 >= {self.empty_grasp_streak_steps} 步"
                                    f"但物理宽度 {width_m:.4f}m < {self.d_empty_m:.4f}m"
                                ),
                                metric_value=width_m,
                            )
                    elif self._steady_hold[side]:
                        # 成功进入稳态持物，结束本次空抓计时
                        self._close_streak[side] = 0
                        self._active_close_attempt[side] = False
                else:
                    self._close_streak[side] = 0
                    self._active_close_attempt[side] = False
                    self._empty_reported_for_attempt[side] = False
                    self._update_steady_hold_tracker(side, is_close=False, width_m=width_m)

                self._prev_is_close[side] = is_close
                self._prev_width_m[side] = width_m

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

        # 3. 停滞检测（整段 W_stall 窗口内双臂 12 维非夹爪关节真实卡死：峰峰值位移 < stall_qpos_inf_rad）
        if len(self._arm_qpos_hist) >= self.w_stall_steps + 1:
            win = np.stack(list(self._arm_qpos_hist), axis=0)
            disp_inf = float(np.max(np.ptp(win, axis=0)))
            if disp_inf < self.stall_qpos_inf_rad:
                self._arm_qpos_hist.clear()
                self._osc_streak = 0
                return AnomalyEvent(
                    triggered=True,
                    anomaly_type="stall",
                    detail=f"连续 {self.w_stall_steps} 步整窗关节位移 ||dq||_inf={disp_inf:.5f} rad < {self.stall_qpos_inf_rad:.4f} rad",
                    metric_value=disp_inf,
                )

        # 4. 持续低效振荡检测（v1.2 任务无关通用检测：L_t > osc_min_path_len_rad 且 D_t / L_t < osc_max_efficiency 连续达标）
        if len(self._osc_qpos_hist) >= self.osc_window_steps + 1:
            osc_win = np.stack(list(self._osc_qpos_hist), axis=0)
            step_diffs = np.diff(osc_win, axis=0)
            path_len = float(np.sum(np.linalg.norm(step_diffs, axis=1)))
            net_disp = float(np.linalg.norm(osc_win[-1] - osc_win[0]))
            efficiency = float(net_disp / max(path_len, 1e-6))
            if path_len > self.osc_min_path_len_rad and efficiency < self.osc_max_efficiency:
                self._osc_streak += 1
                if self._osc_streak >= self.osc_consecutive_steps:
                    streak_val = self._osc_streak
                    self._osc_streak = 0
                    self._osc_qpos_hist.clear()
                    return AnomalyEvent(
                        triggered=True,
                        anomaly_type="oscillation",
                        detail=(
                            f"连续 {streak_val} 步低效徘徊振荡: path_len={path_len:.4f} rad > {self.osc_min_path_len_rad:.4f}, "
                            f"net_disp={net_disp:.4f} rad, eff={efficiency:.4f} < {self.osc_max_efficiency:.4f}"
                        ),
                        metric_value=efficiency,
                    )
            else:
                self._osc_streak = 0

        return AnomalyEvent(triggered=False, anomaly_type=None)
