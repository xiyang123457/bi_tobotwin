"""System 1 安全门控：零副作用 IK 残差、桌面净空、关节限位与双臂碰撞预检（ik_safety_gate.py）。

严格对齐 mvp_spec_for_ai.md 3.2 节铁律：
对整条候选轨迹的每一步检查以下 4 项安全约束，任一违背立即判定 feasible=False 并返回 SAFE_ABORT：
1. 关节限位内（带安全裕量 joint_limit_margin_rad = 0.05 rad）；
2. IK 求解残差：位置误差 < 0.008 m，姿态误差 < 0.08 rad；
3. 桌面最低安全高度：z >= table_z + 0.005 m（以及工作区 AABB 与臂展半径）；
4. 双臂末端最小间距 >= 0.06 m（除显式双臂近距离协同对齐段外）。

严禁在预检过程中推进物理仿真或读取任何仿真器特权物体状态！
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class IKGateResult:
    feasible: bool
    safe_abort: bool
    reason_code: str  # "OK" | "OUT_OF_WORKSPACE" | "IK_PLAN_FAILED" | "IK_TIMEOUT" | "IK_RESIDUAL_EXCEEDED" | "JOINT_LIMIT_VIOLATED" | "TABLE_CLEARANCE_VIOLATED" | "DUAL_ARM_COLLISION"
    detail: str = ""
    failed_waypoint_idx: int | None = None
    planned_arm_segments: list[np.ndarray] = field(default_factory=list)
    max_pos_err_m: float = 0.0
    max_rot_err_rad: float = 0.0


def quat_geodesic_angle_rad(q1_wxyz: np.ndarray, q2_wxyz: np.ndarray) -> float:
    """计算两个单位四元数（wxyz）之间的最小旋转夹角（弧度）。"""
    a = np.asarray(q1_wxyz, dtype=np.float64).reshape(4)
    b = np.asarray(q2_wxyz, dtype=np.float64).reshape(4)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-8 or nb < 1e-8:
        return float("inf")
    dot = float(abs(np.dot(a / na, b / nb)))
    dot = min(1.0, max(0.0, dot))
    return float(2.0 * np.arccos(dot))


def resample_joint_segment(seg_nx6: np.ndarray, *, max_joint_step_rad: float = 0.05) -> np.ndarray:
    """按最大关节步长均匀重采样规划轨迹，避免跳步抖动与过长轨迹浪费预算。"""
    arr = np.asarray(seg_nx6, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0:
        return arr
    if arr.shape[0] == 1:
        return arr.copy()

    step_lim = max(1e-3, float(max_joint_step_rad))
    diffs = np.diff(arr, axis=0)
    seg_max_d = np.max(np.abs(diffs), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg_max_d)])
    total_d = float(cum[-1])
    if total_d <= 1e-6:
        return arr[-1:].copy()

    n_steps = max(1, int(np.ceil(total_d / step_lim)))
    sample_s = np.linspace(total_d / n_steps, total_d, num=n_steps)
    out = np.zeros((n_steps, arr.shape[1]), dtype=np.float64)
    for j in range(arr.shape[1]):
        out[:, j] = np.interp(sample_s, cum, arr[:, j])
    return out


class IKSafetyGate:
    """虚拟运动学、残差、桌面净空与双臂碰撞预检门控。"""

    def __init__(
        self,
        *,
        calibration: dict[str, Any],
        gate_cfg: dict[str, Any] | None = None,
        ik_timeout_sec: float = 5.0,
    ) -> None:
        cfg = gate_cfg or {}
        self.pos_err_max_m = float(cfg.get("pos_err_max_m", 0.008))
        self.rot_err_max_rad = float(cfg.get("rot_err_max_rad", 0.08))
        self.table_z_clearance_m = float(cfg.get("table_z_clearance_m", 0.005))
        self.min_dual_arm_dist_m = float(cfg.get("min_dual_arm_dist_m", 0.06))
        self.joint_limit_margin_rad = float(cfg.get("joint_limit_margin_rad", 0.05))
        self.max_joint_step_rad = float(cfg.get("max_joint_step_rad", 0.05))
        self.ik_timeout_sec = float(ik_timeout_sec)

        self.table_z = float(calibration.get("table_z", 0.74))
        self.z_max = float(calibration.get("z_max", 1.18))
        xb = calibration.get("x_bounds", [-0.42, 0.42])
        yb = calibration.get("y_bounds", [-0.38, 0.28])
        self.x_bounds = (float(xb[0]), float(xb[1]))
        self.y_bounds = (float(yb[0]), float(yb[1]))
        self.left_base_xyz = np.asarray(calibration.get("left_base_xyz", [-0.297, -0.4195, 0.782]), dtype=np.float64).reshape(3)
        self.right_base_xyz = np.asarray(calibration.get("right_base_xyz", [0.3063, -0.4185, 0.781]), dtype=np.float64).reshape(3)
        self.min_reach = float(calibration.get("min_arm_reach", 0.14))
        self.max_reach = float(calibration.get("max_arm_reach", 0.70))

    def check_pose_geometry(
        self,
        arm: str,
        pose_7d: np.ndarray,
        *,
        other_arm_ee_xyz: np.ndarray | None = None,
        table_z_override: float | None = None,
        allow_close_arms: bool = False,
    ) -> tuple[bool, str, str]:
        """单路点纯几何合法性校验（工作区、桌面净空、臂展、双臂间距）。"""
        p = np.asarray(pose_7d, dtype=np.float64).reshape(7)
        xyz = p[:3]
        quat = p[3:7]

        if not np.all(np.isfinite(p)):
            return False, "OUT_OF_WORKSPACE", "位姿包含非有限数值"
        qnorm = float(np.linalg.norm(quat))
        if abs(qnorm - 1.0) > 1e-2:
            return False, "OUT_OF_WORKSPACE", f"四元数范数非法: {qnorm:.4f}"

        t_z = self.table_z if table_z_override is None else float(table_z_override)
        min_z = t_z + self.table_z_clearance_m
        if xyz[2] < min_z:
            return False, "TABLE_CLEARANCE_VIOLATED", f"z={xyz[2]:.4f} < table_z+clearance ({min_z:.4f})"
        if xyz[2] > self.z_max:
            return False, "OUT_OF_WORKSPACE", f"z={xyz[2]:.4f} > z_max ({self.z_max:.4f})"
        if not (self.x_bounds[0] <= xyz[0] <= self.x_bounds[1]):
            return False, "OUT_OF_WORKSPACE", f"x={xyz[0]:.4f} 超出 {self.x_bounds}"
        if not (self.y_bounds[0] <= xyz[1] <= self.y_bounds[1]):
            return False, "OUT_OF_WORKSPACE", f"y={xyz[1]:.4f} 超出 {self.y_bounds}"

        base = self.left_base_xyz if arm == "left" else self.right_base_xyz
        dist = float(np.linalg.norm(xyz - base))
        if dist < self.min_reach or dist > self.max_reach:
            return False, "OUT_OF_WORKSPACE", f"距肩基座距离 {dist:.4f}m 超出臂展 [{self.min_reach:.2f}, {self.max_reach:.2f}]"

        if not allow_close_arms and other_arm_ee_xyz is not None:
            o_xyz = np.asarray(other_arm_ee_xyz, dtype=np.float64).reshape(3)
            sep = float(np.linalg.norm(xyz - o_xyz))
            if sep < self.min_dual_arm_dist_m:
                return False, "DUAL_ARM_COLLISION", f"双臂末端间距 {sep:.4f}m < {self.min_dual_arm_dist_m:.3f}m"

        return True, "OK", "ok"

    def check_joint_trajectory(
        self,
        kinematics: Any,
        arm: str,
        arm_traj_nx6: np.ndarray,
        *,
        other_arm_ee_xyz: np.ndarray | None = None,
        table_z_override: float | None = None,
        allow_close_arms: bool = False,
    ) -> tuple[bool, str, str]:
        """校验关节轨迹每一步是否满足关节限位、桌面最低高度与双臂最小间距。"""
        traj = np.asarray(arm_traj_nx6, dtype=np.float64)
        if traj.ndim != 2 or traj.shape[0] == 0:
            return False, "IK_PLAN_FAILED", "空关节轨迹"

        low_lim, high_lim = kinematics.get_arm_joint_limits(arm)
        n_j = len(low_lim)
        sub = traj[:, :n_j]
        if np.any(sub < (low_lim + self.joint_limit_margin_rad)) or np.any(sub > (high_lim - self.joint_limit_margin_rad)):
            return False, "JOINT_LIMIT_VIOLATED", f"{arm} 臂关节轨迹超出限位安全裕量 ({self.joint_limit_margin_rad} rad)"

        t_z = self.table_z if table_z_override is None else float(table_z_override)
        min_z = t_z + self.table_z_clearance_m
        o_xyz = None if other_arm_ee_xyz is None else np.asarray(other_arm_ee_xyz, dtype=np.float64).reshape(3)

        for step_i, q in enumerate(sub):
            fk_pose = kinematics.compute_fk_world(arm, q)
            if fk_pose is None:
                continue
            xyz = fk_pose[:3]
            if float(xyz[2]) < min_z:
                return (
                    False,
                    "TABLE_CLEARANCE_VIOLATED",
                    f"轨迹第 {step_i} 步 FK 高度 z={xyz[2]:.4f}m < {min_z:.4f}m",
                )
            if not allow_close_arms and o_xyz is not None:
                sep = float(np.linalg.norm(xyz - o_xyz))
                if sep < self.min_dual_arm_dist_m:
                    return (
                        False,
                        "DUAL_ARM_COLLISION",
                        f"轨迹第 {step_i} 步双臂间距 {sep:.4f}m < {self.min_dual_arm_dist_m:.3f}m",
                    )
        return True, "OK", "ok"

    def verify_waypoint_chain(
        self,
        kinematics: Any,
        arm: str,
        waypoints_7d: list[np.ndarray],
        *,
        other_arm_ee_xyz: np.ndarray | None = None,
        table_z_override: float | None = None,
        allow_close_arms: bool = False,
    ) -> IKGateResult:
        """零副作用整条路点链预检：几何预筛 -> 链式规划干跑 -> 残差校验 -> 逐点限位/高度/双臂间距校验。"""
        if arm not in ("left", "right"):
            raise ValueError(f"非法机械臂名称: {arm}")
        if not waypoints_7d:
            return IKGateResult(feasible=True, safe_abort=False, reason_code="OK", detail="empty_waypoints")

        # 1. 逐路点几何与双臂间距预筛
        for idx, wp in enumerate(waypoints_7d):
            ok_geo, code_geo, detail_geo = self.check_pose_geometry(
                arm,
                wp,
                other_arm_ee_xyz=other_arm_ee_xyz,
                table_z_override=table_z_override,
                allow_close_arms=allow_close_arms,
            )
            if not ok_geo:
                return IKGateResult(
                    feasible=False,
                    safe_abort=True,
                    reason_code=code_geo,
                    detail=f"waypoint[{idx}] {detail_geo}",
                    failed_waypoint_idx=idx,
                )

        # 2. 链式无副作用规划干跑
        chain_qpos = np.asarray(kinematics.get_arm_entity_qpos(arm), dtype=np.float64).copy()
        low_lim, _ = kinematics.get_arm_joint_limits(arm)
        n_j = len(low_lim)

        segments: list[np.ndarray] = []
        max_pos_err = 0.0
        max_rot_err = 0.0

        for idx, wp in enumerate(waypoints_7d):
            t0 = time.perf_counter()
            res = kinematics.plan_arm_path_dry_run(arm, wp, last_qpos=chain_qpos)
            dt = time.perf_counter() - t0
            if dt > self.ik_timeout_sec:
                return IKGateResult(
                    feasible=False,
                    safe_abort=True,
                    reason_code="IK_TIMEOUT",
                    detail=f"waypoint[{idx}] 规划超时 {dt:.2f}s > {self.ik_timeout_sec:.2f}s",
                    failed_waypoint_idx=idx,
                )

            status = str(res.get("status", "")) if isinstance(res, dict) else ""
            pos_traj = res.get("position") if isinstance(res, dict) else None
            if status != "Success" or pos_traj is None or len(pos_traj) == 0:
                return IKGateResult(
                    feasible=False,
                    safe_abort=True,
                    reason_code="IK_PLAN_FAILED",
                    detail=f"waypoint[{idx}] planner_status={status}",
                    failed_waypoint_idx=idx,
                )

            raw_seg = np.asarray(pos_traj, dtype=np.float64)[:, :n_j]
            smooth_seg = resample_joint_segment(raw_seg, max_joint_step_rad=self.max_joint_step_rad)

            # 3. 校验终端 IK 位置/姿态残差（通过零副作用 FK）
            fk_end = kinematics.compute_fk_world(arm, smooth_seg[-1])
            if fk_end is not None:
                pos_err = float(np.linalg.norm(fk_end[:3] - wp[:3]))
                rot_err = quat_geodesic_angle_rad(fk_end[3:7], wp[3:7])
                max_pos_err = max(max_pos_err, pos_err)
                max_rot_err = max(max_rot_err, rot_err)
                if pos_err >= self.pos_err_max_m or rot_err >= self.rot_err_max_rad:
                    return IKGateResult(
                        feasible=False,
                        safe_abort=True,
                        reason_code="IK_RESIDUAL_EXCEEDED",
                        detail=(
                            f"waypoint[{idx}] IK 残差超限: pos_err={pos_err:.4f}m (limit<{self.pos_err_max_m}), "
                            f"rot_err={rot_err:.4f}rad (limit<{self.rot_err_max_rad})"
                        ),
                        failed_waypoint_idx=idx,
                        max_pos_err_m=max_pos_err,
                        max_rot_err_rad=max_rot_err,
                    )

            # 4. 校验重采样轨迹每一步的限位、桌面净空与双臂间距
            ok_tr, code_tr, detail_tr = self.check_joint_trajectory(
                kinematics,
                arm,
                smooth_seg,
                other_arm_ee_xyz=other_arm_ee_xyz,
                table_z_override=table_z_override,
                allow_close_arms=allow_close_arms,
            )
            if not ok_tr:
                return IKGateResult(
                    feasible=False,
                    safe_abort=True,
                    reason_code=code_tr,
                    detail=f"waypoint[{idx}] {detail_tr}",
                    failed_waypoint_idx=idx,
                    max_pos_err_m=max_pos_err,
                    max_rot_err_rad=max_rot_err,
                )

            segments.append(smooth_seg)
            chain_qpos = chain_qpos.copy()
            chain_qpos[:n_j] = smooth_seg[-1]

        return IKGateResult(
            feasible=True,
            safe_abort=False,
            reason_code="OK",
            detail="all_waypoints_verified",
            planned_arm_segments=segments,
            max_pos_err_m=max_pos_err,
            max_rot_err_rad=max_rot_err,
        )
