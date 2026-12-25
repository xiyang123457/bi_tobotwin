"""零副作用 IK 链预检器（IKChecker）。

严格遵循规范 2.3 节：
1. Zone C 标记拦截（零步数直接返回 unreachable）；
2. AABB 桌面边界、安全高度间隙（z >= table_z + z_min_clearance）与臂展半径（0.14m <= d <= 0.58m）预筛；
3. 整条路点链无副作用规划器干跑（仅调用 robot.{left,right}_plan_path，绝不驱动物理仿真）；
4. 关节限位安全裕量（joint_limit_margin_rad = 0.05）校验；
5. 四元数合法性检查（SAPIEN wxyz 格式）。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..config_loader import HaltConditionError


@dataclass
class IKChainCheckResult:
    ok: bool
    status: str  # "ok" | "unreachable" | "plan_failed"
    reason: str = ""
    failed_waypoint_idx: int | None = None
    planned_segments: list[np.ndarray] = field(default_factory=list)


class IKChecker:
    """零副作用整条路点链 IK 预检器。"""

    def __init__(self, frozen_cfg: dict[str, Any], calibration: dict[str, Any]) -> None:
        self.s1_cfg = frozen_cfg["system1_executor"]
        self.calibration = calibration
        self.joint_limit_margin = float(self.s1_cfg.get("joint_limit_margin_rad", 0.05))

        tb = calibration["table_and_bounds"]
        self.table_z = float(tb["table_z"])
        self.z_min_clearance = float(tb["z_min_clearance"])
        self.z_max = float(tb["z_max"])
        self.x_bounds = (float(tb["x_bounds"][0]), float(tb["x_bounds"][1]))
        self.y_bounds = (float(tb["y_bounds"][0]), float(tb["y_bounds"][1]))

        ak = calibration["arm_kinematics"]
        self.left_base_xyz = np.asarray(ak["left_base_xyz"], dtype=np.float64).reshape(3)
        self.right_base_xyz = np.asarray(ak["right_base_xyz"], dtype=np.float64).reshape(3)
        self.min_reach = float(ak["min_arm_reach"])
        self.max_reach = float(ak["max_arm_reach"])

    def is_pose_within_workspace(self, arm: str, pose_7d: np.ndarray) -> tuple[bool, str]:
        """纯几何预筛：四元数合法性、桌面防穿透间隙、AABB 与单臂臂展半径。"""
        p = np.asarray(pose_7d, dtype=np.float64).reshape(7)
        xyz = p[:3]
        quat_wxyz = p[3:7]

        qnorm = float(np.linalg.norm(quat_wxyz))
        if not np.isfinite(qnorm) or abs(qnorm - 1.0) > 1e-2:
            raise HaltConditionError(
                "QUATERNION_OR_FRAME_ANOMALY",
                f"目标位姿四元数（SAPIEN wxyz）范数异常: {quat_wxyz.tolist()} (norm={qnorm:.4f})",
                {"arm": arm, "target_pose": p.tolist()},
            )

        if not np.all(np.isfinite(xyz)):
            return False, "non_finite_xyz"

        min_z = self.table_z + self.z_min_clearance
        if xyz[2] < min_z:
            return False, f"below_table_clearance (z={xyz[2]:.4f} < {min_z:.4f})"
        if xyz[2] > self.z_max:
            return False, f"above_z_max (z={xyz[2]:.4f} > {self.z_max:.4f})"
        if not (self.x_bounds[0] <= xyz[0] <= self.x_bounds[1]):
            return False, f"x_out_of_bounds (x={xyz[0]:.4f} not in {self.x_bounds})"
        if not (self.y_bounds[0] <= xyz[1] <= self.y_bounds[1]):
            return False, f"y_out_of_bounds (y={xyz[1]:.4f} not in {self.y_bounds})"

        base = self.left_base_xyz if arm == "left" else self.right_base_xyz
        dist = float(np.linalg.norm(xyz - base))
        if dist < self.min_reach:
            return False, f"inside_min_reach (d={dist:.4f} < {self.min_reach:.4f})"
        if dist > self.max_reach:
            return False, f"beyond_max_reach (d={dist:.4f} > {self.max_reach:.4f})"
        return True, "ok"

    def check_ik_chain(
        self,
        adapter: Any,
        arm: str,
        waypoints_7d: list[np.ndarray],
        *,
        is_zone_c_ood: bool = False,
    ) -> IKChainCheckResult:
        """依次执行 Zone C 拦截 -> 几何预筛 -> 无副作用链式规划干跑 -> 关节限位裕量检查。"""
        if arm not in ("left", "right"):
            raise ValueError(f"非法机械臂名称: {arm}")

        # 1. Zone C 标记拦截（零步数安全退出）
        if is_zone_c_ood:
            return IKChainCheckResult(ok=False, status="unreachable", reason="zone_c_ood_flagged")

        if not waypoints_7d:
            return IKChainCheckResult(ok=True, status="ok", reason="empty_waypoints")

        # 2. 逐路点 AABB 与臂展半径预筛
        for idx, wp in enumerate(waypoints_7d):
            ok_ws, reason_ws = self.is_pose_within_workspace(arm, wp)
            if not ok_ws:
                return IKChainCheckResult(
                    ok=False,
                    status="unreachable",
                    reason=f"waypoint[{idx}] {reason_ws}",
                    failed_waypoint_idx=idx,
                )

        # 3. 整条路点链无副作用规划器干跑（绝不调用 env.take_action 或 scene.step）
        chain_qpos = adapter.get_arm_entity_qpos(arm)
        low_lim, high_lim = adapter.get_arm_joint_limits(arm)
        n_arm_joints = len(low_lim)

        planned_segments: list[np.ndarray] = []
        for idx, wp in enumerate(waypoints_7d):
            res = adapter.plan_arm_path_dry_run(arm, wp, last_qpos=chain_qpos)
            status = str(res.get("status", ""))
            pos_traj = res.get("position")
            if status != "Success" or pos_traj is None or len(pos_traj) == 0:
                return IKChainCheckResult(
                    ok=False,
                    status="unreachable",
                    reason=f"waypoint[{idx}] planner_status={status}",
                    failed_waypoint_idx=idx,
                )
            pos_arr = np.asarray(pos_traj, dtype=np.float64)
            if pos_arr.ndim != 2 or pos_arr.shape[1] < n_arm_joints:
                raise HaltConditionError(
                    "INTERFACE_CONTRACT_CONFLICT",
                    f"规划器返回关节轨迹维度异常: {pos_arr.shape}，预期 >= {n_arm_joints} 维",
                    {"arm": arm, "waypoint_idx": idx},
                )
            arm_traj = pos_arr[:, :n_arm_joints]

            # 4. 关节限位安全裕量检查
            if np.any(arm_traj < (low_lim + self.joint_limit_margin)) or np.any(
                arm_traj > (high_lim - self.joint_limit_margin)
            ):
                return IKChainCheckResult(
                    ok=False,
                    status="unreachable",
                    reason=f"waypoint[{idx}] joint_limit_margin_violated",
                    failed_waypoint_idx=idx,
                )

            planned_segments.append(arm_traj)
            # 链式推进下一个路点的干跑起点 qpos（仅更新本地副本，零仿真副作用）
            chain_qpos = chain_qpos.copy()
            chain_qpos[:n_arm_joints] = arm_traj[-1]

        return IKChainCheckResult(
            ok=True,
            status="ok",
            reason="all_waypoints_verified",
            planned_segments=planned_segments,
        )
