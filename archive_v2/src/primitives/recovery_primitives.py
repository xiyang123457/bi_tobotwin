"""4 个冻结原子恢复原语与可插拔几何锚点解析器（AnchorResolver）。

严格红线：
- 仅允许白名单内 4 个原子原语：retract_safe / re_grasp_anchor / release_and_align / resume_dp；
- 严禁硬编码具体任务的物体名或颜色；
- 每消耗 1 步物理控制必须通过 adapter.step(..., is_recovery=True) 计入共享 EpisodeBudget；
- 所有涉及目标位姿的原语执行前必须通过零副作用 IKChecker.check_ik_chain 预检。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..config_loader import HaltConditionError
from .ik_checker import IKChecker

ALLOWED_PRIMITIVES = frozenset({"retract_safe", "re_grasp_anchor", "release_and_align", "resume_dp"})
ALLOWED_ANCHOR_REFS = frozenset({"active_object", "secondary_object", "handover_center", "goal_region"})


@dataclass
class PrimitiveResult:
    primitive: str
    status: str  # "ok" | "unreachable" | "grasp_empty" | "budget_exhausted" | "plan_failed"
    steps_used: int = 0
    detail: str = ""


class AnchorResolver:
    """模块化几何锚点解析器（geometry_anchor_interface_mode: sim_generic | rgbd_centroid）。"""

    def __init__(self, calibration: dict[str, Any], *, mode: str = "sim_generic") -> None:
        if mode not in ("sim_generic", "rgbd_centroid"):
            raise ValueError(f"不支持的 AnchorResolver 模式: {mode}（可选 sim_generic | rgbd_centroid）")
        self.calibration = calibration
        self.mode = mode
        self.table_z = float(calibration["table_and_bounds"]["table_z"])

    def resolve(self, adapter: Any, obs: dict[str, Any], anchor_ref: str) -> np.ndarray | None:
        """将符号锚点解析为世界坐标系 3D 点 [x, y, z]（零硬编码任务物体名）。"""
        if anchor_ref not in ALLOWED_ANCHOR_REFS:
            raise HaltConditionError("ILLEGAL_ANCHOR_REF", f"非法符号锚点: {anchor_ref}")

        if anchor_ref == "handover_center":
            return self._compute_handover_center()

        if self.mode == "rgbd_centroid":
            pt = self._resolve_via_rgbd_centroid(obs, anchor_ref)
            if pt is not None:
                return pt
            # 若目标深度为空，返回 None 由上层安全处理（不偷偷改模式）
            return None

        return self._resolve_via_sim_generic(adapter, anchor_ref)

    def _compute_handover_center(self) -> np.ndarray:
        polys = self.calibration["head_camera_crop_and_zones"]["zone_polygons_3d_xy"]
        pa = np.asarray(polys["A_left_arm"], dtype=np.float64)
        pb = np.asarray(polys["B_handover_right"], dtype=np.float64)
        # 取 Zone A 右边界与 Zone B 左边界交界处中心作为标定交接点
        cx = 0.5 * (float(pa[:, 0].max()) + float(pb[:, 0].min()))
        cy = 0.5 * (float(pa[:, 1].mean()) + float(pb[:, 1].mean()))
        return np.array([cx, cy, self.table_z + 0.08], dtype=np.float64)

    def _resolve_via_sim_generic(self, adapter: Any, anchor_ref: str) -> np.ndarray | None:
        actors = adapter.discover_tabletop_actors()
        dynamic_actors = [a for a in actors if not a["is_static"]]
        static_actors = [a for a in actors if a["is_static"]]

        if anchor_ref == "active_object":
            return dynamic_actors[0]["pos"].copy() if dynamic_actors else None
        if anchor_ref == "secondary_object":
            if len(dynamic_actors) >= 2:
                return dynamic_actors[1]["pos"].copy()
            return dynamic_actors[0]["pos"].copy() if dynamic_actors else None
        if anchor_ref == "goal_region":
            return static_actors[0]["pos"].copy() if static_actors else self._compute_handover_center()
        return None

    def _resolve_via_rgbd_centroid(self, obs: dict[str, Any], anchor_ref: str) -> np.ndarray | None:
        """纯视觉 RGB-D 反投影：桌面平面扣背景后提取前景簇质心（零仿真器真值）。"""
        depth = obs.get("head_depth")
        if depth is None:
            return None
        K = np.asarray(obs["head_intrinsic_cv"], dtype=np.float64)
        E = np.asarray(obs["head_extrinsic_cv"], dtype=np.float64)
        if E.shape == (3, 4):
            E4 = np.eye(4, dtype=np.float64)
            E4[:3, :] = E
        else:
            E4 = E
        T_wc = np.linalg.inv(E4)

        H, W = depth.shape[:2]
        uu, vv = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
        valid = np.isfinite(depth) & (depth > 0.1) & (depth < 3.0)
        if not np.any(valid):
            return None

        z = depth[valid]
        x_c = (uu[valid] - K[0, 2]) * z / K[0, 0]
        y_c = (vv[valid] - K[1, 2]) * z / K[1, 1]
        pts_c = np.stack([x_c, y_c, z], axis=1)
        pts_w = (T_wc[:3, :3] @ pts_c.T).T + T_wc[:3, 3].reshape(1, 3)

        tb = self.calibration["table_and_bounds"]
        x_lo, x_hi = float(tb["x_bounds"][0]), float(tb["x_bounds"][1])
        y_lo, y_hi = float(tb["y_bounds"][0]), float(tb["y_bounds"][1])

        # 过滤工作区外与桌面自身平面，并排除双臂末端附近机械臂自身像素
        left_ee = np.asarray(obs["left_ee_pose"][:3], dtype=np.float64)
        right_ee = np.asarray(obs["right_ee_pose"][:3], dtype=np.float64)
        d_left = np.linalg.norm(pts_w - left_ee.reshape(1, 3), axis=1)
        d_right = np.linalg.norm(pts_w - right_ee.reshape(1, 3), axis=1)

        if anchor_ref == "goal_region":
            # 目标薄垫/放置区接近桌面高度（0.003m ~ 0.04m），偏右侧工作区
            mask = (
                (pts_w[:, 0] >= x_lo)
                & (pts_w[:, 0] <= x_hi)
                & (pts_w[:, 1] >= y_lo)
                & (pts_w[:, 1] <= y_hi)
                & (pts_w[:, 2] >= self.table_z + 0.002)
                & (pts_w[:, 2] <= self.table_z + 0.045)
                & (d_left > 0.08)
                & (d_right > 0.08)
            )
        else:
            # 桌面操作物体高于桌面 0.015m ~ 0.30m
            mask = (
                (pts_w[:, 0] >= x_lo)
                & (pts_w[:, 0] <= x_hi)
                & (pts_w[:, 1] >= y_lo)
                & (pts_w[:, 1] <= y_hi)
                & (pts_w[:, 2] >= self.table_z + 0.015)
                & (pts_w[:, 2] <= self.table_z + 0.30)
                & (d_left > 0.08)
                & (d_right > 0.08)
            )
        fg = pts_w[mask]
        if len(fg) < 20:
            return None
        return np.median(fg, axis=0)


class RecoveryPrimitives:
    """4 个冻结原子恢复原语执行器。"""

    def __init__(
        self,
        frozen_cfg: dict[str, Any],
        calibration: dict[str, Any],
        ik_checker: IKChecker,
        anchor_resolver: AnchorResolver,
    ) -> None:
        self.s1_cfg = frozen_cfg["system1_executor"]
        self.whitelist = set(self.s1_cfg["atomic_primitives_whitelist"])
        if self.whitelist != ALLOWED_PRIMITIVES:
            raise HaltConditionError(
                "FROZEN_INVARIANT_VIOLATION",
                f"原语白名单偏离冻结规范: {sorted(self.whitelist)}",
            )
        self.calibration = calibration
        self.ik_checker = ik_checker
        self.anchor_resolver = anchor_resolver

        self.settle_hold_steps = int(self.s1_cfg.get("settle_hold_steps", 5))
        self.gripper_actuate_steps = int(self.s1_cfg.get("gripper_actuate_steps", 8))

        gcal = calibration["gripper_calibration"]
        self.grip_open = float(gcal["gripper_open_val"])
        self.grip_close = float(gcal["gripper_close_val"])
        self.hold_min = float(gcal["grasp_hold_min_opening"])
        self.hold_max = float(gcal["grasp_hold_max_opening"])

        ak = calibration["arm_kinematics"]
        self.left_topdown_q = np.asarray(ak["left_topdown_quat_wxyz"], dtype=np.float64).reshape(4)
        self.right_topdown_q = np.asarray(ak["right_topdown_quat_wxyz"], dtype=np.float64).reshape(4)

        tb = calibration["table_and_bounds"]
        self.table_z = float(tb["table_z"])
        self.z_clearance = float(tb["z_min_clearance"])
        self.z_max = float(tb["z_max"])

    def _topdown_quat(self, arm: str) -> np.ndarray:
        return self.left_topdown_q if arm == "left" else self.right_topdown_q

    def _build_action(self, obs: dict[str, Any], *, arm: str, arm_qpos_6: np.ndarray | None = None, gripper_val: float | None = None) -> np.ndarray:
        act = obs["qpos_14"].copy()
        if arm == "left":
            if arm_qpos_6 is not None:
                act[0:6] = arm_qpos_6[:6]
            if gripper_val is not None:
                act[6] = float(gripper_val)
        else:
            if arm_qpos_6 is not None:
                act[7:13] = arm_qpos_6[:6]
            if gripper_val is not None:
                act[13] = float(gripper_val)
        return act

    def _execute_joint_segment(
        self,
        adapter: Any,
        obs: dict[str, Any],
        arm: str,
        traj_nx6: np.ndarray,
        *,
        gripper_val: float,
        stride: int = 8,
    ) -> tuple[dict[str, Any], int, bool]:
        """将规划器输出的稠密关节轨迹按步长抽样并通过共享预算逐步执行。"""
        steps_used = 0
        n = len(traj_nx6)
        indices = list(range(stride - 1, n, stride))
        if not indices or indices[-1] != n - 1:
            indices.append(n - 1)

        for idx in indices:
            if adapter.budget.exhausted():
                return obs, steps_used, True
            act = self._build_action(obs, arm=arm, arm_qpos_6=traj_nx6[idx], gripper_val=gripper_val)
            obs, success, _ = adapter.step(act, is_recovery=True)
            steps_used += 1
            if success:
                return obs, steps_used, False
        return obs, steps_used, False

    def _actuate_gripper(
        self,
        adapter: Any,
        obs: dict[str, Any],
        arm: str,
        target_grip: float,
        steps: int | None = None,
    ) -> tuple[dict[str, Any], int, bool]:
        n_steps = self.gripper_actuate_steps if steps is None else int(steps)
        steps_used = 0
        for _ in range(n_steps):
            if adapter.budget.exhausted():
                return obs, steps_used, True
            act = self._build_action(obs, arm=arm, gripper_val=target_grip)
            obs, success, _ = adapter.step(act, is_recovery=True)
            steps_used += 1
            if success:
                return obs, steps_used, False
        return obs, steps_used, False

    def _interpolate_to_ready(self, adapter: Any, obs: dict[str, Any], arm: str, n_steps: int = 12) -> tuple[dict[str, Any], int, bool]:
        ready_q = adapter.get_arm_ready_qpos(arm)[:6]
        cur_q = obs["qpos_14"][0:6] if arm == "left" else obs["qpos_14"][7:13]
        cur_g = obs["left_gripper"] if arm == "left" else obs["right_gripper"]
        traj = np.linspace(cur_q, ready_q, num=n_steps + 1)[1:]
        return self._execute_joint_segment(adapter, obs, arm, traj, gripper_val=cur_g, stride=1)

    def execute_step(
        self,
        step_spec: dict[str, Any],
        *,
        adapter: Any,
        obs: dict[str, Any],
        dp_controller: Any | None = None,
    ) -> tuple[PrimitiveResult, dict[str, Any]]:
        """执行 Playbook recovery_seq 中的单个原语步骤。"""
        name = str(step_spec.get("primitive", ""))
        if name not in self.whitelist:
            raise HaltConditionError(
                "ILLEGAL_PRIMITIVE",
                f"Playbook 请求了不在白名单内的原语 '{name}'，仅允许: {sorted(self.whitelist)}",
                {"step_spec": step_spec},
            )

        if name == "retract_safe":
            return self.retract_safe(
                adapter,
                obs,
                arm=str(step_spec["arm"]),
                open_gripper_first=bool(step_spec.get("open_gripper_first", False)),
                return_to_ready=bool(step_spec.get("return_to_ready", False)),
            )
        if name == "re_grasp_anchor":
            return self.re_grasp_anchor(
                adapter,
                obs,
                arm=str(step_spec["arm"]),
                anchor_ref=str(step_spec["anchor_ref"]),
                is_zone_c_ood=bool(step_spec.get("is_zone_c_ood", False)),
            )
        if name == "release_and_align":
            return self.release_and_align(
                adapter,
                obs,
                arm=str(step_spec["arm"]),
                anchor_ref=str(step_spec["anchor_ref"]),
                is_zone_c_ood=bool(step_spec.get("is_zone_c_ood", False)),
            )
        if name == "resume_dp":
            return self.resume_dp(
                adapter,
                obs,
                park_arm=step_spec.get("park_arm"),
                dp_controller=dp_controller,
            )
        raise AssertionError("unreachable")

    def retract_safe(
        self,
        adapter: Any,
        obs: dict[str, Any],
        *,
        arm: str,
        open_gripper_first: bool = False,
        return_to_ready: bool = False,
    ) -> tuple[PrimitiveResult, dict[str, Any]]:
        total_steps = 0
        if open_gripper_first:
            obs, used, exhausted = self._actuate_gripper(adapter, obs, arm, self.grip_open, steps=4)
            total_steps += used
            if exhausted:
                return PrimitiveResult("retract_safe", "budget_exhausted", total_steps), obs

        cur_ee = obs["left_ee_pose"] if arm == "left" else obs["right_ee_pose"]
        lift_pose = cur_ee.copy()
        lift_pose[2] = min(self.z_max - 0.04, max(float(cur_ee[2]) + 0.12, self.table_z + 0.18))
        lift_pose[3:7] = self._topdown_quat(arm)

        ik_res = self.ik_checker.check_ik_chain(adapter, arm, [lift_pose], is_zone_c_ood=False)
        if ik_res.ok and ik_res.planned_segments:
            cur_g = obs["left_gripper"] if arm == "left" else obs["right_gripper"]
            obs, used, exhausted = self._execute_joint_segment(
                adapter, obs, arm, ik_res.planned_segments[0], gripper_val=cur_g
            )
            total_steps += used
            if exhausted:
                return PrimitiveResult("retract_safe", "budget_exhausted", total_steps), obs
        elif not return_to_ready:
            # 末端受限时安全回退到关节空间 ready 位姿（不撞桌）
            obs, used, exhausted = self._interpolate_to_ready(adapter, obs, arm, n_steps=10)
            total_steps += used
            if exhausted:
                return PrimitiveResult("retract_safe", "budget_exhausted", total_steps), obs

        if return_to_ready:
            obs, used, exhausted = self._interpolate_to_ready(adapter, obs, arm, n_steps=12)
            total_steps += used
            if exhausted:
                return PrimitiveResult("retract_safe", "budget_exhausted", total_steps), obs

        return PrimitiveResult("retract_safe", "ok", total_steps), obs

    def re_grasp_anchor(
        self,
        adapter: Any,
        obs: dict[str, Any],
        *,
        arm: str,
        anchor_ref: str,
        is_zone_c_ood: bool = False,
    ) -> tuple[PrimitiveResult, dict[str, Any]]:
        if is_zone_c_ood:
            return PrimitiveResult("re_grasp_anchor", "unreachable", 0, "zone_c_ood_flagged"), obs

        anchor_xyz = self.anchor_resolver.resolve(adapter, obs, anchor_ref)
        if anchor_xyz is None:
            return PrimitiveResult("re_grasp_anchor", "unreachable", 0, f"anchor_unresolved:{anchor_ref}"), obs

        q = self._topdown_quat(arm)
        grasp_z = max(self.table_z + self.z_clearance + 0.012, float(anchor_xyz[2]))
        pre_z = min(self.z_max - 0.04, grasp_z + 0.11)
        lift_z = min(self.z_max - 0.04, grasp_z + 0.13)

        wp_pre = np.concatenate([anchor_xyz[:2], [pre_z], q])
        wp_grasp = np.concatenate([anchor_xyz[:2], [grasp_z], q])
        wp_lift = np.concatenate([anchor_xyz[:2], [lift_z], q])

        # 零副作用整条路点链 IK 预检
        ik_res = self.ik_checker.check_ik_chain(
            adapter, arm, [wp_pre, wp_grasp, wp_lift], is_zone_c_ood=is_zone_c_ood
        )
        if not ik_res.ok:
            return PrimitiveResult("re_grasp_anchor", "unreachable", 0, ik_res.reason), obs

        total_steps = 0
        # 1. 张开夹爪并移至预抓取位
        obs, used, exhausted = self._actuate_gripper(adapter, obs, arm, self.grip_open, steps=4)
        total_steps += used
        if exhausted:
            return PrimitiveResult("re_grasp_anchor", "budget_exhausted", total_steps), obs

        obs, used, exhausted = self._execute_joint_segment(
            adapter, obs, arm, ik_res.planned_segments[0], gripper_val=self.grip_open
        )
        total_steps += used
        if exhausted:
            return PrimitiveResult("re_grasp_anchor", "budget_exhausted", total_steps), obs

        # 2. 垂直下降至抓取位
        obs, used, exhausted = self._execute_joint_segment(
            adapter, obs, arm, ik_res.planned_segments[1], gripper_val=self.grip_open
        )
        total_steps += used
        if exhausted:
            return PrimitiveResult("re_grasp_anchor", "budget_exhausted", total_steps), obs

        # 3. 闭合夹爪
        obs, used, exhausted = self._actuate_gripper(adapter, obs, arm, self.grip_close)
        total_steps += used
        if exhausted:
            return PrimitiveResult("re_grasp_anchor", "budget_exhausted", total_steps), obs

        # 4. 抬升并做真实夹爪开度抓取校验
        obs, used, exhausted = self._execute_joint_segment(
            adapter, obs, arm, ik_res.planned_segments[2], gripper_val=self.grip_close
        )
        total_steps += used
        if exhausted:
            return PrimitiveResult("re_grasp_anchor", "budget_exhausted", total_steps), obs

        grip_now = float(obs["left_gripper"] if arm == "left" else obs["right_gripper"])
        if not (self.hold_min <= grip_now <= self.hold_max):
            return (
                PrimitiveResult(
                    "re_grasp_anchor",
                    "grasp_empty",
                    total_steps,
                    f"grip={grip_now:.4f} outside [{self.hold_min:.4f}, {self.hold_max:.4f}]",
                ),
                obs,
            )

        return PrimitiveResult("re_grasp_anchor", "ok", total_steps, f"grip={grip_now:.4f}"), obs

    def release_and_align(
        self,
        adapter: Any,
        obs: dict[str, Any],
        *,
        arm: str,
        anchor_ref: str,
        is_zone_c_ood: bool = False,
    ) -> tuple[PrimitiveResult, dict[str, Any]]:
        if is_zone_c_ood:
            return PrimitiveResult("release_and_align", "unreachable", 0, "zone_c_ood_flagged"), obs

        anchor_xyz = self.anchor_resolver.resolve(adapter, obs, anchor_ref)
        if anchor_xyz is None:
            return PrimitiveResult("release_and_align", "unreachable", 0, f"anchor_unresolved:{anchor_ref}"), obs

        q = self._topdown_quat(arm)
        place_z = max(self.table_z + self.z_clearance + 0.03, float(anchor_xyz[2]) + 0.04)
        pre_z = min(self.z_max - 0.04, place_z + 0.12)

        wp_pre = np.concatenate([anchor_xyz[:2], [pre_z], q])
        wp_place = np.concatenate([anchor_xyz[:2], [place_z], q])
        wp_retreat = np.concatenate([anchor_xyz[:2], [pre_z], q])

        ik_res = self.ik_checker.check_ik_chain(
            adapter, arm, [wp_pre, wp_place, wp_retreat], is_zone_c_ood=is_zone_c_ood
        )
        if not ik_res.ok:
            return PrimitiveResult("release_and_align", "unreachable", 0, ik_res.reason), obs

        total_steps = 0
        # 1. 持物移至目标上方
        obs, used, exhausted = self._execute_joint_segment(
            adapter, obs, arm, ik_res.planned_segments[0], gripper_val=self.grip_close
        )
        total_steps += used
        if exhausted:
            return PrimitiveResult("release_and_align", "budget_exhausted", total_steps), obs

        # 2. 垂直下降对准
        obs, used, exhausted = self._execute_joint_segment(
            adapter, obs, arm, ik_res.planned_segments[1], gripper_val=self.grip_close
        )
        total_steps += used
        if exhausted:
            return PrimitiveResult("release_and_align", "budget_exhausted", total_steps), obs

        # 3. 稳定张开夹爪释放
        obs, used, exhausted = self._actuate_gripper(adapter, obs, arm, self.grip_open)
        total_steps += used
        if exhausted:
            return PrimitiveResult("release_and_align", "budget_exhausted", total_steps), obs

        # 4. 垂直撤离防碰倒物体
        obs, used, exhausted = self._execute_joint_segment(
            adapter, obs, arm, ik_res.planned_segments[2], gripper_val=self.grip_open
        )
        total_steps += used
        if exhausted:
            return PrimitiveResult("release_and_align", "budget_exhausted", total_steps), obs

        return PrimitiveResult("release_and_align", "ok", total_steps), obs

    def resume_dp(
        self,
        adapter: Any,
        obs: dict[str, Any],
        *,
        park_arm: str | None = None,
        dp_controller: Any | None = None,
    ) -> tuple[PrimitiveResult, dict[str, Any]]:
        """交还控制权协议：可选撤回非活跃臂 -> 静止稳姿 settle_hold_steps 步 -> Flush Chunk + Re-seed Obs。"""
        total_steps = 0
        if park_arm in ("left", "right"):
            obs, used, exhausted = self._interpolate_to_ready(adapter, obs, park_arm, n_steps=10)
            total_steps += used
            if exhausted:
                return PrimitiveResult("resume_dp", "budget_exhausted", total_steps), obs

        # 零速度稳住 4-5 步消除残余晃动
        hold_action = obs["qpos_14"].copy()
        for _ in range(self.settle_hold_steps):
            if adapter.budget.exhausted():
                return PrimitiveResult("resume_dp", "budget_exhausted", total_steps), obs
            obs, success, _ = adapter.step(hold_action, is_recovery=True)
            total_steps += 1
            if success:
                break

        # Flush Chunk + Re-seed Obs（规范 2.3 节硬约束）
        if dp_controller is not None:
            dp_controller.handoff_after_recovery(obs)

        return PrimitiveResult("resume_dp", "ok", total_steps), obs
