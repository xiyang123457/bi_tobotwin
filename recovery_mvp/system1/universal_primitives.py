"""Guard 4：5 个跨任务零修改复用的通用参数化恢复原语（universal_primitives.py）。

硬红线（AST 静态门禁强制审计）：
1. 固定仅提供 5 个任务无关通用原语：
   - release_and_retreat
   - yield_to_safe
   - align_to_pose
   - push_to_region
   - grasp_target
2. 所有原语仅输出规划好的 14D 关节轨迹序列 traj [T, 14] 与可行性标志 feasible: bool，
   绝不直接推进仿真（统一由外层经 BudgetedEnvWrapper 扣步并持续喂入观测队列）；
3. 生成轨迹前必须经过 IKSafetyGate 零副作用预检，不可达直接返回 (empty, False) 触发 SAFE_ABORT；
4. 严禁任何任务名分支、颜色字面量、硬编码世界坐标或特权状态访问；
5. 夹爪指令严格使用标定控制值（open_cmd=1.0 / close_cmd=0.0），彻底杜绝把物理开度回写导致持物松脱。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from .ik_safety_gate import IKSafetyGate, resample_joint_segment

ArmSide = Literal["left", "right"]
AlignArmArg = Literal["left", "right", "both"]

ALLOWED_UNIVERSAL_PRIMITIVES: frozenset[str] = frozenset(
    {
        "release_and_retreat",
        "yield_to_safe",
        "align_to_pose",
        "push_to_region",
        "grasp_target",
    }
)


@dataclass
class PrimitiveContext:
    """运行期注入的纯本体运动学、安全门控与当前合法末端观测。"""

    kinematics: Any
    ik_gate: IKSafetyGate
    calibration: dict[str, Any]
    ee_pose_left: np.ndarray
    ee_pose_right: np.ndarray
    table_z_estimate: float | None = None
    gripper_actuate_steps: int = 6

    @property
    def open_cmd(self) -> float:
        return float(self.calibration.get("gripper_open_cmd", 1.0))

    @property
    def close_cmd(self) -> float:
        return float(self.calibration.get("gripper_close_cmd", 0.0))

    def topdown_quat(self, arm: ArmSide) -> np.ndarray:
        key = "left_topdown_quat_wxyz" if arm == "left" else "right_topdown_quat_wxyz"
        q = np.asarray(self.calibration[key], dtype=np.float64).reshape(4)
        return q / float(np.linalg.norm(q))

    def ee_pose(self, arm: ArmSide) -> np.ndarray:
        return np.asarray(self.ee_pose_left if arm == "left" else self.ee_pose_right, dtype=np.float64).reshape(7)

    def other_ee_xyz(self, arm: ArmSide) -> np.ndarray:
        other = self.ee_pose_right if arm == "left" else self.ee_pose_left
        return np.asarray(other[:3], dtype=np.float64).reshape(3)


@dataclass
class PrimitivePlanResult:
    primitive: str
    traj: np.ndarray  # shape [T, 14]
    feasible: bool
    safe_abort: bool
    reason_code: str
    detail: str = ""


def _empty_traj() -> np.ndarray:
    return np.zeros((0, 14), dtype=np.float64)


def _euler_rpy_to_quat_wxyz(rpy: np.ndarray) -> np.ndarray:
    r, p, y = float(rpy[0]), float(rpy[1]), float(rpy[2])
    cr, sr = np.cos(0.5 * r), np.sin(0.5 * r)
    cp, sp = np.cos(0.5 * p), np.sin(0.5 * p)
    cy, sy = np.cos(0.5 * y), np.sin(0.5 * y)
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y_q = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    q = np.array([w, x, y_q, z], dtype=np.float64)
    return q / float(np.linalg.norm(q))


def _quat_mul_wxyz(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    q = np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )
    return q / float(np.linalg.norm(q))


def _yaw_adjusted_topdown_quat(base_quat_wxyz: np.ndarray, yaw_rad: float) -> np.ndarray:
    if abs(float(yaw_rad)) < 1e-6:
        return base_quat_wxyz.copy()
    qz = np.array([np.cos(0.5 * yaw_rad), 0.0, 0.0, np.sin(0.5 * yaw_rad)], dtype=np.float64)
    return _quat_mul_wxyz(qz, base_quat_wxyz)


def _preserve_grip_cmd(qpos_curr: np.ndarray, arm: ArmSide, open_cmd: float, close_cmd: float) -> float:
    """将当前夹爪状态量化回显式控制指令（open_cmd 或 close_cmd），避免回写中间物理开度导致松脱。"""
    raw = float(qpos_curr[6] if arm == "left" else qpos_curr[13])
    mid = 0.5 * (open_cmd + close_cmd)
    if close_cmd < open_cmd:
        return close_cmd if raw < mid else open_cmd
    return close_cmd if raw > mid else open_cmd


def _pack_arm_segment_14d(
    base_qpos_14d: np.ndarray,
    arm: ArmSide,
    arm_seg_nx6: np.ndarray,
    gripper_cmd: float,
) -> np.ndarray:
    n = arm_seg_nx6.shape[0]
    out = np.repeat(np.asarray(base_qpos_14d, dtype=np.float64).reshape(1, 14), n, axis=0)
    if arm == "left":
        out[:, 0:6] = arm_seg_nx6[:, :6]
        out[:, 6] = float(gripper_cmd)
    else:
        out[:, 7:13] = arm_seg_nx6[:, :6]
        out[:, 13] = float(gripper_cmd)
    return out


def _pack_gripper_hold_14d(base_qpos_14d: np.ndarray, arm: ArmSide, gripper_cmd: float, n_frames: int) -> np.ndarray:
    n = max(1, int(n_frames))
    out = np.repeat(np.asarray(base_qpos_14d, dtype=np.float64).reshape(1, 14), n, axis=0)
    if arm == "left":
        out[:, 6] = float(gripper_cmd)
    else:
        out[:, 13] = float(gripper_cmd)
    return out


def release_and_retreat(
    qpos_curr: np.ndarray,
    arm: ArmSide,
    retreat_dist_m: float = 0.06,
    open_gripper: bool = True,
    *,
    ctx: PrimitiveContext,
) -> tuple[np.ndarray, bool]:
    """原语 1：张开（可选）指定夹爪，沿 +Z 安全退避 retreat_dist_m，解除卡死或误抓。"""
    q_cur = np.asarray(qpos_curr, dtype=np.float64).reshape(14).copy()
    grip_cmd = ctx.open_cmd if open_gripper else _preserve_grip_cmd(q_cur, arm, ctx.open_cmd, ctx.close_cmd)

    parts: list[np.ndarray] = []
    if open_gripper:
        parts.append(_pack_gripper_hold_14d(q_cur, arm, ctx.open_cmd, ctx.gripper_actuate_steps))
        q_cur = parts[-1][-1].copy()

    ee = ctx.ee_pose(arm)
    t_z = ctx.ik_gate.table_z if ctx.table_z_estimate is None else float(ctx.table_z_estimate)
    target_z = min(ctx.ik_gate.z_max - 0.03, max(float(ee[2]) + float(retreat_dist_m), t_z + 0.08))
    wp_retreat = np.concatenate([ee[:2], [target_z], ctx.topdown_quat(arm)])

    gate = ctx.ik_gate.verify_waypoint_chain(
        ctx.kinematics,
        arm,
        [wp_retreat],
        other_arm_ee_xyz=ctx.other_ee_xyz(arm),
        table_z_override=t_z,
        allow_close_arms=False,
    )
    if not gate.feasible or not gate.planned_arm_segments:
        return _empty_traj(), False

    parts.append(_pack_arm_segment_14d(q_cur, arm, gate.planned_arm_segments[0], grip_cmd))
    return np.concatenate(parts, axis=0), True


def yield_to_safe(
    qpos_curr: np.ndarray,
    arm: ArmSide,
    *,
    ctx: PrimitiveContext,
) -> tuple[np.ndarray, bool]:
    """原语 2：将非主动臂平滑移回机器人本体固定安全待命关节角，消除双臂干涉与遮挡。"""
    q_cur = np.asarray(qpos_curr, dtype=np.float64).reshape(14).copy()
    ready_arm_q = np.asarray(ctx.kinematics.get_arm_ready_qpos(arm), dtype=np.float64)[:6]
    cur_arm_q = q_cur[0:6] if arm == "left" else q_cur[7:13]

    raw_interp = np.linspace(cur_arm_q, ready_arm_q, num=16)[1:]
    smooth_seg = resample_joint_segment(raw_interp, max_joint_step_rad=ctx.ik_gate.max_joint_step_rad)
    t_z = ctx.ik_gate.table_z if ctx.table_z_estimate is None else float(ctx.table_z_estimate)

    ok_tr, _, _ = ctx.ik_gate.check_joint_trajectory(
        ctx.kinematics,
        arm,
        smooth_seg,
        other_arm_ee_xyz=ctx.other_ee_xyz(arm),
        table_z_override=t_z,
        allow_close_arms=False,
    )
    if not ok_tr:
        return _empty_traj(), False

    grip_cmd = _preserve_grip_cmd(q_cur, arm, ctx.open_cmd, ctx.close_cmd)
    return _pack_arm_segment_14d(q_cur, arm, smooth_seg, grip_cmd), True


def _plan_single_arm_joint_reset(
    q_cur: np.ndarray,
    arm: ArmSide,
    tgt_arm_q: np.ndarray,
    *,
    ctx: PrimitiveContext,
    t_z: float,
    allow_close_arms: bool,
) -> tuple[np.ndarray, bool]:
    """在关节空间生成经过 IKSafetyGate 全程预检的单臂吸引域复位轨迹段（[T, 6]）。"""
    cur_arm_q = q_cur[0:6] if arm == "left" else q_cur[7:13]
    raw_interp = np.linspace(cur_arm_q, tgt_arm_q, num=16)[1:]
    smooth_seg = resample_joint_segment(raw_interp, max_joint_step_rad=ctx.ik_gate.max_joint_step_rad)
    ok_tr, code_tr, _ = ctx.ik_gate.check_joint_trajectory(
        ctx.kinematics,
        arm,
        smooth_seg,
        other_arm_ee_xyz=ctx.other_ee_xyz(arm),
        table_z_override=t_z,
        allow_close_arms=allow_close_arms,
    )
    if ok_tr:
        return smooth_seg, True

    # 若直线关节插值触及桌面净空，则先沿 +Z 安全抬离后再关节复位（全程仍经 IKSafetyGate 严格预检）
    if code_tr == "TABLE_CLEARANCE_VIOLATED":
        ee = ctx.ee_pose(arm)
        lift_z = min(ctx.ik_gate.z_max - 0.03, max(float(ee[2]) + 0.06, t_z + 0.10))
        wp_lift = np.concatenate([ee[:2], [lift_z], ctx.topdown_quat(arm)])
        gate_lift = ctx.ik_gate.verify_waypoint_chain(
            ctx.kinematics,
            arm,
            [wp_lift],
            other_arm_ee_xyz=ctx.other_ee_xyz(arm),
            table_z_override=t_z,
            allow_close_arms=allow_close_arms,
        )
        if gate_lift.feasible and gate_lift.planned_arm_segments:
            lift_seg = gate_lift.planned_arm_segments[0]
            mid_q = lift_seg[-1]
            raw_interp2 = np.linspace(mid_q, tgt_arm_q, num=16)[1:]
            smooth_seg2 = resample_joint_segment(raw_interp2, max_joint_step_rad=ctx.ik_gate.max_joint_step_rad)
            ok_tr2, _, _ = ctx.ik_gate.check_joint_trajectory(
                ctx.kinematics,
                arm,
                smooth_seg2,
                other_arm_ee_xyz=ctx.other_ee_xyz(arm),
                table_z_override=t_z,
                allow_close_arms=allow_close_arms,
            )
            if ok_tr2:
                return np.concatenate([lift_seg, smooth_seg2], axis=0), True

    return np.zeros((0, 6), dtype=np.float64), False


def align_to_pose(
    qpos_curr: np.ndarray,
    arm: AlignArmArg,
    target_xyz: np.ndarray | None = None,
    pre_offset_z: float = 0.08,
    approach_rpy: np.ndarray | None = None,
    target_qpos_14d: np.ndarray | None = None,
    *,
    ctx: PrimitiveContext,
    allow_close_arms: bool = False,
) -> tuple[np.ndarray, bool]:
    """原语 3：支持笛卡尔预备位对齐或关节空间吸引域关键帧锚点安全复位（保留夹爪持物保护）。"""
    q_cur = np.asarray(qpos_curr, dtype=np.float64).reshape(14).copy()
    t_z = ctx.ik_gate.table_z if ctx.table_z_estimate is None else float(ctx.table_z_estimate)

    # 模式 A：Reset-to-Basin 关节空间锚点安全复位（由 PlaybookRouter 绑定 $stage_anchor_qpos）
    if target_qpos_14d is not None:
        tgt_q14 = np.asarray(target_qpos_14d, dtype=np.float64).reshape(14)
        if not np.all(np.isfinite(tgt_q14)):
            return _empty_traj(), False

        if arm == "both":
            seg_l, ok_l = _plan_single_arm_joint_reset(
                q_cur, "left", tgt_q14[0:6], ctx=ctx, t_z=t_z, allow_close_arms=allow_close_arms
            )
            seg_r, ok_r = _plan_single_arm_joint_reset(
                q_cur, "right", tgt_q14[7:13], ctx=ctx, t_z=t_z, allow_close_arms=allow_close_arms
            )
            if not (ok_l and ok_r):
                return _empty_traj(), False
            n_max = max(seg_l.shape[0], seg_r.shape[0])
            if seg_l.shape[0] < n_max:
                seg_l = np.concatenate([seg_l, np.repeat(seg_l[-1:], n_max - seg_l.shape[0], axis=0)], axis=0)
            if seg_r.shape[0] < n_max:
                seg_r = np.concatenate([seg_r, np.repeat(seg_r[-1:], n_max - seg_r.shape[0], axis=0)], axis=0)

            # 同步运动时逐帧核查双臂末端最小安全间距
            if not allow_close_arms:
                for step_i in range(n_max):
                    fk_l = ctx.kinematics.compute_fk_world("left", seg_l[step_i])
                    fk_r = ctx.kinematics.compute_fk_world("right", seg_r[step_i])
                    if fk_l is not None and fk_r is not None:
                        sep = float(np.linalg.norm(fk_l[:3] - fk_r[:3]))
                        if sep < ctx.ik_gate.min_dual_arm_dist_m:
                            return _empty_traj(), False

            grip_l = _preserve_grip_cmd(q_cur, "left", ctx.open_cmd, ctx.close_cmd)
            grip_r = _preserve_grip_cmd(q_cur, "right", ctx.open_cmd, ctx.close_cmd)
            out = np.repeat(q_cur.reshape(1, 14), n_max, axis=0)
            out[:, 0:6] = seg_l
            out[:, 6] = grip_l
            out[:, 7:13] = seg_r
            out[:, 13] = grip_r
            return out, True

        if arm not in ("left", "right"):
            return _empty_traj(), False
        tgt_arm_q = tgt_q14[0:6] if arm == "left" else tgt_q14[7:13]
        seg, ok_seg = _plan_single_arm_joint_reset(
            q_cur, arm, tgt_arm_q, ctx=ctx, t_z=t_z, allow_close_arms=allow_close_arms
        )
        if not ok_seg:
            return _empty_traj(), False
        grip_cmd = _preserve_grip_cmd(q_cur, arm, ctx.open_cmd, ctx.close_cmd)
        return _pack_arm_segment_14d(q_cur, arm, seg, grip_cmd), True

    # 模式 B：笛卡尔末端预备姿态对齐
    if target_xyz is None or arm not in ("left", "right"):
        return _empty_traj(), False
    tgt = np.asarray(target_xyz, dtype=np.float64).reshape(3)
    if not np.all(np.isfinite(tgt)):
        return _empty_traj(), False

    quat = ctx.topdown_quat(arm) if approach_rpy is None else _euler_rpy_to_quat_wxyz(np.asarray(approach_rpy, dtype=np.float64))
    goal_xyz = tgt + np.array([0.0, 0.0, float(pre_offset_z)], dtype=np.float64)
    goal_xyz[2] = min(ctx.ik_gate.z_max - 0.03, max(goal_xyz[2], t_z + ctx.ik_gate.table_z_clearance_m + 0.01))
    wp_goal = np.concatenate([goal_xyz, quat])

    gate = ctx.ik_gate.verify_waypoint_chain(
        ctx.kinematics,
        arm,
        [wp_goal],
        other_arm_ee_xyz=ctx.other_ee_xyz(arm),
        table_z_override=t_z,
        allow_close_arms=allow_close_arms,
    )
    if not gate.feasible or not gate.planned_arm_segments:
        return _empty_traj(), False

    grip_cmd = _preserve_grip_cmd(q_cur, arm, ctx.open_cmd, ctx.close_cmd)
    return _pack_arm_segment_14d(q_cur, arm, gate.planned_arm_segments[0], grip_cmd), True


def push_to_region(
    qpos_curr: np.ndarray,
    arm: ArmSide,
    src_xyz: np.ndarray,
    dst_xyz: np.ndarray,
    clearance_z: float = 0.05,
    *,
    ctx: PrimitiveContext,
) -> tuple[np.ndarray, bool]:
    """原语 4：闭爪从 src_xyz 沿 src->dst 反向退避下压，将目标水平推回 dst_xyz 后抬起（全程经 IKSafetyGate 严格预检）。"""
    q_cur = np.asarray(qpos_curr, dtype=np.float64).reshape(14).copy()
    src = np.asarray(src_xyz, dtype=np.float64).reshape(3)
    dst = np.asarray(dst_xyz, dtype=np.float64).reshape(3)
    if not (np.all(np.isfinite(src)) and np.all(np.isfinite(dst))):
        return _empty_traj(), False

    delta_xy = dst[:2] - src[:2]
    norm_xy = float(np.linalg.norm(delta_xy))
    if norm_xy < 1e-4:
        return _empty_traj(), False
    dir_xy = delta_xy / norm_xy

    t_z = ctx.ik_gate.table_z if ctx.table_z_estimate is None else float(ctx.table_z_estimate)
    min_contact_z = t_z + ctx.ik_gate.table_z_clearance_m + 0.015
    contact_z = min(ctx.ik_gate.z_max - 0.08, max(min_contact_z, float(src[2])))
    quat = ctx.topdown_quat(arm)

    # 通用几何自适应备选序列：当严格默认偏置在工作区边缘不可达时，仅在合法物理边界内做小步退避与推进预检
    # 严禁绕过 IKSafetyGate 碰撞、关节限位与桌面净空红线
    base_clear = float(clearance_z)
    candidates = (
        {"backoff": 0.04, "frac": 1.00, "clear": base_clear},
        {"backoff": 0.025, "frac": 1.00, "clear": min(base_clear, 0.05)},
        {"backoff": 0.025, "frac": 0.65, "clear": min(base_clear, 0.045)},
        {"backoff": 0.02, "frac": 0.45, "clear": min(base_clear, 0.04)},
    )

    chosen_segments: list[np.ndarray] | None = None
    for cand in candidates:
        backoff_m = float(cand["backoff"])
        push_frac = float(cand["frac"])
        eff_clear = float(cand["clear"])
        high_z = min(ctx.ik_gate.z_max - 0.03, contact_z + eff_clear)
        start_xy = src[:2] - backoff_m * dir_xy
        end_xy = src[:2] + push_frac * delta_xy

        wp_pre = np.concatenate([start_xy, [high_z], quat])
        wp_down = np.concatenate([start_xy, [contact_z], quat])
        wp_push = np.concatenate([end_xy, [contact_z], quat])
        wp_lift = np.concatenate([end_xy, [high_z], quat])

        gate = ctx.ik_gate.verify_waypoint_chain(
            ctx.kinematics,
            arm,
            [wp_pre, wp_down, wp_push, wp_lift],
            other_arm_ee_xyz=ctx.other_ee_xyz(arm),
            table_z_override=t_z,
            allow_close_arms=False,
        )
        if gate.feasible and len(gate.planned_arm_segments) == 4:
            chosen_segments = gate.planned_arm_segments
            break

    if chosen_segments is None:
        return _empty_traj(), False

    parts: list[np.ndarray] = []
    # 先闭合夹爪再执行推回动作
    parts.append(_pack_gripper_hold_14d(q_cur, arm, ctx.close_cmd, max(3, ctx.gripper_actuate_steps // 2)))
    q_cur = parts[-1][-1].copy()
    for seg in chosen_segments:
        packed = _pack_arm_segment_14d(q_cur, arm, seg, ctx.close_cmd)
        parts.append(packed)
        q_cur = packed[-1].copy()
    return np.concatenate(parts, axis=0), True


def grasp_target(
    qpos_curr: np.ndarray,
    arm: ArmSide,
    target_xyz: np.ndarray,
    grasp_yaw: float = 0.0,
    lift_z: float = 0.08,
    *,
    ctx: PrimitiveContext,
) -> tuple[np.ndarray, bool]:
    """原语 5：张爪移至 target_xyz 正上方 -> 垂直下降至抓取点 -> 闭合夹爪 -> 垂直抬升 lift_z。"""
    q_cur = np.asarray(qpos_curr, dtype=np.float64).reshape(14).copy()
    tgt = np.asarray(target_xyz, dtype=np.float64).reshape(3)
    if not np.all(np.isfinite(tgt)):
        return _empty_traj(), False

    t_z = ctx.ik_gate.table_z if ctx.table_z_estimate is None else float(ctx.table_z_estimate)
    grasp_h = max(t_z + ctx.ik_gate.table_z_clearance_m + 0.010, float(tgt[2]))
    pre_h = min(ctx.ik_gate.z_max - 0.03, grasp_h + max(0.08, float(lift_z)))
    lift_h = min(ctx.ik_gate.z_max - 0.03, grasp_h + float(lift_z))
    quat = _yaw_adjusted_topdown_quat(ctx.topdown_quat(arm), float(grasp_yaw))

    wp_pre = np.concatenate([tgt[:2], [pre_h], quat])
    wp_grasp = np.concatenate([tgt[:2], [grasp_h], quat])
    wp_lift = np.concatenate([tgt[:2], [lift_h], quat])

    gate = ctx.ik_gate.verify_waypoint_chain(
        ctx.kinematics,
        arm,
        [wp_pre, wp_grasp, wp_lift],
        other_arm_ee_xyz=ctx.other_ee_xyz(arm),
        table_z_override=t_z,
        allow_close_arms=False,
    )
    if not gate.feasible or len(gate.planned_arm_segments) != 3:
        return _empty_traj(), False

    parts: list[np.ndarray] = []
    # 1. 张开夹爪
    parts.append(_pack_gripper_hold_14d(q_cur, arm, ctx.open_cmd, max(3, ctx.gripper_actuate_steps // 2)))
    q_cur = parts[-1][-1].copy()
    # 2. 移至预抓取位
    seg_pre = _pack_arm_segment_14d(q_cur, arm, gate.planned_arm_segments[0], ctx.open_cmd)
    parts.append(seg_pre)
    q_cur = seg_pre[-1].copy()
    # 3. 垂直下降
    seg_down = _pack_arm_segment_14d(q_cur, arm, gate.planned_arm_segments[1], ctx.open_cmd)
    parts.append(seg_down)
    q_cur = seg_down[-1].copy()
    # 4. 闭合夹爪
    parts.append(_pack_gripper_hold_14d(q_cur, arm, ctx.close_cmd, ctx.gripper_actuate_steps))
    q_cur = parts[-1][-1].copy()
    # 5. 垂直抬升
    seg_lift = _pack_arm_segment_14d(q_cur, arm, gate.planned_arm_segments[2], ctx.close_cmd)
    parts.append(seg_lift)
    return np.concatenate(parts, axis=0), True


class UniversalPrimitivePlanner:
    """统一调度 5 个任务无关通用原语并返回整段拼接轨迹或 SAFE_ABORT。"""

    def plan_single(
        self,
        primitive_name: str,
        args: dict[str, Any],
        *,
        qpos_curr: np.ndarray,
        ctx: PrimitiveContext,
    ) -> PrimitivePlanResult:
        if primitive_name == "SAFE_ABORT":
            reason = str(args.get("reason", "playbook_safe_abort"))
            return PrimitivePlanResult("SAFE_ABORT", _empty_traj(), False, True, "SAFE_ABORT", reason)

        if primitive_name not in ALLOWED_UNIVERSAL_PRIMITIVES:
            raise ValueError(f"非法原语名 '{primitive_name}'，仅允许: {sorted(ALLOWED_UNIVERSAL_PRIMITIVES)}")

        if primitive_name == "release_and_retreat":
            traj, ok = release_and_retreat(
                qpos_curr,
                arm=args["arm"],
                retreat_dist_m=float(args.get("retreat_dist_m", 0.06)),
                open_gripper=bool(args.get("open_gripper", True)),
                ctx=ctx,
            )
        elif primitive_name == "yield_to_safe":
            traj, ok = yield_to_safe(qpos_curr, arm=args["arm"], ctx=ctx)
        elif primitive_name == "align_to_pose":
            raw_qpos = args.get("target_qpos")
            if raw_qpos is None:
                raw_qpos = args.get("target_qpos_14d")
            raw_xyz = args.get("target_xyz")
            traj, ok = align_to_pose(
                qpos_curr,
                arm=args["arm"],
                target_xyz=None if raw_xyz is None else np.asarray(raw_xyz, dtype=np.float64),
                pre_offset_z=float(args.get("pre_offset_z", 0.08)),
                approach_rpy=None if args.get("approach_rpy") is None else np.asarray(args["approach_rpy"], dtype=np.float64),
                target_qpos_14d=None if raw_qpos is None else np.asarray(raw_qpos, dtype=np.float64),
                ctx=ctx,
                allow_close_arms=bool(args.get("allow_close_arms", False)),
            )
        elif primitive_name == "push_to_region":
            traj, ok = push_to_region(
                qpos_curr,
                arm=args["arm"],
                src_xyz=np.asarray(args["src_xyz"], dtype=np.float64),
                dst_xyz=np.asarray(args["dst_xyz"], dtype=np.float64),
                clearance_z=float(args.get("clearance_z", 0.05)),
                ctx=ctx,
            )
        elif primitive_name == "grasp_target":
            traj, ok = grasp_target(
                qpos_curr,
                arm=args["arm"],
                target_xyz=np.asarray(args["target_xyz"], dtype=np.float64),
                grasp_yaw=float(args.get("grasp_yaw", 0.0)),
                lift_z=float(args.get("lift_z", 0.08)),
                ctx=ctx,
            )
        else:
            raise AssertionError("unreachable")

        if not ok or traj.shape[0] == 0:
            return PrimitivePlanResult(
                primitive=primitive_name,
                traj=_empty_traj(),
                feasible=False,
                safe_abort=True,
                reason_code="IK_UNREACHABLE_SAFE_ABORT",
                detail=f"原语 {primitive_name} 未通过 IK/碰撞门控，触发安全中止",
            )
        return PrimitivePlanResult(
            primitive=primitive_name,
            traj=traj,
            feasible=True,
            safe_abort=False,
            reason_code="OK",
            detail=f"planned {traj.shape[0]} steps",
        )
