"""事件门控（EventGate）与确定性 Playbook LUT 路由器（PlaybookRouter）。

严格遵循 configs/ours_frozen_v2.yaml：
1. EventGate 纯 CPU 运算（< 0.2 ms/step）：
   - 冷却期 cooldown_remaining > 0 或 recovery_calls >= 3 直接跳过；
   - 三类触发：stall / gripper_slip_or_empty / workspace_bound。
2. PlaybookRouter 零任务硬编码：
   - 严格通过 schemas/stage_predicate_playbook.schema.json + 语义一致性校验；
   - 按 (current_stage_id, vlm_pred, proprio_state) 确定性查表返回路由决策与 recovery_seq。
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..audit import validate_against_schema
from ..config_loader import PROJECT_ROOT, HaltConditionError, load_json, resolve_project_path
from ..primitives.recovery_primitives import ALLOWED_PRIMITIVES


def validate_playbook_semantics(playbook: dict[str, Any]) -> None:
    """校验 Schema 之外的 Playbook 语义硬约束（引用完整性、强制 OOD 拒答、强制 resume_dp 结尾）。"""
    stages = playbook.get("stages", [])
    stage_ids = [s["stage_id"] for s in stages]
    if len(stage_ids) != len(set(stage_ids)):
        raise HaltConditionError("PLAYBOOK_SEMANTIC_INVALID", f"存在重复 stage_id: {stage_ids}")

    stage_id_set = set(stage_ids)
    init_id = playbook.get("initial_stage_id")
    if init_id not in stage_id_set:
        raise HaltConditionError(
            "PLAYBOOK_SEMANTIC_INVALID",
            f"initial_stage_id '{init_id}' 不在 stages 中: {stage_ids}",
        )

    for stage in stages:
        sid = stage["stage_id"]
        choices = set(stage["s2_probe"]["choices"])
        overlay = stage["visual_overlay"]
        seen_keys: set[tuple[str, str]] = set()
        has_zone_c_refusal = False

        for tr in stage["transitions"]:
            vlm_k = tr["when"]["vlm"]
            prop_k = tr["when"]["proprio"]
            if vlm_k not in choices:
                raise HaltConditionError(
                    "PLAYBOOK_SEMANTIC_INVALID",
                    f"Stage '{sid}' 转移条件 vlm='{vlm_k}' 不在 s2_probe.choices {sorted(choices)} 中",
                )
            if (vlm_k, prop_k) in seen_keys:
                raise HaltConditionError(
                    "PLAYBOOK_SEMANTIC_INVALID",
                    f"Stage '{sid}' 存在重复路由键 (vlm={vlm_k}, proprio={prop_k})",
                )
            seen_keys.add((vlm_k, prop_k))

            seq = tr["recovery_seq"]
            for step in seq:
                if step["primitive"] not in ALLOWED_PRIMITIVES:
                    raise HaltConditionError(
                        "PLAYBOOK_SEMANTIC_INVALID",
                        f"Stage '{sid}' 包含非法原语 '{step['primitive']}'",
                    )

            tmode = tr["terminal_mode"]
            if tmode == "handoff_dp":
                if not seq or seq[-1]["primitive"] != "resume_dp":
                    raise HaltConditionError(
                        "PLAYBOOK_SEMANTIC_INVALID",
                        f"Stage '{sid}' (vlm={vlm_k}, proprio={prop_k}) terminal_mode=handoff_dp 必须以 resume_dp 结尾",
                    )
                if tr.get("resume_stage") not in stage_id_set:
                    raise HaltConditionError(
                        "PLAYBOOK_SEMANTIC_INVALID",
                        f"Stage '{sid}' 的 resume_stage '{tr.get('resume_stage')}' 不在 stages 中",
                    )
            elif tmode == "abort_ood_unreachable":
                if len(seq) != 0:
                    raise HaltConditionError(
                        "PLAYBOOK_SEMANTIC_INVALID",
                        f"Stage '{sid}' abort_ood_unreachable 的 recovery_seq 必须为空",
                    )
                if vlm_k == "C" and prop_k == "both_empty":
                    has_zone_c_refusal = True

        if overlay == "som_3zone_reachability" and not has_zone_c_refusal:
            raise HaltConditionError(
                "PLAYBOOK_SEMANTIC_INVALID",
                f"Stage '{sid}' 使用 som_3zone_reachability，但缺少强制的 (vlm='C', proprio='both_empty') -> abort_ood_unreachable 规则",
            )

    fb_seq = playbook["fallback_on_unmatched_state"]["recovery_seq"]
    if not fb_seq or fb_seq[-1]["primitive"] != "resume_dp":
        raise HaltConditionError(
            "PLAYBOOK_SEMANTIC_INVALID",
            "fallback_on_unmatched_state.recovery_seq 必须以 resume_dp 结尾",
        )


@dataclass
class RouteDecision:
    stage_id: str
    fault_type: str
    terminal_mode: str  # "handoff_dp" | "abort_ood_unreachable"
    recovery_seq: list[dict[str, Any]]
    resume_stage: str | None
    matched_rule: bool


class EventGate:
    """System 2 纯 CPU 事件门控（每步 < 0.2 ms；正常 ID 执行零唤醒 3B）。"""

    def __init__(self, frozen_cfg: dict[str, Any], calibration: dict[str, Any]) -> None:
        eg = frozen_cfg["system2_local_supervisor"]["event_gate"]
        self.stall_steps = int(eg["stall_steps_threshold"])
        self.stall_disp_m = float(eg["stall_ee_disp_m"])
        self.gripper_slip_check = bool(eg["gripper_slip_check"])
        self.workspace_bound_check = bool(eg["workspace_bound_check"])
        self.cooldown_steps = int(eg["cooldown_steps"])
        self.max_recovery_calls = int(eg["max_recovery_calls_per_episode"])

        tb = calibration["table_and_bounds"]
        self.table_z = float(tb["table_z"])
        self.z_min = self.table_z + float(tb["z_min_clearance"])
        self.z_max = float(tb["z_max"])
        self.x_bounds = (float(tb["x_bounds"][0]), float(tb["x_bounds"][1]))
        self.y_bounds = (float(tb["y_bounds"][0]), float(tb["y_bounds"][1]))

        ak = calibration["arm_kinematics"]
        self.left_base = np.asarray(ak["left_base_xyz"], dtype=np.float64).reshape(3)
        self.right_base = np.asarray(ak["right_base_xyz"], dtype=np.float64).reshape(3)
        self.min_reach = float(ak["min_arm_reach"])
        self.max_reach = float(ak["max_arm_reach"])

        gcal = calibration["gripper_calibration"]
        self.grip_open = float(gcal["gripper_open_val"])
        self.grip_close = float(gcal["gripper_close_val"])
        self.hold_min = float(gcal["grasp_hold_min_opening"])
        self.grip_mid = 0.5 * (self.grip_open + self.grip_close)

        self.reset()

    def reset(self) -> None:
        self.cooldown_remaining: int = 0
        self.recovery_calls: int = 0
        self._left_ee_hist: deque[np.ndarray] = deque(maxlen=self.stall_steps)
        self._right_ee_hist: deque[np.ndarray] = deque(maxlen=self.stall_steps)
        self._grip_hist: deque[tuple[float, float]] = deque(maxlen=self.stall_steps)
        self._prev_proprio: str = "both_empty"
        self._left_close_cmd_streak: int = 0
        self._right_close_cmd_streak: int = 0

    def on_recovery_handoff(self) -> None:
        """恢复交还 DP 后置冷却期并清空旧滑动窗口。"""
        self.recovery_calls += 1
        self.cooldown_remaining = self.cooldown_steps
        self._left_ee_hist.clear()
        self._right_ee_hist.clear()
        self._grip_hist.clear()
        self._left_close_cmd_streak = 0
        self._right_close_cmd_streak = 0

    def _is_close_cmd(self, cmd_val: float) -> bool:
        if self.grip_close < self.grip_open:
            return cmd_val < self.grip_mid
        return cmd_val > self.grip_mid

    def _is_open_cmd(self, cmd_val: float) -> bool:
        return not self._is_close_cmd(cmd_val)

    def _check_workspace_bound(self, left_xyz: np.ndarray, right_xyz: np.ndarray) -> bool:
        margin_xy = 0.015
        for xyz, base in ((left_xyz, self.left_base), (right_xyz, self.right_base)):
            if (
                xyz[0] <= self.x_bounds[0] + margin_xy
                or xyz[0] >= self.x_bounds[1] - margin_xy
                or xyz[1] <= self.y_bounds[0] + margin_xy
                or xyz[1] >= self.y_bounds[1] - margin_xy
                or xyz[2] < self.z_min
                or xyz[2] > self.z_max
            ):
                return True
            d = float(np.linalg.norm(xyz - base))
            if d >= self.max_reach - 0.015 or d <= self.min_reach + 0.01:
                return True
        return False

    def check(
        self,
        obs: dict[str, Any],
        *,
        proprio_state: str,
        last_action_14: np.ndarray | None = None,
    ) -> str | None:
        """评估当前步是否触发异常；返回 None 或触发类型字符串。"""
        left_xyz = np.asarray(obs["left_ee_pose"][:3], dtype=np.float64)
        right_xyz = np.asarray(obs["right_ee_pose"][:3], dtype=np.float64)
        lg = float(obs["left_gripper"])
        rg = float(obs["right_gripper"])

        self._left_ee_hist.append(left_xyz)
        self._right_ee_hist.append(right_xyz)
        self._grip_hist.append((lg, rg))

        prev_proprio = self._prev_proprio
        self._prev_proprio = proprio_state

        # 冷却期与调用上限拦截
        if self.recovery_calls >= self.max_recovery_calls:
            return None
        if self.cooldown_remaining > 0:
            self.cooldown_remaining -= 1
            return None

        # 1. workspace_bound 检查
        if self.workspace_bound_check and self._check_workspace_bound(left_xyz, right_xyz):
            return "workspace_bound"

        # 2. gripper_slip_or_empty 检查
        if self.gripper_slip_check and last_action_14 is not None:
            l_cmd = float(last_action_14[6])
            r_cmd = float(last_action_14[13])

            # 2a) 持物态未发张爪指令却掉回 both_empty
            if prev_proprio == "left_holding" and proprio_state == "both_empty" and not self._is_open_cmd(l_cmd):
                return "gripper_slip_or_empty"
            if prev_proprio == "right_holding" and proprio_state == "both_empty" and not self._is_open_cmd(r_cmd):
                return "gripper_slip_or_empty"

            # 2b) 持续发闭合指令但夹爪完全合死（抓空：< grasp_hold_min）
            if self._is_close_cmd(l_cmd):
                self._left_close_cmd_streak += 1
            else:
                self._left_close_cmd_streak = 0
            if self._is_close_cmd(r_cmd):
                self._right_close_cmd_streak += 1
            else:
                self._right_close_cmd_streak = 0

            if self._left_close_cmd_streak >= 8 and lg < self.hold_min:
                self._left_close_cmd_streak = 0
                return "gripper_slip_or_empty"
            if self._right_close_cmd_streak >= 8 and rg < self.hold_min:
                self._right_close_cmd_streak = 0
                return "gripper_slip_or_empty"

        # 3. stall 检查：连续 stall_steps 步双臂末端最大位移均 < stall_disp_m 且夹爪无有效变化
        if len(self._left_ee_hist) >= self.stall_steps:
            l_arr = np.stack(list(self._left_ee_hist), axis=0)
            r_arr = np.stack(list(self._right_ee_hist), axis=0)
            l_disp = float(np.max(np.linalg.norm(l_arr - l_arr[0], axis=1)))
            r_disp = float(np.max(np.linalg.norm(r_arr - r_arr[0], axis=1)))

            g_arr = np.asarray(list(self._grip_hist), dtype=np.float64)
            g_delta = float(np.max(np.abs(g_arr - g_arr[0])))
            if l_disp < self.stall_disp_m and r_disp < self.stall_disp_m and g_delta < 0.05:
                return "stall"

        return None


class PlaybookRouter:
    """确定性 Stage-Predicate Playbook LUT 路由器。"""

    def __init__(
        self,
        playbook: dict[str, Any],
        *,
        schema_path: str | Path = "schemas/stage_predicate_playbook.schema.json",
        project_root: Path = PROJECT_ROOT,
        validate: bool = True,
    ) -> None:
        if validate:
            validate_against_schema(
                playbook,
                schema_path,
                halt_code="PLAYBOOK_SCHEMA_INVALID",
                project_root=project_root,
            )
            validate_playbook_semantics(playbook)

        self.playbook = playbook
        self.stages_by_id: dict[str, dict[str, Any]] = {s["stage_id"]: s for s in playbook["stages"]}
        self.lut: dict[tuple[str, str, str], dict[str, Any]] = {}
        for stage in playbook["stages"]:
            sid = stage["stage_id"]
            for tr in stage["transitions"]:
                key = (sid, tr["when"]["vlm"], tr["when"]["proprio"])
                self.lut[key] = tr
        self.fallback = playbook["fallback_on_unmatched_state"]
        self.current_stage_id: str = str(playbook["initial_stage_id"])

    @classmethod
    def from_file(
        cls,
        playbook_path: str | Path,
        *,
        schema_path: str | Path = "schemas/stage_predicate_playbook.schema.json",
        project_root: Path = PROJECT_ROOT,
    ) -> "PlaybookRouter":
        p = resolve_project_path(playbook_path, project_root)
        return cls(load_json(p), schema_path=schema_path, project_root=project_root, validate=True)

    def reset(self) -> None:
        self.current_stage_id = str(self.playbook["initial_stage_id"])

    def get_current_stage(self) -> dict[str, Any]:
        return self.stages_by_id[self.current_stage_id]

    def set_stage(self, stage_id: str) -> None:
        if stage_id not in self.stages_by_id:
            raise ValueError(f"非法 stage_id: {stage_id}")
        self.current_stage_id = stage_id

    def route(self, vlm_pred: str, proprio_state: str, *, stage_id: str | None = None) -> RouteDecision:
        """按 (stage, vlm_pred, proprio_state) 确定性查表。"""
        sid = stage_id or self.current_stage_id
        tr = self.lut.get((sid, vlm_pred, proprio_state))
        if tr is not None:
            return RouteDecision(
                stage_id=sid,
                fault_type=str(tr["fault_type"]),
                terminal_mode=str(tr["terminal_mode"]),
                recovery_seq=list(tr["recovery_seq"]),
                resume_stage=tr.get("resume_stage"),
                matched_rule=True,
            )

        return RouteDecision(
            stage_id=sid,
            fault_type="unmatched_state_fallback",
            terminal_mode=str(self.fallback["terminal_mode"]),
            recovery_seq=list(self.fallback["recovery_seq"]),
            resume_stage=sid,
            matched_rule=False,
        )
