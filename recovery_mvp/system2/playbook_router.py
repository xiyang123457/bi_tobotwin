"""System 2 Playbook 解析、逻辑流 × 3D 参数绑定与重试计数路由器（playbook_router.py）。

职责与硬约束：
1. 启动时通过 patch_validator 强校验 Playbook JSON（测试期强制 frozen=true）；
2. 异常触发时：
   - 若 use_vlm=True：调用 Qwen3BClient（默认仅看 head_camera，仅在谓词显式声明 wrist 时附带单张腕部图）
     评估当前阶段 visual_predicates；
   - 若规则几何条件或动作槽位需要 $obj_3d_xyz：调用 2D 定位 + grounding_3d（5x5 中位数深度反投影）获取真实 3D 坐标；
   - 若 use_vlm=False（G4_no_vlm_ablation）：跳过 3B 语义谓词，仅按本体异常类型 + 规则阈值路由；
3. 将符号占位符（$obj_3d_xyz / $stage_basin_center / $other_arm_xyz）绑定为真实 3D 向量；
4. 解析失败（PARSE_FAIL）或深度无效（DEPTH_INVALID）或超重试上限时，明确返回 SAFE_ABORT，严禁静默兜底！
"""
from __future__ import annotations

import copy
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..env_wrapper.grounding_3d import Grounding3DResult, unproject_2d_to_3d, unproject_bbox_to_3d
from ..system3.patch_validator import assert_valid_playbook, compute_playbook_sha256

_GEOM_COND_RE = re.compile(r"^\s*dist_to_basin_center\s*(>|>=|<|<=)\s*([0-9]+(?:\.[0-9]+)?)\s*$")


@dataclass
class BoundActionStep:
    primitive: str
    args: dict[str, Any]


@dataclass
class RouteOutcome:
    stage_id: str
    rule_id: str | None
    safe_abort: bool
    abort_reason: str | None
    bound_actions: list[BoundActionStep] = field(default_factory=list)
    handoff_mode: str = "inpainting"
    latency_ms: float = 0.0
    predicate_results: dict[str, bool] = field(default_factory=dict)
    grounded_obj_xyz: np.ndarray | None = None
    error_code: str | None = None


def _eval_geometry_cond(cond_str: str | None, dist_to_basin: float | None) -> bool:
    if not cond_str:
        return True
    if dist_to_basin is None:
        return False
    m = _GEOM_COND_RE.match(cond_str.strip())
    if not m:
        raise ValueError(f"不支持的 geometry_cond 表达式: '{cond_str}'")
    op, num_s = m.group(1), m.group(2)
    thr = float(num_s)
    if op == ">":
        return dist_to_basin > thr
    if op == ">=":
        return dist_to_basin >= thr
    if op == "<":
        return dist_to_basin < thr
    if op == "<=":
        return dist_to_basin <= thr
    return False


class PlaybookRouter:
    """参数化 Playbook 运行期路由器（逻辑流 × 连续 3D 空间参数解耦）。"""

    def __init__(
        self,
        playbook: dict[str, Any],
        *,
        require_frozen: bool = True,
        use_vlm: bool = True,
        default_basin_center_xyz: np.ndarray | None = None,
        table_z: float = 0.74,
    ) -> None:
        assert_valid_playbook(playbook, require_frozen=require_frozen)
        self.playbook = copy.deepcopy(playbook)
        self.playbook_sha256 = compute_playbook_sha256(self.playbook)
        self.use_vlm = bool(use_vlm)
        self.table_z = float(table_z)
        self.default_basin_center_xyz = (
            np.asarray([0.0, 0.05, self.table_z + 0.05], dtype=np.float64)
            if default_basin_center_xyz is None
            else np.asarray(default_basin_center_xyz, dtype=np.float64).reshape(3)
        )

        self.stages: list[dict[str, Any]] = list(self.playbook["stages"])
        self.stages_by_id: dict[str, dict[str, Any]] = {s["stage_id"]: s for s in self.stages}
        self.reset()

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        *,
        require_frozen: bool = True,
        use_vlm: bool = True,
        default_basin_center_xyz: np.ndarray | None = None,
        table_z: float = 0.74,
    ) -> "PlaybookRouter":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            data,
            require_frozen=require_frozen,
            use_vlm=use_vlm,
            default_basin_center_xyz=default_basin_center_xyz,
            table_z=table_z,
        )

    def reset(self) -> None:
        self.current_stage_idx: int = 0
        self.retry_counts_by_stage: dict[str, int] = {s["stage_id"]: 0 for s in self.stages}

    @property
    def current_stage(self) -> dict[str, Any]:
        return self.stages[self.current_stage_idx]

    def set_stage(self, stage_id: str) -> None:
        for idx, st in enumerate(self.stages):
            if st["stage_id"] == stage_id:
                self.current_stage_idx = idx
                return
        raise ValueError(f"未知 stage_id: {stage_id}")

    def _stage_basin_center(self, stage: dict[str, Any], clean_obs: dict[str, Any]) -> np.ndarray:
        anchor = stage.get("dp_basin_anchor") or {}
        # 允许合法训练集统计提供的 basin_center_xyz（由训练演示 FK/RGB-D 统计得出，非硬编码规则）
        if "basin_center_xyz" in anchor and anchor["basin_center_xyz"] is not None:
            return np.asarray(anchor["basin_center_xyz"], dtype=np.float64).reshape(3)
        # 保底用当前默认桌面工作中心（位于双臂舒适吸引域中央）
        return self.default_basin_center_xyz.copy()

    def _needs_obj_3d_grounding(self, stage: dict[str, Any], rules: list[dict[str, Any]]) -> bool:
        for r in rules:
            when = r.get("when", {})
            if when.get("geometry_cond"):
                return True
            for st in r.get("action_sequence", []):
                for v in (st.get("args") or {}).values():
                    if v == "$obj_3d_xyz":
                        return True
        return False

    def _ground_target_object_3d(
        self,
        clean_obs: dict[str, Any],
        vlm_client: Any,
        target_desc: str,
    ) -> tuple[Grounding3DResult, str | None]:
        g2d = vlm_client.locate_target_2d(clean_obs["rgb_head"], target_description=target_desc)
        if not g2d.ok or (g2d.point_uv is None and g2d.bbox_xyxy is None):
            return (
                Grounding3DResult(ok=False, xyz=None, error_code=g2d.error_code or "PARSE_FAIL", detail=g2d.raw_text),
                g2d.error_code or "PARSE_FAIL",
            )
        if g2d.bbox_xyxy is not None:
            g3d = unproject_bbox_to_3d(
                g2d.bbox_xyxy,
                clean_obs["depth_head"],
                clean_obs["cam_intrinsics_head"],
                clean_obs["cam_extrinsics_head"],
                coord_mode=g2d.coord_mode,
                table_z_hint=self.table_z,
            )
        else:
            assert g2d.point_uv is not None
            g3d = unproject_2d_to_3d(
                g2d.point_uv,
                clean_obs["depth_head"],
                clean_obs["cam_intrinsics_head"],
                clean_obs["cam_extrinsics_head"],
                coord_mode=g2d.coord_mode,
                table_z_hint=self.table_z,
            )
        return g3d, g3d.error_code

    def route(
        self,
        *,
        anomaly_type: str,
        clean_obs: dict[str, Any],
        vlm_client: Any | None = None,
        override_handoff_mode: str | None = None,
    ) -> RouteOutcome:
        """在异常触发后路由并绑定 3D 参数槽位，记录端到端本地路由耗时（ms）。"""
        t0 = time.perf_counter()
        stage = self.current_stage
        sid = str(stage["stage_id"])
        retry_cnt = int(self.retry_counts_by_stage.get(sid, 0))
        rules = sorted(stage.get("recovery_rules", []), key=lambda r: int(r.get("priority", 50)))

        # 1. 先检查纯重试超限安全中止规则（无需耗 VLM 延迟）
        for rule in rules:
            when = rule.get("when", {})
            if "retry_count_gte" in when and retry_cnt >= int(when["retry_count_gte"]):
                seq = rule.get("action_sequence", [])
                if seq and seq[0].get("primitive") == "SAFE_ABORT":
                    dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    return RouteOutcome(
                        stage_id=sid,
                        rule_id=str(rule.get("rule_id")),
                        safe_abort=True,
                        abort_reason=str(seq[0].get("args", {}).get("reason", "max_retry_exceeded")),
                        latency_ms=dt_ms,
                    )

        # 2. 按需调用本地 3B 评估当前阶段语义谓词
        pred_results: dict[str, bool] = {}
        if self.use_vlm and vlm_client is not None:
            if hasattr(vlm_client, "prepare_frame_cache"):
                vlm_client.prepare_frame_cache(clean_obs["rgb_head"], frame_id=int(clean_obs["step_idx"]))
            for pred in stage.get("visual_predicates", []):
                pid = str(pred["pred_id"])
                cam = str(pred.get("camera", "head_camera"))
                wrist_img = None
                if cam == "left_wrist":
                    wrist_img = clean_obs["rgb_left_wrist"]
                elif cam == "right_wrist":
                    wrist_img = clean_obs["rgb_right_wrist"]
                res = vlm_client.eval_yn_predicate(
                    clean_obs["rgb_head"],
                    str(pred["question_yn"]),
                    yes_threshold=float(pred.get("yes_threshold", 0.60)),
                    wrist_image=wrist_img,
                )
                if not res.ok or res.answer is None:
                    dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    return RouteOutcome(
                        stage_id=sid,
                        rule_id=None,
                        safe_abort=True,
                        abort_reason=res.error_code or "PARSE_FAIL",
                        latency_ms=dt_ms,
                        error_code=res.error_code or "PARSE_FAIL",
                    )
                pred_results[pid] = bool(res.answer)

        # 3. 按需执行 2D 定位 + 5x5 深度中位数 3D 反投影（严格禁止静态兜底）
        basin_center = self._stage_basin_center(stage, clean_obs)
        obj_xyz: np.ndarray | None = None
        dist_to_basin: float | None = None
        grounding_err: str | None = None

        if self._needs_obj_3d_grounding(stage, rules):
            if self.use_vlm and vlm_client is not None:
                target_desc = str(stage.get("target_object_description") or stage.get("description") or "target object")
                g3d, g_err = self._ground_target_object_3d(clean_obs, vlm_client, target_desc)
                if g3d.ok and g3d.xyz is not None:
                    obj_xyz = g3d.xyz
                    dist_to_basin = float(np.linalg.norm(obj_xyz[:2] - basin_center[:2]))
                else:
                    grounding_err = g_err or "DEPTH_INVALID"
            else:
                # G4_no_vlm_ablation：关闭 3B 定位时仅用吸引域中心，不偷看真值
                obj_xyz = basin_center.copy()
                dist_to_basin = 0.0

        # 4. 按优先级匹配第一条满足条件的恢复规则
        matched_rule: dict[str, Any] | None = None
        for rule in rules:
            when = rule.get("when", {})
            allowed_anoms = when.get("anomaly_types")
            if allowed_anoms and anomaly_type not in allowed_anoms:
                continue
            if "retry_count_lt" in when and not (retry_cnt < int(when["retry_count_lt"])):
                continue
            if "retry_count_gte" in when and not (retry_cnt >= int(when["retry_count_gte"])):
                continue

            if self.use_vlm and isinstance(when.get("predicates"), dict):
                pred_ok = True
                for wpid, expected_bool in when["predicates"].items():
                    if pred_results.get(wpid) != bool(expected_bool):
                        pred_ok = False
                        break
                if not pred_ok:
                    continue

            if when.get("geometry_cond"):
                if not _eval_geometry_cond(str(when["geometry_cond"]), dist_to_basin):
                    continue

            matched_rule = rule
            break

        if matched_rule is None:
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return RouteOutcome(
                stage_id=sid,
                rule_id=None,
                safe_abort=True,
                abort_reason=grounding_err or "NO_MATCHING_RULE",
                latency_ms=dt_ms,
                predicate_results=pred_results,
                grounded_obj_xyz=obj_xyz,
                error_code=grounding_err,
            )

        # 5. 将符号占位符绑定为真实 3D 坐标
        bound_actions: list[BoundActionStep] = []
        for step_spec in matched_rule["action_sequence"]:
            pname = str(step_spec["primitive"])
            raw_args = copy.deepcopy(step_spec.get("args") or {})
            if pname == "SAFE_ABORT":
                dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                return RouteOutcome(
                    stage_id=sid,
                    rule_id=str(matched_rule.get("rule_id")),
                    safe_abort=True,
                    abort_reason=str(raw_args.get("reason", "rule_safe_abort")),
                    latency_ms=dt_ms,
                    predicate_results=pred_results,
                    grounded_obj_xyz=obj_xyz,
                )

            arm = str(raw_args.get("arm", "left"))
            other_ee_xyz = (
                np.asarray(clean_obs["ee_pose_right"][:3], dtype=np.float64)
                if arm == "left"
                else np.asarray(clean_obs["ee_pose_left"][:3], dtype=np.float64)
            )
            slot_table: dict[str, np.ndarray | None] = {
                "$obj_3d_xyz": obj_xyz,
                "$stage_basin_center": basin_center,
                "$other_arm_xyz": other_ee_xyz,
                "$secondary_obj_3d_xyz": obj_xyz,
                "$goal_3d_xyz": basin_center,
            }
            for k, v in list(raw_args.items()):
                if isinstance(v, str) and v.startswith("$"):
                    resolved = slot_table.get(v)
                    if resolved is None:
                        dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                        err_c = grounding_err or "DEPTH_INVALID"
                        return RouteOutcome(
                            stage_id=sid,
                            rule_id=str(matched_rule.get("rule_id")),
                            safe_abort=True,
                            abort_reason=f"slot_{v}_unresolved:{err_c}",
                            latency_ms=dt_ms,
                            predicate_results=pred_results,
                            grounded_obj_xyz=None,
                            error_code=err_c,
                        )
                    raw_args[k] = resolved.copy()
            bound_actions.append(BoundActionStep(primitive=pname, args=raw_args))

        self.retry_counts_by_stage[sid] = retry_cnt + 1
        hmode = str(override_handoff_mode or matched_rule.get("handoff_mode", "inpainting"))
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return RouteOutcome(
            stage_id=sid,
            rule_id=str(matched_rule.get("rule_id")),
            safe_abort=False,
            abort_reason=None,
            bound_actions=bound_actions,
            handoff_mode=hmode,
            latency_ms=dt_ms,
            predicate_results=pred_results,
            grounded_obj_xyz=obj_xyz,
        )
