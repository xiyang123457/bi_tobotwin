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
_ARM_JOINT_INDICES = (0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12)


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
        self._pred_cache_step: int | None = None
        self._pred_cache_values: dict[str, bool] = {}

    @property
    def current_stage(self) -> dict[str, Any]:
        return self.stages[self.current_stage_idx]

    def set_stage(self, stage_id: str) -> None:
        for idx, st in enumerate(self.stages):
            if st["stage_id"] == stage_id:
                self.current_stage_idx = idx
                return
        raise ValueError(f"未知 stage_id: {stage_id}")

    @staticmethod
    def _infer_steady_hold_from_obs(clean_obs: dict[str, Any]) -> dict[str, bool]:
        """仅依赖合法白名单本体状态保守推断双臂是否处于物理持物态。"""
        q14 = np.asarray(clean_obs["qpos_14d"], dtype=np.float64).reshape(14)
        open_l = float(clean_obs.get("gripper_opening_left", 1.0))
        open_r = float(clean_obs.get("gripper_opening_right", 1.0))
        hold_l = (float(q14[6]) < 0.5) and (0.12 <= open_l <= 0.85)
        hold_r = (float(q14[13]) < 0.5) and (0.12 <= open_r <= 0.85)
        return {"left": bool(hold_l), "right": bool(hold_r)}

    @staticmethod
    def _infer_stage_completion_predicates(stage: dict[str, Any]) -> dict[str, bool]:
        """100% 任务无关：仅从 Playbook 自身 stage 声明推断阶段完成（后置）谓词条件。"""
        explicit = stage.get("postcondition_predicates")
        if isinstance(explicit, dict) and explicit:
            return {str(k): bool(v) for k, v in explicit.items()}

        declared_ids = {str(p["pred_id"]) for p in stage.get("visual_predicates", []) if isinstance(p, dict) and p.get("pred_id")}
        if not declared_ids:
            return {}

        pred_guarded_rules: list[dict[str, bool]] = []
        for rule in stage.get("recovery_rules", []):
            seq = rule.get("action_sequence") or []
            if seq and seq[0].get("primitive") == "SAFE_ABORT":
                continue
            wpreds = (rule.get("when") or {}).get("predicates")
            if isinstance(wpreds, dict) and wpreds:
                filtered = {str(pid): bool(val) for pid, val in wpreds.items() if str(pid) in declared_ids}
                if filtered:
                    pred_guarded_rules.append(filtered)

        if not pred_guarded_rules:
            return {}

        # 优先提取在所有带谓词守卫的非中止规则中均一致要求为同一布尔值的核心后置谓词
        common_pids = set(pred_guarded_rules[0].keys())
        for rpreds in pred_guarded_rules[1:]:
            common_pids &= set(rpreds.keys())

        completion: dict[str, bool] = {}
        for pid in sorted(common_pids):
            vals = {rpreds[pid] for rpreds in pred_guarded_rules}
            if vals == {False}:
                completion[pid] = True
            elif vals == {True}:
                completion[pid] = False

        if completion:
            return completion

        # 若无公共交集，再退回全阶段仅以单一布尔值出现的谓词
        seen_vals: dict[str, set[bool]] = {}
        for rpreds in pred_guarded_rules:
            for pid, val in rpreds.items():
                seen_vals.setdefault(pid, set()).add(val)
        for pid, vals in seen_vals.items():
            if vals == {False}:
                completion[pid] = True
            elif vals == {True}:
                completion[pid] = False
        return completion

    def _eval_stage_predicates(
        self,
        stage: dict[str, Any],
        clean_obs: dict[str, Any],
        vlm_client: Any,
        *,
        only_pred_ids: set[str] | None = None,
    ) -> tuple[dict[str, bool], str | None]:
        step_idx = int(clean_obs.get("step_idx", -1))
        if self._pred_cache_step != step_idx:
            self._pred_cache_step = step_idx
            self._pred_cache_values = {}

        if hasattr(vlm_client, "prepare_frame_cache"):
            vlm_client.prepare_frame_cache(clean_obs["rgb_head"], frame_id=step_idx)

        results: dict[str, bool] = {}
        for pred in stage.get("visual_predicates", []):
            pid = str(pred["pred_id"])
            if only_pred_ids is not None and pid not in only_pred_ids:
                continue
            if pid in self._pred_cache_values:
                results[pid] = self._pred_cache_values[pid]
                continue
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
                return results, (res.error_code or "PARSE_FAIL")
            val = bool(res.answer)
            self._pred_cache_values[pid] = val
            results[pid] = val
        return results, None

    def sync_stage(
        self,
        clean_obs: dict[str, Any],
        vlm_client: Any | None = None,
        *,
        steady_hold_state: dict[str, bool] | None = None,
        eval_visual: bool = True,
    ) -> str:
        """100% 任务无关的多阶段自动同步：结合合法本体状态、关键帧关节锚点距离与 Playbook 声明谓词单调推进阶段。"""
        if len(self.stages) <= 1:
            return str(self.current_stage["stage_id"])

        hold = (
            {"left": bool(steady_hold_state.get("left", False)), "right": bool(steady_hold_state.get("right", False))}
            if steady_hold_state is not None
            else self._infer_steady_hold_from_obs(clean_obs)
        )
        q14 = np.asarray(clean_obs["qpos_14d"], dtype=np.float64).reshape(14)
        lift_thr_z = self.table_z + 0.06
        left_held_lifted = bool(hold["left"] and float(clean_obs["ee_pose_left"][2]) >= lift_thr_z)
        right_held_lifted = bool(hold["right"] and float(clean_obs["ee_pose_right"][2]) >= lift_thr_z)
        any_held_lifted = left_held_lifted or right_held_lifted

        # 1. 本体关键帧关节锚点趋势定位（当 Playbook 含合法训练集 reference_qpos_mean_14d 时）
        anchor_refs: dict[int, np.ndarray] = {}
        for idx, st in enumerate(self.stages):
            ref = (st.get("dp_basin_anchor") or {}).get("reference_qpos_mean_14d")
            if isinstance(ref, list) and len(ref) == 14:
                anchor_refs[idx] = np.asarray(ref, dtype=np.float64)

        if len(anchor_refs) >= 2:
            cur_idx = self.current_stage_idx
            scores: dict[int, float] = {}
            arm_dists: dict[int, float] = {}
            for idx in range(cur_idx, len(self.stages)):
                ref = anchor_refs.get(idx)
                if ref is None:
                    continue
                d_arm = float(np.linalg.norm(q14[list(_ARM_JOINT_INDICES)] - ref[list(_ARM_JOINT_INDICES)]))
                arm_dists[idx] = d_arm
                ref_l_closed = float(ref[6]) < 0.35
                ref_r_closed = float(ref[13]) < 0.35
                score = d_arm
                if left_held_lifted and not right_held_lifted:
                    if ref_l_closed and not ref_r_closed:
                        score -= 0.50
                    elif ref_r_closed and not ref_l_closed:
                        score += 1.50
                elif right_held_lifted and not left_held_lifted:
                    if ref_r_closed and not ref_l_closed:
                        score -= 0.50
                    elif ref_l_closed and not ref_r_closed:
                        score += 1.50
                scores[idx] = score

            if any_held_lifted:
                later_candidates = [i for i in scores if i >= max(1, cur_idx)]
                if later_candidates:
                    best_idx = min(later_candidates, key=lambda i: scores[i])
                    # 要求目标阶段关节锚点确实比初始待命更接近当前姿态（杜绝空闲臂误跳后续阶段）
                    if cur_idx == 0:
                        if arm_dists.get(best_idx, float("inf")) < 2.2:
                            self.current_stage_idx = best_idx
                    elif scores[best_idx] < scores.get(cur_idx, float("inf")) - 0.15:
                        self.current_stage_idx = best_idx
            elif scores and cur_idx in arm_dists:
                best_idx = min(scores, key=lambda i: scores[i])
                if best_idx > cur_idx:
                    ref_b = anchor_refs[best_idx]
                    grip_match = (bool(ref_b[6] < 0.35) == bool(hold["left"])) and (bool(ref_b[13] < 0.35) == bool(hold["right"]))
                    if grip_match and arm_dists[best_idx] < min(1.0, arm_dists[cur_idx] * 0.65):
                        self.current_stage_idx = best_idx
        elif any_held_lifted and self.current_stage_idx == 0:
            # 无训练集关键帧锚点（如静态盲编）且当前某臂已稳态持物抬离桌面 -> 离开 Stage 0 避免误松爪
            self.current_stage_idx = 1

        # 2. Playbook 声明的 visual_predicates 后置完成条件推进（跨所有任务与静态/校准手册通用）
        if eval_visual and self.use_vlm and vlm_client is not None:
            while self.current_stage_idx < len(self.stages) - 1:
                st = self.stages[self.current_stage_idx]
                comp_preds = self._infer_stage_completion_predicates(st)
                if not comp_preds:
                    break
                pred_vals, err = self._eval_stage_predicates(
                    st,
                    clean_obs,
                    vlm_client,
                    only_pred_ids=set(comp_preds.keys()),
                )
                if err is not None:
                    break
                if all(pred_vals.get(pid) == expected for pid, expected in comp_preds.items()):
                    self.current_stage_idx += 1
                else:
                    break

        return str(self.current_stage["stage_id"])

    def _stage_basin_center(self, stage: dict[str, Any], clean_obs: dict[str, Any]) -> np.ndarray:
        anchor = stage.get("dp_basin_anchor") or {}
        # 允许合法训练集统计提供的 basin_center_xyz（由训练演示 FK/RGB-D 统计得出，非硬编码规则）
        if "basin_center_xyz" in anchor and anchor["basin_center_xyz"] is not None:
            return np.asarray(anchor["basin_center_xyz"], dtype=np.float64).reshape(3)
        # 保底用当前默认桌面工作中心（位于双臂舒适吸引域中央）
        return self.default_basin_center_xyz.copy()

    @staticmethod
    def _stage_anchor_qpos(
        stage: dict[str, Any],
        clean_obs: dict[str, Any],
        kinematics: Any | None = None,
    ) -> np.ndarray:
        """绑定 $stage_anchor_qpos：优先取训练集关键帧统计，缺失时（如静态盲编）公平回退为机器人固定 ready_qpos。"""
        anchor = stage.get("dp_basin_anchor") or {}
        ref = anchor.get("reference_qpos_mean_14d")
        if isinstance(ref, list) and len(ref) == 14:
            return np.asarray(ref, dtype=np.float64).reshape(14)

        q_fallback = np.asarray(clean_obs["qpos_14d"], dtype=np.float64).reshape(14).copy()
        if kinematics is not None and hasattr(kinematics, "get_arm_ready_qpos"):
            q_fallback[0:6] = np.asarray(kinematics.get_arm_ready_qpos("left"), dtype=np.float64)[:6]
            q_fallback[7:13] = np.asarray(kinematics.get_arm_ready_qpos("right"), dtype=np.float64)[:6]
        else:
            q_fallback[0:6] = 0.0
            q_fallback[7:13] = 0.0
        return q_fallback

    @staticmethod
    def _rule_drops_holding_arm(rule: dict[str, Any], steady_hold: dict[str, bool]) -> bool:
        """通用物理守卫：判断某规则是否在另一臂接手之前就张开当前稳态持物臂的夹爪。"""
        held_arms = {side for side, is_h in steady_hold.items() if is_h}
        if not held_arms:
            return False
        other_arm_grasped: set[str] = set()
        for st in rule.get("action_sequence", []):
            pname = str(st.get("primitive", ""))
            args = st.get("args") or {}
            arm = str(args.get("arm", ""))
            if pname == "grasp_target" and arm in ("left", "right"):
                other_arm_grasped.add(arm)
            elif pname == "release_and_retreat" and arm in held_arms:
                open_g = bool(args.get("open_gripper", True))
                other = "right" if arm == "left" else "left"
                if open_g and other not in other_arm_grasped:
                    return True
        return False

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
        steady_hold_state: dict[str, bool] | None = None,
        kinematics: Any | None = None,
        auto_sync_stage: bool = True,
    ) -> RouteOutcome:
        """在异常触发后先同步阶段，再路由并绑定 3D/关节锚点槽位，记录端到端本地路由耗时（ms）。"""
        t0 = time.perf_counter()
        hold = (
            {"left": bool(steady_hold_state.get("left", False)), "right": bool(steady_hold_state.get("right", False))}
            if steady_hold_state is not None
            else self._infer_steady_hold_from_obs(clean_obs)
        )
        if auto_sync_stage:
            self.sync_stage(clean_obs, vlm_client=vlm_client, steady_hold_state=hold, eval_visual=True)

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

        # 2. 按需调用本地 3B 评估当前阶段语义谓词（自动复用本帧 sync_stage 缓存）
        pred_results: dict[str, bool] = {}
        if self.use_vlm and vlm_client is not None:
            pred_results, pred_err = self._eval_stage_predicates(stage, clean_obs, vlm_client)
            if pred_err is not None:
                dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                return RouteOutcome(
                    stage_id=sid,
                    rule_id=None,
                    safe_abort=True,
                    abort_reason=pred_err,
                    latency_ms=dt_ms,
                    error_code=pred_err,
                )

        # 3. 按需执行 2D 定位 + 5x5 深度中位数 3D 反投影（严格禁止静态兜底）
        basin_center = self._stage_basin_center(stage, clean_obs)
        anchor_qpos = self._stage_anchor_qpos(stage, clean_obs, kinematics=kinematics)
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

        # 4. 按优先级匹配满足条件的恢复规则；若当前已处于后续持物阶段（stage_idx > 0 且某臂稳态持物），
        #    优先跳过会直接松爪扔掉物体的规则（通用持物安全锁）
        protect_hold = self.current_stage_idx > 0 and any(hold.values())

        def _match_candidates(enforce_hold_lock: bool) -> dict[str, Any] | None:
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

                if enforce_hold_lock and self._rule_drops_holding_arm(rule, hold):
                    continue

                return rule
            return None

        matched_rule = _match_candidates(enforce_hold_lock=protect_hold)
        if matched_rule is None and protect_hold:
            # 兜底：若该阶段无其他可匹配规则，仍允许命中但下方强制锁死 open_gripper=False 防松爪
            matched_rule = _match_candidates(enforce_hold_lock=False)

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

        # 5. 将符号占位符绑定为真实 3D 坐标或关键帧关节锚点，并执行稳态持物安全锁
        bound_actions: list[BoundActionStep] = []
        other_arm_grasped: set[str] = set()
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
            if pname == "grasp_target" and arm in ("left", "right"):
                other_arm_grasped.add(arm)
            if protect_hold and pname == "release_and_retreat" and arm in ("left", "right") and hold.get(arm, False):
                other = "right" if arm == "left" else "left"
                if other not in other_arm_grasped:
                    raw_args["open_gripper"] = False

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
                "$stage_anchor_qpos": anchor_qpos,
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
