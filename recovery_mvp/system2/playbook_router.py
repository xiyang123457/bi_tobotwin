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

from ..env_wrapper.grounding_3d import Grounding3DResult, crop_fk_ee_roi, unproject_2d_to_3d, unproject_bbox_to_3d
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
    vlm_calls_count: int = 0
    physical_veto_hits: int = 0
    veto_details: dict[str, str] = field(default_factory=dict)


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
        d_empty_default_m: float = 0.005,
        gripper_max_stroke_m: float = 0.045,
        fk_ee_crop_ratio: float = 0.45,
    ) -> None:
        assert_valid_playbook(playbook, require_frozen=require_frozen)
        self.playbook = copy.deepcopy(playbook)
        self.playbook_sha256 = compute_playbook_sha256(self.playbook)
        self.use_vlm = bool(use_vlm)
        self.table_z = float(table_z)
        self.d_empty_default_m = float(d_empty_default_m)
        self.gripper_max_stroke_m = float(gripper_max_stroke_m)
        self.fk_ee_crop_ratio = float(fk_ee_crop_ratio)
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
        d_empty_default_m: float = 0.005,
        gripper_max_stroke_m: float = 0.045,
        fk_ee_crop_ratio: float = 0.45,
    ) -> "PlaybookRouter":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            data,
            require_frozen=require_frozen,
            use_vlm=use_vlm,
            default_basin_center_xyz=default_basin_center_xyz,
            table_z=table_z,
            d_empty_default_m=d_empty_default_m,
            gripper_max_stroke_m=gripper_max_stroke_m,
            fk_ee_crop_ratio=fk_ee_crop_ratio,
        )

    def reset(self) -> None:
        self.current_stage_idx: int = 0
        self.retry_counts_by_stage: dict[str, int] = {s["stage_id"]: 0 for s in self.stages}
        self._pred_cache_step: int | None = None
        self._pred_cache_values: dict[str, bool] = {}
        self._pred_cache_veto: dict[str, str] = {}
        self._obj_cache_step: int | None = None
        self._obj_cache_desc: str | None = None
        self._obj_cache_res: Grounding3DResult | None = None
        self._obj_cache_err: str | None = None
        self._step_vlm_calls: int = 0
        self._step_veto_hits: int = 0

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

    def _ensure_frame_cache(self, clean_obs: dict[str, Any]) -> int:
        step_idx = int(clean_obs.get("step_idx", -1))
        if self._pred_cache_step != step_idx:
            self._pred_cache_step = step_idx
            self._pred_cache_values = {}
            self._pred_cache_veto = {}
            self._obj_cache_step = None
            self._obj_cache_desc = None
            self._obj_cache_res = None
            self._obj_cache_err = None
            self._step_vlm_calls = 0
            self._step_veto_hits = 0
        return step_idx

    def _gripper_width_m(self, clean_obs: dict[str, Any], arm: str) -> float:
        key = "gripper_opening_left" if arm == "left" else "gripper_opening_right"
        raw = float(clean_obs.get(key, 1.0))
        return float(np.clip(raw, 0.0, 1.0) * self.gripper_max_stroke_m)

    def _get_or_ground_obj_xyz(
        self,
        stage: dict[str, Any],
        clean_obs: dict[str, Any],
        vlm_client: Any | None,
        basin_center: np.ndarray,
    ) -> tuple[np.ndarray | None, float | None, str | None]:
        step_idx = self._ensure_frame_cache(clean_obs)
        target_desc = str(stage.get("target_object_description") or stage.get("description") or "target object")
        if self._obj_cache_step == step_idx and self._obj_cache_desc == target_desc:
            res = self._obj_cache_res
            err = self._obj_cache_err
            if res is not None and res.ok and res.xyz is not None:
                return res.xyz, float(np.linalg.norm(res.xyz[:2] - basin_center[:2])), None
            return None, None, err or "DEPTH_INVALID"

        self._obj_cache_step = step_idx
        self._obj_cache_desc = target_desc
        if self.use_vlm and vlm_client is not None:
            g3d, g_err = self._ground_target_object_3d(clean_obs, vlm_client, target_desc)
            self._step_vlm_calls += 1
            self._obj_cache_res = g3d
            self._obj_cache_err = g_err
            if g3d.ok and g3d.xyz is not None:
                return g3d.xyz, float(np.linalg.norm(g3d.xyz[:2] - basin_center[:2])), None
            return None, None, g_err or "DEPTH_INVALID"

        # G4_no_vlm_ablation：关闭 3B 定位时仅用吸引域中心，不偷看真值
        g3d = Grounding3DResult(ok=True, xyz=basin_center.copy())
        self._obj_cache_res = g3d
        self._obj_cache_err = None
        return basin_center.copy(), 0.0, None

    def _eval_proprio_only_predicate(
        self,
        pred: dict[str, Any],
        clean_obs: dict[str, Any],
        hold: dict[str, bool],
    ) -> bool:
        pcond = pred.get("proprio_cond") or {}
        arm = str(pcond.get("arm", "left"))
        cond = str(pcond.get("condition", "not_holding"))
        width_m = self._gripper_width_m(clean_obs, arm)
        if cond == "gripper_open":
            return width_m >= self.gripper_max_stroke_m * 0.70
        if cond == "gripper_closed_empty":
            return (width_m < self.d_empty_default_m) and (not bool(hold.get(arm, False)))
        if cond == "steady_holding":
            return bool(hold.get(arm, False)) and (width_m >= self.d_empty_default_m)
        if cond == "not_holding":
            return not bool(hold.get(arm, False))
        return False

    def _select_vlm_view(
        self,
        pred: dict[str, Any],
        clean_obs: dict[str, Any],
    ) -> tuple[np.ndarray, np.ndarray | None, str]:
        """按 Schema v1.2 camera / roi_mode 选择最优视角图（优先单张腕部图或 FK-ROI，零额外检测器）。"""
        cam = str(pred.get("camera", "head_camera"))
        roi_mode = str(pred.get("roi_mode", "full"))
        pveto = pred.get("physical_veto") if isinstance(pred.get("physical_veto"), dict) else {}

        if roi_mode == "fk_ee_crop":
            arm = str(pveto.get("arm") or pred.get("arm") or ("right" if cam == "right_wrist" else "left"))
            ee_key = "ee_pose_left" if arm == "left" else "ee_pose_right"
            ee_xyz = np.asarray(clean_obs[ee_key][:3], dtype=np.float64)
            crop, _ = crop_fk_ee_roi(
                clean_obs["rgb_head"],
                ee_xyz,
                clean_obs["cam_intrinsics_head"],
                clean_obs["cam_extrinsics_head"],
                crop_ratio=self.fk_ee_crop_ratio,
            )
            if crop is not None:
                return crop, None, f"head_camera:fk_ee_crop:{arm}"
            return clean_obs["rgb_head"], None, "head_camera:full"

        if cam == "left_wrist":
            # v1.2 腕部单图直判，根除俯视遮挡幻觉并压低延迟
            return clean_obs["rgb_left_wrist"], None, "left_wrist:full"
        if cam == "right_wrist":
            return clean_obs["rgb_right_wrist"], None, "right_wrist:full"
        return clean_obs["rgb_head"], None, "head_camera:full"

    def _eval_single_predicate(
        self,
        pred: dict[str, Any],
        *,
        stage: dict[str, Any],
        clean_obs: dict[str, Any],
        hold: dict[str, bool],
        vlm_client: Any | None,
        basin_center: np.ndarray,
    ) -> tuple[bool | None, str | None, bool, str | None]:
        """按 Schema v1.2 模态分流评估单条谓词。

        Returns:
            (bool_val_or_none, error_code_or_none, called_vlm, veto_reason_or_none)
        """
        step_idx = self._ensure_frame_cache(clean_obs)
        pid = str(pred["pred_id"])
        if pid in self._pred_cache_values:
            return self._pred_cache_values[pid], None, False, self._pred_cache_veto.get(pid)

        check_type = str(pred.get("check_type", "vlm_only"))

        # 1. proprio_only：< 1 ms 纯本体判定，绝不调 VLM
        if check_type == "proprio_only":
            val = self._eval_proprio_only_predicate(pred, clean_obs, hold)
            self._pred_cache_values[pid] = val
            return val, None, False, None

        # 2. veto_then_vlm：先 < 1 ms 空爪物理一票否决 -> 再按需合法 RGB-D 距离否决 -> 灰区才唤醒 3B
        if check_type == "veto_then_vlm":
            pveto = pred.get("physical_veto") or {}
            arm = str(pveto.get("arm", "left"))
            req_non_empty = bool(pveto.get("require_non_empty_gripper", True))
            if req_non_empty:
                width_m = self._gripper_width_m(clean_obs, arm)
                if width_m < self.d_empty_default_m and not bool(hold.get(arm, False)):
                    self._pred_cache_values[pid] = False
                    self._pred_cache_veto[pid] = "empty_gripper"
                    self._step_veto_hits += 1
                    return False, None, False, "empty_gripper"

            max_dist = pveto.get("max_ee_to_obj_dist_m")
            if max_dist is not None:
                obj_xyz, _, _ = self._get_or_ground_obj_xyz(stage, clean_obs, vlm_client, basin_center)
                if obj_xyz is not None:
                    ee_key = "ee_pose_left" if arm == "left" else "ee_pose_right"
                    ee_xyz = np.asarray(clean_obs[ee_key][:3], dtype=np.float64)
                    dist_m = float(np.linalg.norm(ee_xyz - obj_xyz))
                    if dist_m > float(max_dist):
                        self._pred_cache_values[pid] = False
                        self._pred_cache_veto[pid] = "ee_obj_far"
                        self._step_veto_hits += 1
                        return False, None, False, "ee_obj_far"

        # 3. vlm_only 或物理灰区：按 camera + roi_mode 唤醒本地 3B 单次快判
        if not self.use_vlm or vlm_client is None:
            return None, None, False, None

        main_img, wrist_img, view_key = self._select_vlm_view(pred, clean_obs)
        if hasattr(vlm_client, "prepare_frame_cache"):
            try:
                vlm_client.prepare_frame_cache(main_img, frame_id=step_idx, view_key=view_key)
            except TypeError:
                vlm_client.prepare_frame_cache(main_img, frame_id=step_idx)

        try:
            res = vlm_client.eval_yn_predicate(
                main_img,
                str(pred["question_yn"]),
                yes_threshold=float(pred.get("yes_threshold", 0.60)),
                wrist_image=wrist_img,
                frame_id=step_idx,
                view_key=view_key,
            )
        except TypeError:
            res = vlm_client.eval_yn_predicate(
                main_img,
                str(pred["question_yn"]),
                yes_threshold=float(pred.get("yes_threshold", 0.60)),
                wrist_image=wrist_img,
            )
        self._step_vlm_calls += 1
        if not res.ok or res.answer is None:
            return None, (res.error_code or "PARSE_FAIL"), True, None
        val = bool(res.answer)
        self._pred_cache_values[pid] = val
        return val, None, True, None

    def _eval_stage_predicates(
        self,
        stage: dict[str, Any],
        clean_obs: dict[str, Any],
        vlm_client: Any,
        *,
        only_pred_ids: set[str] | None = None,
        steady_hold_state: dict[str, bool] | None = None,
    ) -> tuple[dict[str, bool], str | None]:
        self._ensure_frame_cache(clean_obs)
        hold = (
            {"left": bool(steady_hold_state.get("left", False)), "right": bool(steady_hold_state.get("right", False))}
            if steady_hold_state is not None
            else self._infer_steady_hold_from_obs(clean_obs)
        )
        basin_center = self._stage_basin_center(stage, clean_obs)
        results: dict[str, bool] = {}
        for pred in stage.get("visual_predicates", []):
            pid = str(pred["pred_id"])
            if only_pred_ids is not None and pid not in only_pred_ids:
                continue
            val, err, _, _ = self._eval_single_predicate(
                pred,
                stage=stage,
                clean_obs=clean_obs,
                hold=hold,
                vlm_client=vlm_client,
                basin_center=basin_center,
            )
            if err is not None:
                return results, err
            if val is not None:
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

        # 2. Playbook 声明的 visual_predicates 后置完成条件惰性推进（物理否决为 False 时直接短路，0 VLM 调用）
        if eval_visual and (self.use_vlm and vlm_client is not None):
            while self.current_stage_idx < len(self.stages) - 1:
                st = self.stages[self.current_stage_idx]
                comp_preds = self._infer_stage_completion_predicates(st)
                if not comp_preds:
                    break
                pred_by_id = {str(p["pred_id"]): p for p in st.get("visual_predicates", []) if isinstance(p, dict) and p.get("pred_id")}
                basin_center = self._stage_basin_center(st, clean_obs)
                stage_done = True
                hit_err = False
                for pid, expected in comp_preds.items():
                    p_spec = pred_by_id.get(pid)
                    if p_spec is None:
                        stage_done = False
                        break
                    val, err, _, _ = self._eval_single_predicate(
                        p_spec,
                        stage=st,
                        clean_obs=clean_obs,
                        hold=hold,
                        vlm_client=vlm_client,
                        basin_center=basin_center,
                    )
                    if err is not None:
                        hit_err = True
                        stage_done = False
                        break
                    if val != expected:
                        stage_done = False
                        break
                if hit_err or not stage_done:
                    break
                self.current_stage_idx += 1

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
        """v1.2 惰性短路路由器：先重试超限 -> 阶段同步 -> 规则逐条惰性物理否决/按需 3B/按需反投影。"""
        t0 = time.perf_counter()
        self._ensure_frame_cache(clean_obs)
        vlm_calls_before = self._step_vlm_calls
        veto_hits_before = self._step_veto_hits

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

        def _delta_counts() -> tuple[int, int, dict[str, str]]:
            return (
                int(self._step_vlm_calls - vlm_calls_before),
                int(self._step_veto_hits - veto_hits_before),
                dict(self._pred_cache_veto),
            )

        # 1. 先检查纯重试超限安全中止规则（0 延迟，不唤醒 VLM）
        for rule in rules:
            when = rule.get("when", {})
            if "retry_count_gte" in when and retry_cnt >= int(when["retry_count_gte"]):
                seq = rule.get("action_sequence", [])
                if seq and seq[0].get("primitive") == "SAFE_ABORT":
                    dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    vc, vh, vd = _delta_counts()
                    return RouteOutcome(
                        stage_id=sid,
                        rule_id=str(rule.get("rule_id")),
                        safe_abort=True,
                        abort_reason=str(seq[0].get("args", {}).get("reason", "max_retry_exceeded")),
                        latency_ms=dt_ms,
                        vlm_calls_count=vc,
                        physical_veto_hits=vh,
                        veto_details=vd,
                    )

        basin_center = self._stage_basin_center(stage, clean_obs)
        anchor_qpos = self._stage_anchor_qpos(stage, clean_obs, kinematics=kinematics)
        pred_specs = {
            str(p["pred_id"]): p
            for p in stage.get("visual_predicates", [])
            if isinstance(p, dict) and p.get("pred_id")
        }

        pred_results: dict[str, bool] = {}
        obj_xyz: np.ndarray | None = None
        dist_to_basin: float | None = None
        grounding_err: str | None = None
        hard_pred_err: str | None = None

        # 2. 按 priority 惰性扫描候选规则：只评估被候选规则实际引用的谓词与几何条件，先物理短路再按需调 3B
        protect_hold = self.current_stage_idx > 0 and any(hold.values())

        def _match_candidates(enforce_hold_lock: bool) -> dict[str, Any] | None:
            nonlocal obj_xyz, dist_to_basin, grounding_err, hard_pred_err
            for rule in rules:
                when = rule.get("when", {})
                allowed_anoms = when.get("anomaly_types")
                if allowed_anoms and anomaly_type not in allowed_anoms:
                    continue
                if "retry_count_lt" in when and not (retry_cnt < int(when["retry_count_lt"])):
                    continue
                if "retry_count_gte" in when and not (retry_cnt >= int(when["retry_count_gte"])):
                    continue
                if enforce_hold_lock and self._rule_drops_holding_arm(rule, hold):
                    continue

                # 惰性评估该规则实际引用的谓词（先 proprio_only / physical_veto 短路，灰区才调 3B）
                when_preds = when.get("predicates")
                if isinstance(when_preds, dict) and when_preds:
                    pred_ok = True
                    for wpid, expected_bool in when_preds.items():
                        p_spec = pred_specs.get(str(wpid))
                        if p_spec is None:
                            pred_ok = False
                            break
                        ctype = str(p_spec.get("check_type", "vlm_only"))
                        # 在 use_vlm=False 消融模式下，跳过纯视觉谓词但保留纯本体/物理否决能力
                        if (not self.use_vlm or vlm_client is None) and ctype == "vlm_only":
                            continue
                        val, err, _, _ = self._eval_single_predicate(
                            p_spec,
                            stage=stage,
                            clean_obs=clean_obs,
                            hold=hold,
                            vlm_client=vlm_client,
                            basin_center=basin_center,
                        )
                        if err is not None:
                            hard_pred_err = err
                            return None
                        if val is None:
                            # use_vlm=False 且物理未否决，消融模式忽略视觉灰区
                            continue
                        pred_results[str(wpid)] = val
                        if val != bool(expected_bool):
                            pred_ok = False
                            break
                    if not pred_ok:
                        continue

                # 仅当该规则需要 geometry_cond 时，才惰性执行 2D 定位 + 深度反投影（本帧缓存复用）
                if when.get("geometry_cond"):
                    obj_xyz, dist_to_basin, g_err = self._get_or_ground_obj_xyz(stage, clean_obs, vlm_client, basin_center)
                    if g_err is not None:
                        grounding_err = g_err
                    if not _eval_geometry_cond(str(when["geometry_cond"]), dist_to_basin):
                        continue

                return rule
            return None

        matched_rule = _match_candidates(enforce_hold_lock=protect_hold)
        if hard_pred_err is not None:
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            vc, vh, vd = _delta_counts()
            return RouteOutcome(
                stage_id=sid,
                rule_id=None,
                safe_abort=True,
                abort_reason=hard_pred_err,
                latency_ms=dt_ms,
                predicate_results=pred_results,
                error_code=hard_pred_err,
                vlm_calls_count=vc,
                physical_veto_hits=vh,
                veto_details=vd,
            )

        if matched_rule is None and protect_hold:
            # 兜底：若该阶段无其他可匹配规则，仍允许命中但下方强制锁死 open_gripper=False 防松爪
            matched_rule = _match_candidates(enforce_hold_lock=False)
            if hard_pred_err is not None:
                dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                vc, vh, vd = _delta_counts()
                return RouteOutcome(
                    stage_id=sid,
                    rule_id=None,
                    safe_abort=True,
                    abort_reason=hard_pred_err,
                    latency_ms=dt_ms,
                    predicate_results=pred_results,
                    error_code=hard_pred_err,
                    vlm_calls_count=vc,
                    physical_veto_hits=vh,
                    veto_details=vd,
                )

        if matched_rule is None:
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            vc, vh, vd = _delta_counts()
            return RouteOutcome(
                stage_id=sid,
                rule_id=None,
                safe_abort=True,
                abort_reason=grounding_err or "NO_MATCHING_RULE",
                latency_ms=dt_ms,
                predicate_results=pred_results,
                grounded_obj_xyz=obj_xyz,
                error_code=grounding_err,
                vlm_calls_count=vc,
                physical_veto_hits=vh,
                veto_details=vd,
            )

        # 3. 命中规则后，仅当动作序列确实引用 $obj_3d_xyz / $secondary_obj_3d_xyz 时才按需定位（本帧缓存复用）
        needs_obj = any(
            v in ("$obj_3d_xyz", "$secondary_obj_3d_xyz")
            for st in matched_rule.get("action_sequence", [])
            for v in (st.get("args") or {}).values()
        )
        if needs_obj and obj_xyz is None:
            obj_xyz, dist_to_basin, g_err = self._get_or_ground_obj_xyz(stage, clean_obs, vlm_client, basin_center)
            if g_err is not None:
                grounding_err = g_err

        # 4. 将符号占位符绑定为真实 3D 坐标或关键帧关节锚点，并执行稳态持物安全锁
        bound_actions: list[BoundActionStep] = []
        other_arm_grasped: set[str] = set()
        for step_spec in matched_rule["action_sequence"]:
            pname = str(step_spec["primitive"])
            raw_args = copy.deepcopy(step_spec.get("args") or {})
            if pname == "SAFE_ABORT":
                dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                vc, vh, vd = _delta_counts()
                return RouteOutcome(
                    stage_id=sid,
                    rule_id=str(matched_rule.get("rule_id")),
                    safe_abort=True,
                    abort_reason=str(raw_args.get("reason", "rule_safe_abort")),
                    latency_ms=dt_ms,
                    predicate_results=pred_results,
                    grounded_obj_xyz=obj_xyz,
                    vlm_calls_count=vc,
                    physical_veto_hits=vh,
                    veto_details=vd,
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
                        vc, vh, vd = _delta_counts()
                        return RouteOutcome(
                            stage_id=sid,
                            rule_id=str(matched_rule.get("rule_id")),
                            safe_abort=True,
                            abort_reason=f"slot_{v}_unresolved:{err_c}",
                            latency_ms=dt_ms,
                            predicate_results=pred_results,
                            grounded_obj_xyz=None,
                            error_code=err_c,
                            vlm_calls_count=vc,
                            physical_veto_hits=vh,
                            veto_details=vd,
                        )
                    raw_args[k] = resolved.copy()
            bound_actions.append(BoundActionStep(primitive=pname, args=raw_args))

        self.retry_counts_by_stage[sid] = retry_cnt + 1
        hmode = str(override_handoff_mode or matched_rule.get("handoff_mode", "inpainting"))
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        vc, vh, vd = _delta_counts()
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
            vlm_calls_count=vc,
            physical_veto_hits=vh,
            veto_details=vd,
        )
