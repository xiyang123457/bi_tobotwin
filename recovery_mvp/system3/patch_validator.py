"""Guard 4：Playbook JSON Schema 强校验 + 严禁硬编码世界坐标 Linter（patch_validator.py）。

红线约束（严格对齐 mvp_spec_for_ai.md 2.4 & 3.1 节）：
1. 任何原语的位置参数（target_xyz / src_xyz / dst_xyz / pos / xyz 等）严禁出现字面量三维世界坐标数组，
   只允许使用白名单符号占位符（$obj_3d_xyz / $stage_basin_center / $other_arm_xyz 等）；
2. 允许修改的标量安全阈值严格限定在任务无关物理范围内（空抓宽度 0.005..0.03m、边缘半径 0.08..0.25m、
   抬升净空 0.02..0.15m、重试上限 1..3）；
3. 仅允许调用 5 个通用原语 + SAFE_ABORT，严禁注入未知原语或自由代码；
4. 补丁合入必须升级 generation 并在冻结时写入 calibrated_on_seeds_sha256 与 frozen=true。
"""
from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass
from typing import Any

ALLOWED_PRIMITIVES_AND_ABORT: frozenset[str] = frozenset(
    {
        "release_and_retreat",
        "yield_to_safe",
        "align_to_pose",
        "push_to_region",
        "grasp_target",
        "SAFE_ABORT",
    }
)

ALLOWED_3D_PLACEHOLDERS: frozenset[str] = frozenset(
    {
        "$obj_3d_xyz",
        "$stage_basin_center",
        "$other_arm_xyz",
        "$secondary_obj_3d_xyz",
        "$goal_3d_xyz",
    }
)

ALLOWED_QPOS_PLACEHOLDERS: frozenset[str] = frozenset(
    {
        "$stage_anchor_qpos",
    }
)

ALLOWED_CAMERAS: frozenset[str] = frozenset({"head_camera", "left_wrist", "right_wrist"})
ALLOWED_HANDOFF_MODES: frozenset[str] = frozenset({"hard_cut", "inpainting"})
ALLOWED_ANOMALY_TYPES: frozenset[str] = frozenset(
    {"stall", "oscillation", "empty_grasp", "slip", "dp_high_variance"}
)
ALLOWED_CHECK_TYPES: frozenset[str] = frozenset({"proprio_only", "veto_then_vlm", "vlm_only"})
ALLOWED_ROI_MODES: frozenset[str] = frozenset({"full", "fk_ee_crop"})
ALLOWED_PROPRIO_CONDS: frozenset[str] = frozenset(
    {"gripper_open", "gripper_closed_empty", "steady_holding", "not_holding"}
)
FORBIDDEN_OBJECT_SIZE_KEYS: frozenset[str] = frozenset(
    {
        "min_object_width_m",
        "max_object_width_m",
        "object_width_m",
        "object_size_m",
        "block_width_m",
        "cube_size_m",
        "d_empty_m",
        "d_empty_default_m",
    }
)
POSITIONAL_ARG_KEYS: frozenset[str] = frozenset(
    {"target_xyz", "src_xyz", "dst_xyz", "xyz", "pos", "position", "point", "center", "goal_xyz"}
)
QPOS_ARG_KEYS: frozenset[str] = frozenset(
    {"target_qpos", "target_qpos_14d", "qpos", "qpos_14d", "joint_target"}
)

SCALAR_BOUNDS: dict[str, tuple[float, float]] = {
    "empty_grasp_width_m": (0.005, 0.03),
    "edge_safe_radius_m": (0.08, 0.25),
    "workspace_center_offset_range_m": (0.08, 0.25),
    "max_ee_to_obj_dist_m": (0.10, 0.20),
    "clearance_z": (0.02, 0.15),
    "pre_offset_z": (0.02, 0.15),
    "lift_z": (0.02, 0.15),
    "retreat_dist_m": (0.02, 0.15),
    "yes_threshold": (0.10, 0.95),
    "retry_count_lt": (1, 3),
    "retry_count_gte": (1, 3),
}


@dataclass(frozen=True)
class ValidationErrorItem:
    code: str
    path: str
    message: str

    def format(self) -> str:
        return f"[{self.code}] {self.path}: {self.message}"


class PlaybookValidationError(ValueError):
    """Playbook Schema 不合法或检测到硬编码世界坐标时抛出。"""

    def __init__(self, errors: list[ValidationErrorItem]) -> None:
        self.errors = errors
        msg = "; ".join(e.format() for e in errors[:8])
        if len(errors) > 8:
            msg += f" ... (+{len(errors) - 8} more)"
        super().__init__(msg)


def _is_numeric_3vec(val: Any) -> bool:
    if not isinstance(val, (list, tuple)) or len(val) != 3:
        return False
    return all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in val)


def _is_numeric_array(val: Any, *, min_len: int = 4) -> bool:
    if not isinstance(val, (list, tuple)) or len(val) < min_len:
        return False
    return all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in val)


def _check_scalar_bound(key: str, val: Any, path: str, errors: list[ValidationErrorItem]) -> None:
    if key not in SCALAR_BOUNDS:
        return
    lo, hi = SCALAR_BOUNDS[key]
    if not isinstance(val, (int, float)) or isinstance(val, bool):
        errors.append(ValidationErrorItem("INVALID_SCALAR_TYPE", path, f"{key} 必须为数值，实际 {type(val).__name__}"))
        return
    if float(val) < lo or float(val) > hi:
        errors.append(
            ValidationErrorItem("SCALAR_OUT_OF_RANGE", path, f"{key}={val} 超出允许通用范围 [{lo}, {hi}]")
        )


def _lint_action_args(args: dict[str, Any], path: str, errors: list[ValidationErrorItem]) -> None:
    if not isinstance(args, dict):
        errors.append(ValidationErrorItem("SCHEMA_INVALID", path, "args 必须为对象"))
        return
    for k, v in args.items():
        kp = f"{path}.{k}"
        if k in POSITIONAL_ARG_KEYS:
            if _is_numeric_3vec(v):
                errors.append(
                    ValidationErrorItem(
                        "HARDCODED_WORLD_COORD",
                        kp,
                        f"严禁在 Playbook 动作参数中写死三维世界坐标 {v}，必须使用符号占位符 {sorted(ALLOWED_3D_PLACEHOLDERS)}",
                    )
                )
            elif not isinstance(v, str) or v not in ALLOWED_3D_PLACEHOLDERS:
                errors.append(
                    ValidationErrorItem(
                        "INVALID_PLACEHOLDER",
                        kp,
                        f"位置参数 '{v}' 非法，仅允许符号占位符 {sorted(ALLOWED_3D_PLACEHOLDERS)}",
                    )
                )
        elif k in QPOS_ARG_KEYS:
            if _is_numeric_3vec(v) or _is_numeric_array(v, min_len=2):
                errors.append(
                    ValidationErrorItem(
                        "HARDCODED_JOINT_ARRAY",
                        kp,
                        f"严禁在 Playbook 动作参数中写死字面量关节数组，仅允许符号占位符 {sorted(ALLOWED_QPOS_PLACEHOLDERS)}",
                    )
                )
            elif not isinstance(v, str) or v not in ALLOWED_QPOS_PLACEHOLDERS:
                errors.append(
                    ValidationErrorItem(
                        "INVALID_PLACEHOLDER",
                        kp,
                        f"关节目标参数 '{v}' 非法，仅允许符号占位符 {sorted(ALLOWED_QPOS_PLACEHOLDERS)}",
                    )
                )
        elif k != "approach_rpy" and _is_numeric_3vec(v):
            errors.append(
                ValidationErrorItem(
                    "HARDCODED_WORLD_COORD",
                    kp,
                    f"检测到疑似硬编码三维坐标数组 {v}（严禁在规则中背具体坐标）",
                )
            )
        elif _is_numeric_array(v, min_len=4):
            errors.append(
                ValidationErrorItem(
                    "HARDCODED_JOINT_ARRAY",
                    kp,
                    f"检测到禁止的字面量数值数组（长度 {len(v)}），严禁在动作参数中硬编码关节角或轨迹",
                )
            )
        elif isinstance(v, dict):
            _lint_action_args(v, kp, errors)
        else:
            _check_scalar_bound(k, v, kp, errors)


def validate_playbook(
    playbook: dict[str, Any],
    *,
    require_frozen: bool = False,
) -> list[ValidationErrorItem]:
    """校验 Playbook 完整结构、禁止硬编码坐标与标量边界。返回错误列表（空表示合法）。"""
    errors: list[ValidationErrorItem] = []
    if not isinstance(playbook, dict):
        return [ValidationErrorItem("SCHEMA_INVALID", "$", "Playbook 根节点必须为 JSON object")]

    for req_key in ("schema_version", "task_name", "generation", "frozen", "compiler_model", "stages"):
        if req_key not in playbook:
            errors.append(ValidationErrorItem("SCHEMA_MISSING_KEY", f"$.{req_key}", f"缺少顶层必需字段 '{req_key}'"))

    if require_frozen and playbook.get("frozen") is not True:
        errors.append(ValidationErrorItem("PLAYBOOK_NOT_FROZEN", "$.frozen", "评测期 Playbook 必须标记 frozen=true"))

    # 检查可选顶层全局可校准标量阈值
    tuned = playbook.get("calibrated_thresholds")
    if isinstance(tuned, dict):
        for tk, tv in tuned.items():
            if _is_numeric_3vec(tv):
                errors.append(ValidationErrorItem("HARDCODED_WORLD_COORD", f"$.calibrated_thresholds.{tk}", f"禁止在阈值中写入 3D 坐标 {tv}"))
            else:
                _check_scalar_bound(tk, tv, f"$.calibrated_thresholds.{tk}", errors)

    stages = playbook.get("stages")
    if not isinstance(stages, list) or not stages:
        errors.append(ValidationErrorItem("SCHEMA_INVALID", "$.stages", "stages 必须为非空数组"))
        return errors

    seen_stage_ids: set[str] = set()
    for s_idx, stage in enumerate(stages):
        sp = f"$.stages[{s_idx}]"
        if not isinstance(stage, dict):
            errors.append(ValidationErrorItem("SCHEMA_INVALID", sp, "stage 必须为对象"))
            continue
        sid = stage.get("stage_id")
        if not isinstance(sid, str) or not sid:
            errors.append(ValidationErrorItem("SCHEMA_INVALID", f"{sp}.stage_id", "stage_id 必须为非空字符串"))
        elif sid in seen_stage_ids:
            errors.append(ValidationErrorItem("DUPLICATE_STAGE_ID", f"{sp}.stage_id", f"重复 stage_id '{sid}'"))
        else:
            seen_stage_ids.add(sid)

        # dp_basin_anchor
        anchor = stage.get("dp_basin_anchor")
        if isinstance(anchor, dict):
            if "workspace_center_offset_range_m" in anchor:
                _check_scalar_bound(
                    "workspace_center_offset_range_m",
                    anchor["workspace_center_offset_range_m"],
                    f"{sp}.dp_basin_anchor.workspace_center_offset_range_m",
                    errors,
                )
            for qk in ("reference_qpos_mean_14d", "reference_qpos_std_14d"):
                if qk in anchor and anchor[qk] is not None:
                    qarr = anchor[qk]
                    if not isinstance(qarr, list) or len(qarr) != 14:
                        errors.append(ValidationErrorItem("SCHEMA_INVALID", f"{sp}.dp_basin_anchor.{qk}", f"{qk} 必须为长度 14 的浮点数组"))

        # visual_predicates
        preds = stage.get("visual_predicates", [])
        if not isinstance(preds, list):
            errors.append(ValidationErrorItem("SCHEMA_INVALID", f"{sp}.visual_predicates", "visual_predicates 必须为数组"))
            preds = []
        pred_ids: set[str] = set()
        for p_idx, pred in enumerate(preds):
            pp = f"{sp}.visual_predicates[{p_idx}]"
            if not isinstance(pred, dict):
                errors.append(ValidationErrorItem("SCHEMA_INVALID", pp, "predicate 必须为对象"))
                continue
            pid = pred.get("pred_id")
            if not isinstance(pid, str) or not pid:
                errors.append(ValidationErrorItem("SCHEMA_INVALID", f"{pp}.pred_id", "pred_id 必须为非空字符串"))
            else:
                pred_ids.add(pid)
            check_type = pred.get("check_type", "vlm_only")
            if check_type not in ALLOWED_CHECK_TYPES:
                errors.append(
                    ValidationErrorItem(
                        "INVALID_CHECK_TYPE",
                        f"{pp}.check_type",
                        f"非法 check_type '{check_type}'，仅允许 {sorted(ALLOWED_CHECK_TYPES)}",
                    )
                )
            roi_mode = pred.get("roi_mode", "full")
            if roi_mode not in ALLOWED_ROI_MODES:
                errors.append(
                    ValidationErrorItem(
                        "INVALID_ROI_MODE",
                        f"{pp}.roi_mode",
                        f"非法 roi_mode '{roi_mode}'，仅允许 {sorted(ALLOWED_ROI_MODES)}",
                    )
                )
            cam = pred.get("camera", "head_camera")
            if cam not in ALLOWED_CAMERAS:
                errors.append(ValidationErrorItem("INVALID_CAMERA", f"{pp}.camera", f"非法相机 '{cam}'，仅允许 {sorted(ALLOWED_CAMERAS)}"))

            if check_type == "proprio_only":
                pcond = pred.get("proprio_cond")
                if pcond is not None:
                    if not isinstance(pcond, dict):
                        errors.append(ValidationErrorItem("SCHEMA_INVALID", f"{pp}.proprio_cond", "proprio_cond 必须为对象"))
                    else:
                        if pcond.get("arm") not in ("left", "right"):
                            errors.append(ValidationErrorItem("SCHEMA_INVALID", f"{pp}.proprio_cond.arm", "arm 必须为 'left' 或 'right'"))
                        if pcond.get("condition") not in ALLOWED_PROPRIO_CONDS:
                            errors.append(
                                ValidationErrorItem(
                                    "SCHEMA_INVALID",
                                    f"{pp}.proprio_cond.condition",
                                    f"非法 proprio condition '{pcond.get('condition')}'，仅允许 {sorted(ALLOWED_PROPRIO_CONDS)}",
                                )
                            )
            else:
                if "question_yn" not in pred or not isinstance(pred["question_yn"], str) or not pred["question_yn"].strip():
                    errors.append(ValidationErrorItem("SCHEMA_INVALID", f"{pp}.question_yn", "缺少非空 question_yn 字符串"))

            if check_type == "veto_then_vlm":
                pveto = pred.get("physical_veto")
                if not isinstance(pveto, dict):
                    errors.append(
                        ValidationErrorItem(
                            "MISSING_PHYSICAL_VETO",
                            f"{pp}.physical_veto",
                            "check_type=='veto_then_vlm' 时必须提供 physical_veto 对象",
                        )
                    )
                else:
                    if pveto.get("arm") not in ("left", "right"):
                        errors.append(
                            ValidationErrorItem(
                                "SCHEMA_INVALID",
                                f"{pp}.physical_veto.arm",
                                "physical_veto.arm 必须为 'left' 或 'right'",
                            )
                        )
                    for fk in pveto:
                        if str(fk) in FORBIDDEN_OBJECT_SIZE_KEYS:
                            errors.append(
                                ValidationErrorItem(
                                    "FORBIDDEN_OBJECT_SIZE_THRESHOLD",
                                    f"{pp}.physical_veto.{fk}",
                                    f"禁止在 physical_veto 中硬编码物体尺寸/自定义空爪阈值 '{fk}'（空爪死区唯一绑定 constants.yaml）",
                                )
                            )
                    if "require_non_empty_gripper" in pveto and not isinstance(pveto["require_non_empty_gripper"], bool):
                        errors.append(
                            ValidationErrorItem(
                                "SCHEMA_INVALID",
                                f"{pp}.physical_veto.require_non_empty_gripper",
                                "require_non_empty_gripper 必须为 bool",
                            )
                        )
                    if "max_ee_to_obj_dist_m" in pveto and pveto["max_ee_to_obj_dist_m"] is not None:
                        _check_scalar_bound(
                            "max_ee_to_obj_dist_m",
                            pveto["max_ee_to_obj_dist_m"],
                            f"{pp}.physical_veto.max_ee_to_obj_dist_m",
                            errors,
                        )
            elif "physical_veto" in pred and isinstance(pred["physical_veto"], dict):
                for fk in pred["physical_veto"]:
                    if str(fk) in FORBIDDEN_OBJECT_SIZE_KEYS:
                        errors.append(
                            ValidationErrorItem(
                                "FORBIDDEN_OBJECT_SIZE_THRESHOLD",
                                f"{pp}.physical_veto.{fk}",
                                f"禁止在 physical_veto 中硬编码物体尺寸/自定义空爪阈值 '{fk}'",
                            )
                        )

            if "yes_threshold" in pred:
                _check_scalar_bound("yes_threshold", pred["yes_threshold"], f"{pp}.yes_threshold", errors)

        # recovery_rules
        rules = stage.get("recovery_rules", [])
        if not isinstance(rules, list) or not rules:
            errors.append(ValidationErrorItem("SCHEMA_INVALID", f"{sp}.recovery_rules", "recovery_rules 必须为非空数组"))
            continue
        for r_idx, rule in enumerate(rules):
            rp = f"{sp}.recovery_rules[{r_idx}]"
            if not isinstance(rule, dict):
                errors.append(ValidationErrorItem("SCHEMA_INVALID", rp, "rule 必须为对象"))
                continue
            when = rule.get("when", {})
            if not isinstance(when, dict):
                errors.append(ValidationErrorItem("SCHEMA_INVALID", f"{rp}.when", "when 必须为对象"))
            else:
                for rk in ("retry_count_lt", "retry_count_gte"):
                    if rk in when:
                        _check_scalar_bound(rk, when[rk], f"{rp}.when.{rk}", errors)
                anom_list = when.get("anomaly_types")
                if anom_list is not None:
                    if not isinstance(anom_list, list):
                        errors.append(ValidationErrorItem("SCHEMA_INVALID", f"{rp}.when.anomaly_types", "anomaly_types 必须为列表"))
                    else:
                        bad_anoms = [a for a in anom_list if a not in ALLOWED_ANOMALY_TYPES]
                        if bad_anoms:
                            errors.append(
                                ValidationErrorItem(
                                    "INVALID_ANOMALY_TYPE",
                                    f"{rp}.when.anomaly_types",
                                    f"非法异常类型 {bad_anoms}，仅允许 {sorted(ALLOWED_ANOMALY_TYPES)}",
                                )
                            )
                when_preds = when.get("predicates", {})
                if isinstance(when_preds, dict):
                    for wpid in when_preds:
                        if pred_ids and wpid not in pred_ids:
                            errors.append(
                                ValidationErrorItem(
                                    "UNKNOWN_PREDICATE_REF",
                                    f"{rp}.when.predicates.{wpid}",
                                    f"引用了未在 stage '{sid}' 声明的谓词 '{wpid}'",
                                )
                            )
                # 防止在 geometry_cond 中塞入硬编码世界坐标数组字符串
                gcond = when.get("geometry_cond")
                if isinstance(gcond, str) and "[" in gcond and "," in gcond:
                    errors.append(
                        ValidationErrorItem("HARDCODED_WORLD_COORD", f"{rp}.when.geometry_cond", f"geometry_cond 禁止写坐标数组: {gcond}")
                    )

            hmode = rule.get("handoff_mode")
            if hmode is not None and hmode not in ALLOWED_HANDOFF_MODES:
                errors.append(ValidationErrorItem("INVALID_HANDOFF_MODE", f"{rp}.handoff_mode", f"非法 handoff_mode '{hmode}'"))

            seq = rule.get("action_sequence")
            if not isinstance(seq, list) or not seq:
                errors.append(ValidationErrorItem("SCHEMA_INVALID", f"{rp}.action_sequence", "action_sequence 必须为非空数组"))
                continue
            for a_idx, step_obj in enumerate(seq):
                ap = f"{rp}.action_sequence[{a_idx}]"
                if not isinstance(step_obj, dict):
                    errors.append(ValidationErrorItem("SCHEMA_INVALID", ap, "action 项必须为对象"))
                    continue
                pname = step_obj.get("primitive")
                if pname not in ALLOWED_PRIMITIVES_AND_ABORT:
                    errors.append(
                        ValidationErrorItem(
                            "ILLEGAL_PRIMITIVE",
                            f"{ap}.primitive",
                            f"非法原语 '{pname}'，仅允许 {sorted(ALLOWED_PRIMITIVES_AND_ABORT)}",
                        )
                    )
                _lint_action_args(step_obj.get("args", {}), f"{ap}.args", errors)

    return errors


def assert_valid_playbook(playbook: dict[str, Any], *, require_frozen: bool = False) -> dict[str, Any]:
    errors = validate_playbook(playbook, require_frozen=require_frozen)
    if errors:
        raise PlaybookValidationError(errors)
    return playbook


def compute_playbook_sha256(playbook: dict[str, Any]) -> str:
    canonical = json.dumps(playbook, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def validate_patch_payload(patch: dict[str, Any]) -> list[ValidationErrorItem]:
    """在合入前先独立审查 System 3 输出的校准补丁（拦截硬编码坐标与超界标量）。"""
    errors: list[ValidationErrorItem] = []
    if not isinstance(patch, dict):
        return [ValidationErrorItem("PATCH_INVALID", "$", "补丁必须为 JSON object")]

    def _walk(obj: Any, path: str) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                kp = f"{path}.{k}"
                if str(k) in FORBIDDEN_OBJECT_SIZE_KEYS:
                    errors.append(
                        ValidationErrorItem(
                            "FORBIDDEN_OBJECT_SIZE_THRESHOLD",
                            kp,
                            f"补丁禁止硬编码物体尺寸/自定义空爪宽度字段 '{k}'",
                        )
                    )
                elif k in POSITIONAL_ARG_KEYS:
                    if _is_numeric_3vec(v) or (not isinstance(v, str) or v not in ALLOWED_3D_PLACEHOLDERS):
                        errors.append(
                            ValidationErrorItem(
                                "HARDCODED_WORLD_COORD",
                                kp,
                                f"补丁位置字段 '{k}' 禁止字面量坐标，仅允许 {sorted(ALLOWED_3D_PLACEHOLDERS)}，实际: {v}",
                            )
                        )
                elif k in QPOS_ARG_KEYS:
                    if _is_numeric_3vec(v) or _is_numeric_array(v, min_len=2):
                        errors.append(
                            ValidationErrorItem(
                                "HARDCODED_JOINT_ARRAY",
                                kp,
                                f"补丁关节字段 '{k}' 禁止字面量关节数组，仅允许 {sorted(ALLOWED_QPOS_PLACEHOLDERS)}",
                            )
                        )
                    elif not isinstance(v, str) or v not in ALLOWED_QPOS_PLACEHOLDERS:
                        errors.append(
                            ValidationErrorItem(
                                "INVALID_PLACEHOLDER",
                                kp,
                                f"补丁关节字段 '{k}' 非法占位符 '{v}'，仅允许 {sorted(ALLOWED_QPOS_PLACEHOLDERS)}",
                            )
                        )
                elif k != "approach_rpy" and k not in ("reference_qpos_mean_14d", "reference_qpos_std_14d") and _is_numeric_3vec(v):
                    errors.append(
                        ValidationErrorItem("HARDCODED_WORLD_COORD", kp, f"补丁中检测到禁止的三维坐标字面量: {v}")
                    )
                elif k not in ("reference_qpos_mean_14d", "reference_qpos_std_14d") and _is_numeric_array(v, min_len=4):
                    errors.append(
                        ValidationErrorItem("HARDCODED_JOINT_ARRAY", kp, f"补丁中检测到禁止的字面量数值数组（长度 {len(v)}）")
                    )
                else:
                    _check_scalar_bound(k, v, kp, errors)
                    _walk(v, kp)
        elif isinstance(obj, list):
            for i, elem in enumerate(obj):
                _walk(elem, f"{path}[{i}]")

    _walk(patch, "$patch")
    return errors


def apply_and_validate_patch(
    base_playbook: dict[str, Any],
    patch: dict[str, Any],
    *,
    calib_seeds_sha256: str,
    next_generation: str,
    freeze: bool = False,
) -> dict[str, Any]:
    """安全应用通用规则补丁并执行全量 Schema + 防背答案 Linter 强校验。"""
    patch_errs = validate_patch_payload(patch)
    if patch_errs:
        raise PlaybookValidationError(patch_errs)

    updated = copy.deepcopy(base_playbook)

    # 1. 允许更新标量安全阈值
    if isinstance(patch.get("calibrated_thresholds"), dict):
        cur_th = dict(updated.get("calibrated_thresholds", {}))
        cur_th.update(patch["calibrated_thresholds"])
        updated["calibrated_thresholds"] = cur_th

    # 2. 按 stage_id 增量更新规则、谓词或偏移半径
    stage_map = {s["stage_id"]: s for s in updated.get("stages", []) if isinstance(s, dict) and "stage_id" in s}
    for spatch in patch.get("stage_patches", []):
        sid = spatch.get("stage_id")
        if sid not in stage_map:
            raise PlaybookValidationError(
                [ValidationErrorItem("PATCH_UNKNOWN_STAGE", "$.stage_patches", f"补丁引用未知 stage_id '{sid}'")]
            )
        st = stage_map[sid]
        if "workspace_center_offset_range_m" in spatch:
            st.setdefault("dp_basin_anchor", {})["workspace_center_offset_range_m"] = float(
                spatch["workspace_center_offset_range_m"]
            )
        if isinstance(spatch.get("add_predicates"), list):
            existing_pids = {p["pred_id"] for p in st.get("visual_predicates", [])}
            for p in spatch["add_predicates"]:
                if p.get("pred_id") not in existing_pids:
                    st.setdefault("visual_predicates", []).append(p)
                    existing_pids.add(p["pred_id"])
        if isinstance(spatch.get("upsert_rules"), list):
            rules_by_id = {r.get("rule_id"): i for i, r in enumerate(st.get("recovery_rules", []))}
            for new_rule in spatch["upsert_rules"]:
                rid = new_rule.get("rule_id")
                if rid in rules_by_id:
                    st["recovery_rules"][rules_by_id[rid]] = new_rule
                else:
                    st.setdefault("recovery_rules", []).append(new_rule)
            st["recovery_rules"].sort(key=lambda r: int(r.get("priority", 50)))

    updated["generation"] = str(next_generation)
    updated["calibrated_on_seeds_sha256"] = str(calib_seeds_sha256)
    updated["frozen"] = bool(freeze)

    return assert_valid_playbook(updated, require_frozen=freeze)
