"""System 3 云端离线策略接地编译器与校准器（compiler_neon.py）。

严格锁定 mvp_spec_for_ai.md：
1. 锁定模型：Gemini 4 Neon (Medium)（allow_model_fallback=False，默认 thinkingLevel="MEDIUM"）；
   兼容读取环境变量 / .env：GEMINI_API_KEY / GOOGLE_API_KEY / GEMINI_API_BASE /
   VERTEX_API_KEY / GEMINI_USE_VERTEX=1 / VERTEX_PROJECT / VERTEX_LOCATION / VERTEX_ACCESS_TOKEN；
2. 初始编译（Gen 0）：结合任务指令 + 初始图 + 底座 DP 训练集合法关键帧统计（dp_basin_anchor），
   输出通过 patch_validator 强校验的参数化 Playbook；
3. 失败校准（Gen 0 -> Gen K）：仅接收来自 *_calib.json 的失败多帧切片与日志，生成通用规则级 Diff 补丁，
   强制经由 patch_validator 拦截任何硬编码三维坐标，验证通过后升级 generation 并支持冻结只读。
"""
from __future__ import annotations

import base64
import json
import os
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import requests
from PIL import Image

from .demo_keyframe_extractor import DemoKeyframeBundle
from .patch_validator import (
    ALLOWED_3D_PLACEHOLDERS,
    ALLOWED_PRIMITIVES_AND_ABORT,
    ALLOWED_QPOS_PLACEHOLDERS,
    apply_and_validate_patch,
    assert_valid_playbook,
    compute_playbook_sha256,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def load_env_file(env_path: str | Path | None = None) -> dict[str, str]:
    """从项目根目录 .env 加载环境变量（不覆盖已存在的环境变量，绝不打印凭证）。"""
    p = Path(env_path) if env_path is not None else (REPO_ROOT / ".env")
    loaded: dict[str, str] = {}
    if not p.is_file():
        return loaded
    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v
            loaded[k] = v
    return loaded


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        s, e = text.find("{"), text.rfind("}")
        if s != -1 and e > s:
            obj = json.loads(text[s : e + 1])
        else:
            raise
    if not isinstance(obj, dict):
        raise ValueError(f"System 3 输出必须为 JSON object，实际得到 {type(obj)}")
    return obj


def _to_pil_rgb(img: np.ndarray | Image.Image) -> Image.Image:
    if isinstance(img, Image.Image):
        return img.convert("RGB")
    return Image.fromarray(np.asarray(img, dtype=np.uint8), mode="RGB")


@dataclass
class FailureSlice:
    seed: int
    stage_id: str
    anomaly_type: str
    exit_reason: str
    step_idx: int
    frames_rgb: list[np.ndarray | Image.Image]
    summary_text: str


class GeminiNeonClient:
    """锁定 Gemini 4 Neon (Medium) 的 REST 客户端（支持 Developer API / Vertex AI / 反代）。"""

    def __init__(
        self,
        *,
        locked_model: str | None = None,
        thinking_level: str = "MEDIUM",
        allow_model_fallback: bool = False,
        max_retries: int = 5,
        initial_backoff_sec: float = 2.0,
        timeout_sec: int = 180,
        api_key: str | None = None,
        api_base: str | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        post_fn: Callable[..., Any] = requests.post,
    ) -> None:
        if allow_model_fallback:
            raise ValueError("规范锁死 allow_model_fallback 必须为 False，严禁模型降级")
        load_env_file()

        self.locked_model = (
            locked_model or os.environ.get("GEMINI_MODEL_ID") or "gemini-4-neon"
        ).strip()
        self.thinking_level = (os.environ.get("GEMINI_THINKING_LEVEL") or thinking_level).strip().upper()
        self.max_retries = max(1, int(max_retries))
        self.initial_backoff_sec = float(initial_backoff_sec)
        self.timeout_sec = int(timeout_sec)
        self._sleep = sleep_fn
        self._post = post_fn

        self.vertex_project = (
            os.environ.get("VERTEX_PROJECT") or os.environ.get("GOOGLE_CLOUD_PROJECT") or ""
        ).strip()
        self.vertex_location = (
            os.environ.get("VERTEX_LOCATION") or os.environ.get("GOOGLE_CLOUD_LOCATION") or "global"
        ).strip()
        self.vertex_access_token = (os.environ.get("VERTEX_ACCESS_TOKEN") or "").strip()
        vertex_api_key = (os.environ.get("VERTEX_API_KEY") or "").strip()

        env_use_vertex = os.environ.get("GEMINI_USE_VERTEX", "").strip().lower() in ("1", "true", "yes")
        self.use_vertex = env_use_vertex or bool(vertex_api_key) or bool(self.vertex_project)

        self.api_key = (
            api_key
            or vertex_api_key
            or os.environ.get("GEMINI_API_KEY")
            or os.environ.get("GOOGLE_API_KEY")
            or ""
        ).strip()
        self.api_base = (api_base or os.environ.get("GEMINI_API_BASE") or "").strip().rstrip("/")

        if not self.api_key and not self.vertex_access_token:
            raise RuntimeError(
                "S3_API_CREDENTIALS_MISSING: 请在环境变量或 .env 中配置 GEMINI_API_KEY / VERTEX_API_KEY"
            )

    def _build_url_and_headers(self) -> tuple[str, dict[str, str]]:
        headers = {"Content-Type": "application/json"}
        if self.use_vertex:
            if self.api_base:
                base = self.api_base
            elif self.vertex_project:
                host = (
                    "https://aiplatform.googleapis.com"
                    if self.vertex_location == "global"
                    else f"https://{self.vertex_location}-aiplatform.googleapis.com"
                )
                base = f"{host}/v1/projects/{self.vertex_project}/locations/{self.vertex_location}/publishers/google/models"
            else:
                base = "https://aiplatform.googleapis.com/v1/publishers/google/models"
            url = f"{base}/{self.locked_model}:generateContent"
            if self.vertex_access_token:
                headers["Authorization"] = f"Bearer {self.vertex_access_token}"
            else:
                url = f"{url}?key={self.api_key}"
            return url, headers

        base = self.api_base or "https://generativelanguage.googleapis.com/v1beta"
        url = f"{base}/models/{self.locked_model}:generateContent"
        headers["x-goog-api-key"] = self.api_key
        return url, headers

    @staticmethod
    def _encode_png(image: np.ndarray | Image.Image) -> dict[str, Any]:
        buf = BytesIO()
        _to_pil_rgb(image).save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return {"inlineData": {"mimeType": "image/png", "data": b64}}

    def generate_json(
        self,
        prompt: str,
        images: Sequence[np.ndarray | Image.Image],
        *,
        temperature: float = 0.0,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        url, headers = self._build_url_and_headers()
        parts: list[dict[str, Any]] = [self._encode_png(img) for img in images]
        parts.append({"text": prompt})
        gen_cfg: dict[str, Any] = {
            "temperature": float(temperature),
            "responseMimeType": "application/json",
        }
        if self.thinking_level:
            gen_cfg["thinkingConfig"] = {"thinkingLevel": self.thinking_level}

        payload = {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": gen_cfg,
        }

        last_status: int | None = None
        last_err = ""
        total_ms = 0.0
        for attempt in range(1, self.max_retries + 1):
            t0 = time.perf_counter()
            try:
                resp = self._post(url, headers=headers, json=payload, timeout=self.timeout_sec)
                total_ms += (time.perf_counter() - t0) * 1000.0
                last_status = int(resp.status_code)
                if resp.status_code == 200:
                    body = resp.json()
                    cands = body.get("candidates") or []
                    if not cands:
                        raise RuntimeError(f"Gemini 返回空 candidates: {str(body)[:300]}")
                    out_parts = cands[0].get("content", {}).get("parts", [])
                    raw_text = "\n".join(p.get("text", "") for p in out_parts if "text" in p).strip()
                    parsed = _extract_json_object(raw_text)
                    meta = {
                        "compiler_model": self.locked_model,
                        "thinking_level": self.thinking_level,
                        "allow_model_fallback": False,
                        "api_calls": attempt,
                        "wall_ms": round(total_ms, 2),
                        "compiled_at_utc": datetime.now(timezone.utc).isoformat(),
                        "usage_metadata": body.get("usageMetadata") or {},
                    }
                    return parsed, meta

                last_err = resp.text[:500]
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                    self._sleep(self.initial_backoff_sec * (2 ** (attempt - 1)))
                    continue
                break
            except Exception as exc:
                total_ms += (time.perf_counter() - t0) * 1000.0
                last_err = f"{type(exc).__name__}: {exc}"
                if attempt < self.max_retries:
                    self._sleep(self.initial_backoff_sec * (2 ** (attempt - 1)))
                    continue
                break

        raise RuntimeError(
            f"S3_API_UNAVAILABLE: 模型 {self.locked_model} 经 {self.max_retries} 次退避重试仍失败 "
            f"(status={last_status}, error={last_err})"
        )


def _build_gen0_prompt(
    *,
    task_name: str,
    task_instruction: str,
    keyframe_meta: dict[str, Any],
) -> str:
    return (
        "You are System 3, an offline policy-grounded recovery compiler for a 100% frozen dual-arm Diffusion Policy "
        "on an Aloha-AgileX 14D robot.\n"
        f"Task name: {task_name}\n"
        f"Task instruction: {task_instruction}\n"
        "RECOVERY PHILOSOPHY — RESET-TO-BASIN (CRITICAL):\n"
        "- The goal of recovery is to safely return displaced/stalled objects and arms back into the frozen base policy's "
        "familiar Basin of Attraction so the frozen base policy autonomously completes fine grasping and manipulation.\n"
        "- Prefer combining: release_and_retreat (ONLY when NOT holding an object, or on the non-holding arm) + "
        "yield_to_safe (clear non-active arm) + push_to_region (nudge drifted object back to $stage_basin_center) + "
        "align_to_pose with target_qpos='$stage_anchor_qpos' (joint-space reset to the stage's familiar demo posture) "
        "or target_xyz='$stage_basin_center' with pre_offset_z.\n"
        "- Avoid rigid top-down grasp_target unless strictly necessary and safe from toppling, as rigid top-down poses "
        "often leave the arm outside the frozen policy's trajectory manifold.\n"
        "- In later stages where an arm is already holding the object, NEVER open the holding gripper prematurely; "
        "retreat only the non-holding arm or align via target_qpos='$stage_anchor_qpos'.\n"
        "HARD CONSTRAINTS (STRICTLY VALIDATED BY LINTER — VIOLATION WILL FAIL COMPILATION):\n"
        f"1. ONLY use exact primitive names: {sorted(ALLOWED_PRIMITIVES_AND_ABORT)}.\n"
        f"2. NEVER output literal 3D world coordinates like [0.1, 0.0, 0.8] or literal joint arrays; "
        f"ONLY use symbolic 3D placeholders {sorted(ALLOWED_3D_PLACEHOLDERS)} and joint placeholder {sorted(ALLOWED_QPOS_PLACEHOLDERS)}.\n"
        "3. Every recovery rule MUST set handoff_mode to 'inpainting'.\n"
        "4. Use exact key 'action_sequence' for the non-empty list of primitive steps in each rule.\n"
        "5. dp_basin_anchor.workspace_center_offset_range_m MUST be a SINGLE float scalar in [0.08, 0.25] (e.g., 0.14), NEVER a list like [0.08, 0.25].\n"
        "6. visual_predicates[] items MUST follow Schema v1.2 modality routing:\n"
        "   - Required keys: pred_id (non-empty string), check_type ('proprio_only' | 'veto_then_vlm' | 'vlm_only').\n"
        "   - For grasping / contact / holding predicates, you MUST set check_type='veto_then_vlm', "
        "camera='left_wrist' or 'right_wrist' (or 'head_camera' with roi_mode='fk_ee_crop'), "
        "and include physical_veto={'arm': 'left'|'right', 'require_non_empty_gripper': true, 'max_ee_to_obj_dist_m': 0.12} "
        "(max_ee_to_obj_dist_m MUST be a float in [0.10, 0.20] or null; NEVER output object size or min_object_width_m!).\n"
        "   - For pure robot state checks (e.g. gripper open / empty), use check_type='proprio_only' with "
        "proprio_cond={'arm': 'left'|'right', 'condition': 'gripper_open'|'gripper_closed_empty'|'steady_holding'|'not_holding'} (question_yn optional).\n"
        "   - For macro visual semantics (toppled, misaligned, stacked off-center, blocked), use check_type='vlm_only' with "
        "camera='head_camera' (or wrist), roi_mode='full' or 'fk_ee_crop', question_yn (non-empty Yes/No question), yes_threshold in [0.10, 0.95].\n"
        "7. recovery_rules[] items MUST have: rule_id (string), priority (int, lower runs first), when (object), action_sequence (non-empty list), handoff_mode ('inpainting').\n"
        '   - when.anomaly_types (optional list): subset of ["stall", "oscillation", "empty_grasp", "slip", "dp_high_variance"].\n'
        "   - when.predicates (optional dict): map from declared pred_id (MUST exist in this stage's visual_predicates) to boolean true/false.\n"
        "   - when.geometry_cond (optional string): MUST strictly match 'dist_to_basin_center (>|>=|<|<=) <float>' (e.g., 'dist_to_basin_center > 0.14') or omit.\n"
        "   - when.retry_count_lt / when.retry_count_gte (optional int in [1, 3]).\n"
        "8. Exact primitive arg schemas (arm MUST be 'left' or 'right', or 'both' for joint-space align_to_pose; clearances/offsets/lift_z/retreat_dist_m MUST be single floats in [0.02, 0.15]):\n"
        '   - release_and_retreat: {"arm": "left"|"right", "retreat_dist_m": 0.06, "open_gripper": true|false}\n'
        '   - yield_to_safe: {"arm": "left"|"right"}\n'
        '   - align_to_pose (joint reset to basin anchor, PREFERRED): {"arm": "left"|"right"|"both", "target_qpos": "$stage_anchor_qpos"}\n'
        '   - align_to_pose (Cartesian pre-pose): {"arm": "left"|"right", "target_xyz": "$stage_basin_center"|"$obj_3d_xyz", "pre_offset_z": 0.08}\n'
        '   - push_to_region: {"arm": "left"|"right", "src_xyz": "$obj_3d_xyz", "dst_xyz": "$stage_basin_center", "clearance_z": 0.05}\n'
        '   - grasp_target (use sparingly): {"arm": "left"|"right", "target_xyz": "$obj_3d_xyz", "grasp_yaw": 0.0, "lift_z": 0.08}\n'
        '   - SAFE_ABORT: {"reason": "max_retry_exceeded"}\n'
        "9. Every stage MUST include a final SAFE_ABORT rule with priority=99, when={'retry_count_gte': 2}, "
        "action_sequence=[{'primitive': 'SAFE_ABORT', 'args': {'reason': 'max_retry_exceeded'}}], handoff_mode='inpainting'.\n\n"
        "Legitimate DP training demo keyframe statistics:\n"
        f"{json.dumps(keyframe_meta, ensure_ascii=False, indent=2)}\n\n"
        "Output STRICT JSON following this exact Schema v1.2 template:\n"
        "{\n"
        '  "schema_version": "1.2",\n'
        f'  "task_name": "{task_name}",\n'
        '  "generation": "gen_0",\n'
        '  "frozen": false,\n'
        '  "compiler_model": "gemini-4-neon",\n'
        '  "stages": [\n'
        "    {\n"
        '      "stage_id": "S1_example",\n'
        '      "description": "Concise stage description",\n'
        '      "target_object_description": "Target object description for 2D grounding",\n'
        '      "dp_basin_anchor": {\n'
        '        "source": "demo_keyframe_stats",\n'
        '        "active_arm": "left",\n'
        '        "workspace_center_offset_range_m": 0.14\n'
        "      },\n"
        '      "visual_predicates": [\n'
        "        {\n"
        '          "pred_id": "p_target_grasped",\n'
        '          "check_type": "veto_then_vlm",\n'
        '          "physical_veto": {\n'
        '            "arm": "left",\n'
        '            "require_non_empty_gripper": true,\n'
        '            "max_ee_to_obj_dist_m": 0.12\n'
        "          },\n"
        '          "camera": "left_wrist",\n'
        '          "roi_mode": "full",\n'
        '          "question_yn": "Is the target object visible between the gripper fingers?",\n'
        '          "yes_threshold": 0.60\n'
        "        }\n"
        "      ],\n"
        '      "recovery_rules": [\n'
        "        {\n"
        '          "rule_id": "r_recenter_to_basin",\n'
        '          "priority": 10,\n'
        '          "when": {\n'
        '            "anomaly_types": ["empty_grasp", "stall", "oscillation", "dp_high_variance"],\n'
        '            "predicates": {"p_target_grasped": false},\n'
        '            "geometry_cond": "dist_to_basin_center > 0.14",\n'
        '            "retry_count_lt": 2\n'
        "          },\n"
        '          "action_sequence": [\n'
        '            {"primitive": "release_and_retreat", "args": {"arm": "left", "retreat_dist_m": 0.06, "open_gripper": true}},\n'
        '            {"primitive": "yield_to_safe", "args": {"arm": "right"}},\n'
        '            {"primitive": "push_to_region", "args": {"arm": "left", "src_xyz": "$obj_3d_xyz", "dst_xyz": "$stage_basin_center", "clearance_z": 0.05}},\n'
        '            {"primitive": "align_to_pose", "args": {"arm": "left", "target_qpos": "$stage_anchor_qpos"}}\n'
        "          ],\n"
        '          "handoff_mode": "inpainting"\n'
        "        },\n"
        "        {\n"
        '          "rule_id": "r_max_retry_abort",\n'
        '          "priority": 99,\n'
        '          "when": {"retry_count_gte": 2},\n'
        '          "action_sequence": [\n'
        '            {"primitive": "SAFE_ABORT", "args": {"reason": "max_retry_exceeded"}}\n'
        "          ],\n"
        '          "handoff_mode": "inpainting"\n'
        "        }\n"
        "      ]\n"
        "    }\n"
        "  ]\n"
        "}"
    )


def _build_calibration_patch_prompt(
    *,
    base_playbook: dict[str, Any],
    failure_slices: Sequence[FailureSlice],
) -> str:
    summary_rows = [
        {
            "seed": fs.seed,
            "stage_id": fs.stage_id,
            "anomaly_type": fs.anomaly_type,
            "exit_reason": fs.exit_reason,
            "step_idx": fs.step_idx,
            "summary": fs.summary_text,
        }
        for fs in failure_slices
    ]
    return (
        "You are System 3 performing offline failure calibration on a strictly isolated calibration split.\n"
        "Inspect the failure multi-frame images and failure logs below, and output a GENERAL rule-level JSON patch.\n"
        "RECOVERY PHILOSOPHY — RESET-TO-BASIN (CRITICAL):\n"
        "- Prefer resetting displaced objects and stalled arms back into the frozen base policy's Basin of Attraction: "
        "release_and_retreat (only when not holding) + yield_to_safe + push_to_region (toward $stage_basin_center) + "
        "align_to_pose(target_qpos='$stage_anchor_qpos') or align_to_pose(target_xyz='$stage_basin_center', pre_offset_z=0.08), "
        "then hand control back smoothly to the frozen base policy. Use grasp_target sparingly.\n"
        "HARD ANTI-CHEAT & SCHEMA RULES (STRICTLY VALIDATED BY LINTER):\n"
        f"1. NEVER write literal 3D world coordinates like [0.12, -0.05, 0.78] or literal joint arrays! "
        f"ONLY use 3D placeholders {sorted(ALLOWED_3D_PLACEHOLDERS)} and joint placeholder {sorted(ALLOWED_QPOS_PLACEHOLDERS)}.\n"
        f"2. ONLY use exact primitives: {sorted(ALLOWED_PRIMITIVES_AND_ABORT)}.\n"
        "3. Tuned scalars MUST be SINGLE float/int scalars within general physical bounds (NEVER lists): "
        "empty_grasp_width_m in [0.005, 0.03], edge_safe_radius_m/workspace_center_offset_range_m in [0.08, 0.25], "
        "clearance_z/pre_offset_z/lift_z/retreat_dist_m in [0.02, 0.15], yes_threshold in [0.10, 0.95], retry_count_lt/gte in [1, 3].\n"
        "4. Each entry in stage_patches[] MUST reference an existing stage_id from Current Playbook.\n"
        "5. Each item in add_predicates[] MUST follow Schema v1.2: pred_id (non-empty string), "
        "check_type ('proprio_only' | 'veto_then_vlm' | 'vlm_only'), camera ('head_camera' | 'left_wrist' | 'right_wrist'), "
        "roi_mode ('full' | 'fk_ee_crop'), question_yn (required unless proprio_only), yes_threshold in [0.10, 0.95], "
        "and physical_veto={'arm': 'left'|'right', 'require_non_empty_gripper': true, 'max_ee_to_obj_dist_m': 0.12} "
        "whenever check_type=='veto_then_vlm' (NEVER output object size thresholds like min_object_width_m!).\n"
        "6. Each item in upsert_rules[] MUST have: rule_id (string), priority (int), when (object with optional "
        'anomaly_types subset of ["stall", "oscillation", "empty_grasp", "slip", "dp_high_variance"], predicates referencing declared pred_id, '
        "geometry_cond matching 'dist_to_basin_center (>|>=|<|<=) <float>', retry_count_lt/gte in [1, 3]), "
        "action_sequence (non-empty list of {'primitive': ..., 'args': ...}), handoff_mode ('inpainting').\n"
        "7. Exact primitive arg schemas (arm MUST be 'left' or 'right', or 'both' for joint-space align_to_pose):\n"
        '   - release_and_retreat: {"arm": "left"|"right", "retreat_dist_m": 0.06, "open_gripper": true|false}\n'
        '   - yield_to_safe: {"arm": "left"|"right"}\n'
        '   - align_to_pose (joint reset, PREFERRED): {"arm": "left"|"right"|"both", "target_qpos": "$stage_anchor_qpos"}\n'
        '   - align_to_pose (Cartesian pre-pose): {"arm": "left"|"right", "target_xyz": "$stage_basin_center"|"$obj_3d_xyz", "pre_offset_z": 0.08}\n'
        '   - push_to_region: {"arm": "left"|"right", "src_xyz": "$obj_3d_xyz", "dst_xyz": "$stage_basin_center", "clearance_z": 0.05}\n'
        '   - grasp_target (use sparingly): {"arm": "left"|"right", "target_xyz": "$obj_3d_xyz", "grasp_yaw": 0.0, "lift_z": 0.08}\n'
        '   - SAFE_ABORT: {"reason": "max_retry_exceeded"}\n\n'
        f"Current Playbook:\n{json.dumps(base_playbook, ensure_ascii=False, indent=2)}\n\n"
        f"Calibration Failure Logs:\n{json.dumps(summary_rows, ensure_ascii=False, indent=2)}\n\n"
        "Return STRICT JSON patch object following this exact schema:\n"
        "{\n"
        '  "rationale": "concise general failure attribution",\n'
        '  "calibrated_thresholds": {"empty_grasp_width_m": 0.008},\n'
        '  "stage_patches": [\n'
        "    {\n"
        '      "stage_id": "<existing_stage_id>",\n'
        '      "workspace_center_offset_range_m": 0.14,\n'
        '      "add_predicates": [\n'
        "        {\n"
        '          "pred_id": "p_new_check",\n'
        '          "camera": "head_camera",\n'
        '          "question_yn": "Yes/No visual check question?",\n'
        '          "yes_threshold": 0.60\n'
        "        }\n"
        "      ],\n"
        '      "upsert_rules": [\n'
        "        {\n"
        '          "rule_id": "r_patched_rule",\n'
        '          "priority": 15,\n'
        '          "when": {\n'
        '            "anomaly_types": ["empty_grasp", "stall"],\n'
        '            "predicates": {"p_new_check": false},\n'
        '            "retry_count_lt": 2\n'
        "          },\n"
        '          "action_sequence": [\n'
        '            {"primitive": "release_and_retreat", "args": {"arm": "left", "retreat_dist_m": 0.06, "open_gripper": true}},\n'
        '            {"primitive": "align_to_pose", "args": {"arm": "left", "target_qpos": "$stage_anchor_qpos"}}\n'
        "          ],\n"
        '          "handoff_mode": "inpainting"\n'
        "        }\n"
        "      ]\n"
        "    }\n"
        "  ]\n"
        "}"
    )


class System3Compiler:
    """System 3 离线策略接地编译器（Gen 0）与验证集失败校准器（Gen 0 -> Gen K）。"""

    def __init__(
        self,
        *,
        client: Any | None = None,
        compiler_model: str = "gemini-4-neon",
        thinking_level: str = "MEDIUM",
    ) -> None:
        self.compiler_model = compiler_model
        self.thinking_level = thinking_level
        self._client = client

    def _get_client(self) -> Any:
        if self._client is None:
            self._client = GeminiNeonClient(
                locked_model=self.compiler_model,
                thinking_level=self.thinking_level,
                allow_model_fallback=False,
            )
        return self._client

    def compile_gen0(
        self,
        *,
        task_name: str,
        task_instruction: str,
        init_rgb: np.ndarray | Image.Image,
        keyframe_bundle: DemoKeyframeBundle,
        output_path: str | Path | None = None,
    ) -> dict[str, Any]:
        """基于任务指令 + 初始图 + 底座 DP 合法训练关键帧编译 Gen 0 Playbook。"""
        kf_meta = keyframe_bundle.to_metadata_dict()
        prompt = _build_gen0_prompt(
            task_name=task_name,
            task_instruction=task_instruction,
            keyframe_meta=kf_meta,
        )
        images: list[np.ndarray | Image.Image] = [init_rgb]
        for kf in keyframe_bundle.keyframes:
            if kf.sample_rgb is not None:
                images.append(kf.sample_rgb)

        raw_pb, meta = self._get_client().generate_json(prompt, images, temperature=0.0)

        # 本地权威盖章 + 注入合法训练集关键帧统计（防止模型篡改 qpos 统计）
        raw_pb["schema_version"] = "1.2"
        raw_pb["task_name"] = task_name
        raw_pb["generation"] = "gen_0"
        raw_pb["frozen"] = False
        raw_pb["compiler_model"] = meta["compiler_model"]
        raw_pb["compile_audit"] = meta

        for idx, stage in enumerate(raw_pb.get("stages", [])):
            if idx < len(kf_meta["keyframes"]):
                kf_stats = kf_meta["keyframes"][idx]
                anchor = dict(stage.get("dp_basin_anchor") or {})
                anchor["source"] = "demo_keyframe_stats"
                anchor["keyframe_idx"] = kf_stats["keyframe_idx"]
                anchor["active_arm"] = kf_stats.get("active_arm", "left")
                anchor["reference_qpos_mean_14d"] = kf_stats["reference_qpos_mean_14d"]
                anchor["reference_qpos_std_14d"] = kf_stats["reference_qpos_std_14d"]
                if kf_stats.get("basin_center_xyz") is not None:
                    anchor["basin_center_xyz"] = kf_stats["basin_center_xyz"]
                anchor.setdefault("workspace_center_offset_range_m", kf_stats["workspace_center_offset_range_m"])
                stage["dp_basin_anchor"] = anchor

        validated = assert_valid_playbook(raw_pb, require_frozen=False)
        if output_path is not None:
            out_p = Path(output_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(validated, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return validated

    def calibrate_from_failures(
        self,
        *,
        base_playbook: dict[str, Any],
        failure_slices: Sequence[FailureSlice],
        calib_seeds_sha256: str,
        next_generation: str = "gen_1",
        freeze: bool = True,
        output_path: str | Path | None = None,
    ) -> dict[str, Any]:
        """仅基于校准集失败切片生成通用规则补丁，强校验后合入并固化只读版本。"""
        if not failure_slices:
            # 无失败样本时直接固化当前手册
            frozen_pb = dict(base_playbook)
            frozen_pb["generation"] = next_generation
            frozen_pb["calibrated_on_seeds_sha256"] = calib_seeds_sha256
            frozen_pb["frozen"] = bool(freeze)
            validated = assert_valid_playbook(frozen_pb, require_frozen=freeze)
        else:
            prompt = _build_calibration_patch_prompt(
                base_playbook=base_playbook,
                failure_slices=failure_slices,
            )
            images: list[np.ndarray | Image.Image] = []
            for fs in failure_slices[:6]:
                for fr in fs.frames_rgb[:2]:
                    images.append(fr)
            patch, meta = self._get_client().generate_json(prompt, images, temperature=0.0)
            validated = apply_and_validate_patch(
                base_playbook,
                patch,
                calib_seeds_sha256=calib_seeds_sha256,
                next_generation=next_generation,
                freeze=freeze,
            )
            validated.setdefault("calibration_history", []).append(
                {
                    "generation": next_generation,
                    "calib_seeds_sha256": calib_seeds_sha256,
                    "num_failure_slices": len(failure_slices),
                    "rationale": patch.get("rationale", ""),
                    "audit": meta,
                }
            )
            validated = assert_valid_playbook(validated, require_frozen=freeze)

        if output_path is not None:
            out_p = Path(output_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(validated, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            sha = compute_playbook_sha256(validated)
            out_p.with_suffix(out_p.suffix + ".sha256").write_text(f"{sha}  {out_p.name}\n", encoding="utf-8")
        return validated
