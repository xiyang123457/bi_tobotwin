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
            locked_model or os.environ.get("GEMINI_MODEL_ID") or "gemini-4-neon-medium"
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
        f"Allowed primitives (ONLY use these exact names): {sorted(ALLOWED_PRIMITIVES_AND_ABORT)}\n"
        f"Allowed 3D symbolic placeholders (NEVER output literal [x, y, z] coordinates!): {sorted(ALLOWED_3D_PLACEHOLDERS)}\n"
        "Allowed cameras: head_camera (default), left_wrist / right_wrist (ONLY for local grasp confirmation).\n"
        "Allowed scalar bounds: clearance_z/pre_offset_z/lift_z/retreat_dist_m in [0.02, 0.15], "
        "workspace_center_offset_range_m in [0.08, 0.25], retry_count_lt/gte in [1, 3], yes_threshold in [0.1, 0.95].\n"
        "Legitimate DP training demo keyframe statistics:\n"
        f"{json.dumps(keyframe_meta, ensure_ascii=False, indent=2)}\n\n"
        "Output STRICT JSON matching schema_version '1.0' with top-level keys:\n"
        "schema_version, task_name, generation ('gen_0'), frozen (false), compiler_model, stages[].\n"
        "Each stage MUST have: stage_id, description, target_object_description, dp_basin_anchor, "
        "visual_predicates[] (with pred_id, camera, question_yn, yes_threshold), "
        "recovery_rules[] (sorted by priority, each with rule_id, priority, when, action_sequence, handoff_mode='inpainting', "
        "including a final SAFE_ABORT rule when retry_count_gte >= 2)."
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
        "HARD ANTI-CHEAT RULES:\n"
        f"1. NEVER write literal 3D world coordinates like [0.12, -0.05, 0.78]! ONLY use placeholders: {sorted(ALLOWED_3D_PLACEHOLDERS)}.\n"
        f"2. ONLY use primitives: {sorted(ALLOWED_PRIMITIVES_AND_ABORT)}.\n"
        "3. Tuned scalars MUST stay within general physical bounds: empty_grasp_width_m in [0.005, 0.03], "
        "edge_safe_radius_m/workspace_center_offset_range_m in [0.08, 0.25], clearances in [0.02, 0.15], retry in [1, 3].\n\n"
        f"Current Playbook:\n{json.dumps(base_playbook, ensure_ascii=False, indent=2)}\n\n"
        f"Calibration Failure Logs:\n{json.dumps(summary_rows, ensure_ascii=False, indent=2)}\n\n"
        "Return STRICT JSON patch object with optional keys:\n"
        "{\n"
        '  "rationale": "concise general failure attribution",\n'
        '  "calibrated_thresholds": {"empty_grasp_width_m": 0.008},\n'
        '  "stage_patches": [\n'
        "    {\n"
        '      "stage_id": "...",\n'
        '      "workspace_center_offset_range_m": 0.14,\n'
        '      "add_predicates": [...],\n'
        '      "upsert_rules": [...]\n'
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
        compiler_model: str = "gemini-4-neon-medium",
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
        raw_pb["schema_version"] = "1.0"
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
