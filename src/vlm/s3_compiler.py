"""System 3：云端离线 Playbook 编译器（锁定 gemini-helium，严禁降级）。

严格红线：
1. 锁定模型来自 configs/ours_frozen_v2.yaml（gemini-helium），allow_model_fallback=False；
2. 遇 HTTP 429/500/502/503/504 或网络抖动，按指数退避重试（max_retries=5，2/4/8/16/32s）；
   重试耗尽立即抛出 HaltConditionError("S3_API_UNAVAILABLE")，严禁降级 flash-lite 或伪造 JSON；
3. 强制 response_mime_type = "application/json"，cvr_max_repair_rounds = 0（单次编译无多轮修复）；
4. 编译产物由本地真实写入 audit_meta，并严格通过 stage_predicate_playbook.schema.json 与语义交叉校验。
"""
from __future__ import annotations

import base64
import json
import os
import re
import time
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any, Callable

import requests
from PIL import Image

from ..audit import validate_against_schema
from ..config_loader import PROJECT_ROOT, HaltConditionError, resolve_project_path
from ..router.playbook_router import validate_playbook_semantics


def load_env_file(env_path: str | Path | None = None) -> dict[str, str]:
    """从项目根目录 .env 加载环境变量（不覆盖已存在的环境配置）。"""
    p = Path(env_path) if env_path is not None else (PROJECT_ROOT / ".env")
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
        raise ValueError(f"编译输出必须为 JSON object，实际得到: {type(obj)}")
    return obj


class GeminiLockedClient:
    """锁定单一模型的轻量 REST 客户端（支持 Gemini Developer API / Vertex Express / 反代）。"""

    def __init__(
        self,
        *,
        locked_model: str,
        max_retries: int = 5,
        initial_backoff_sec: float = 2.0,
        timeout_sec: int = 180,
        api_key: str | None = None,
        api_base: str | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        post_fn: Callable[..., Any] = requests.post,
    ) -> None:
        load_env_file()
        self.locked_model = locked_model.strip()
        if not self.locked_model:
            raise ValueError("locked_model 不可为空")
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
            raise HaltConditionError(
                "S3_API_CREDENTIALS_MISSING",
                "缺少 Gemini API 凭证：请在项目根目录 .env 或环境变量中设置 GEMINI_API_KEY / VERTEX_API_KEY",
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
    def _encode_png(image: Image.Image) -> dict[str, Any]:
        buf = BytesIO()
        image.convert("RGB").save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return {"inlineData": {"mimeType": "image/png", "data": b64}}

    def generate_json(
        self,
        prompt: str,
        init_image: Image.Image,
        *,
        temperature: float = 0.0,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """执行严格锁定模型的单次 JSON 编译，遇临时错误按 2/4/8/16/32s 指数退避重试。"""
        url, headers = self._build_url_and_headers()
        payload = {
            "contents": [
                {
                    "role": "user",
                    "parts": [self._encode_png(init_image), {"text": prompt}],
                }
            ],
            "generationConfig": {
                "temperature": temperature,
                "responseMimeType": "application/json",
            },
        }

        attempts = 0
        total_wall_ms = 0.0
        last_status: int | None = None
        last_error_text = ""

        for attempt in range(1, self.max_retries + 1):
            attempts = attempt
            t0 = time.perf_counter()
            try:
                resp = self._post(url, headers=headers, json=payload, timeout=self.timeout_sec)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                total_wall_ms += dt_ms
                last_status = int(resp.status_code)

                if resp.status_code == 200:
                    body = resp.json()
                    candidates = body.get("candidates") or []
                    if not candidates:
                        raise RuntimeError(f"Gemini 返回空 candidates: {str(body)[:400]}")
                    parts = candidates[0].get("content", {}).get("parts", [])
                    raw_text = "\n".join(p.get("text", "") for p in parts if "text" in p).strip()
                    parsed = _extract_json_object(raw_text)
                    meta = {
                        "compiled_by_model": self.locked_model,
                        "allow_model_fallback": False,
                        "compile_api_calls": attempts,
                        "compile_wall_ms": round(total_wall_ms, 2),
                        "cvr_repair_rounds": 0,
                        "compiled_at_utc": datetime.now(timezone.utc).isoformat(),
                        "usage_metadata": body.get("usageMetadata") or {},
                    }
                    return parsed, meta

                last_error_text = resp.text[:500]
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                    delay = self.initial_backoff_sec * (2 ** (attempt - 1))
                    self._sleep(delay)
                    continue
                break
            except Exception as exc:
                dt_ms = (time.perf_counter() - t0) * 1000.0
                total_wall_ms += dt_ms
                last_error_text = f"{type(exc).__name__}: {exc}"
                if attempt < self.max_retries:
                    delay = self.initial_backoff_sec * (2 ** (attempt - 1))
                    self._sleep(delay)
                    continue
                break

        raise HaltConditionError(
            "S3_API_UNAVAILABLE",
            f"锁定模型 '{self.locked_model}' 经 {attempts} 次指数退避重试仍失败（严禁降级或伪造 JSON）",
            {
                "locked_model": self.locked_model,
                "attempts": attempts,
                "last_http_status": last_status,
                "last_error": last_error_text,
                "total_wall_ms": round(total_wall_ms, 2),
            },
        )


class System3Compiler:
    """离线 Stage-Predicate Playbook 编译器（严格零物体硬编码、单次编译、强校验）。"""

    def __init__(
        self,
        frozen_cfg: dict[str, Any],
        *,
        project_root: Path = PROJECT_ROOT,
        client: Any | None = None,
    ) -> None:
        self.s3_cfg = frozen_cfg["system3_compiler"]
        if self.s3_cfg.get("allow_model_fallback") is not False:
            raise HaltConditionError("FROZEN_INVARIANT_VIOLATION", "allow_model_fallback 必须为 false")
        if int(self.s3_cfg.get("cvr_max_repair_rounds", -1)) != 0:
            raise HaltConditionError("FROZEN_INVARIANT_VIOLATION", "cvr_max_repair_rounds 必须为 0")

        self.project_root = project_root
        self.model = str(self.s3_cfg["model"])
        self.meta_prompt_path = resolve_project_path(self.s3_cfg["meta_prompt_path"], project_root)
        self.schema_path = resolve_project_path(self.s3_cfg["playbook_schema_path"], project_root)
        self.meta_prompt_template = self.meta_prompt_path.read_text(encoding="utf-8")
        self._client = client

    def _get_client(self) -> Any:
        if self._client is None:
            self._client = GeminiLockedClient(
                locked_model=self.model,
                max_retries=int(self.s3_cfg["max_retries"]),
                initial_backoff_sec=float(self.s3_cfg["initial_backoff_sec"]),
            )
        return self._client

    def compile_playbook(
        self,
        *,
        task_name: str,
        task_instruction: str,
        init_image: Image.Image,
        output_path: str | Path | None = None,
    ) -> dict[str, Any]:
        """离线单次编译任务 Playbook，强制落盘本地 audit_meta 并通过 JSON Schema + 语义校验。"""
        prompt = self.meta_prompt_template.replace("{task_instruction}", task_instruction)
        # 附加目标 JSON 关键结构提醒（直接引用只读 Schema，不注入任何任务专属物体词）
        schema_text = self.schema_path.read_text(encoding="utf-8")
        full_prompt = (
            f"{prompt}\n\n"
            f"Target task_name: \"{task_name}\"\n"
            f"Target schema_version: \"stage_predicate_playbook_v2.0\"\n"
            f"JSON Schema (must satisfy strictly with additionalProperties=false):\n{schema_text}"
        )

        client = self._get_client()
        playbook, audit_meta = client.generate_json(full_prompt, init_image)

        # 本地权威盖章（绝不轻信 LLM 自填的 audit_meta 或 task_name）
        playbook["schema_version"] = "stage_predicate_playbook_v2.0"
        playbook["task_name"] = task_name
        playbook["task_instruction"] = task_instruction
        playbook["audit_meta"] = audit_meta

        # 强 Schema 校验 + 语义不变量校验（任何不合规范立刻 HALT，禁止多轮 CVR 修复或私改）
        validate_against_schema(
            playbook,
            self.schema_path,
            halt_code="PLAYBOOK_SCHEMA_INVALID",
            project_root=self.project_root,
        )
        validate_playbook_semantics(playbook)

        if output_path is not None:
            out_p = resolve_project_path(output_path, self.project_root)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(playbook, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return playbook
