"""只读冻结配置加载、SHA-256 校验与停机异常定义。"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]

FROZEN_READONLY_FILES = (
    "configs/ours_frozen_v2.yaml",
    "prompts/s3_compiler_meta_prompt.txt",
    "prompts/s2_probe_system_prompt.txt",
    "prompts/s2_probe_user_template.txt",
    "prompts/s2_overlay_legends.json",
    "schemas/stage_predicate_playbook.schema.json",
    "schemas/episode_audit_log.schema.json",
)


class HaltConditionError(RuntimeError):
    """触发规范 4.2 节停机红线时抛出，严禁静默捕获或绕过。"""

    def __init__(self, code: str, message: str, details: dict[str, Any] | None = None) -> None:
        self.code = code
        self.message = message
        self.details = details or {}
        super().__init__(f"[HALT:{code}] {message}")

    def to_report(self) -> dict[str, Any]:
        return {
            "status": "HALT_AND_ESCALATE",
            "code": self.code,
            "message": self.message,
            "details": self.details,
        }


def sha256_file(path: str | Path) -> str:
    """计算文件真实 SHA-256 十六进制摘要。"""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"无法计算 SHA-256，文件不存在: {p}")
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_project_path(rel_or_abs: str | Path, project_root: Path = PROJECT_ROOT) -> Path:
    p = Path(rel_or_abs)
    return p if p.is_absolute() else (project_root / p)


def load_yaml(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"YAML 文件不存在: {p}")
    with p.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"YAML 根节点必须为 dict: {p}")
    return data


def load_json(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"JSON 文件不存在: {p}")
    with p.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"JSON 根节点必须为 object: {p}")
    return data


def load_frozen_config(
    config_path: str | Path = "configs/ours_frozen_v2.yaml",
    project_root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """加载只读冻结配置并校验关键红线不变量。"""
    cfg_path = resolve_project_path(config_path, project_root)
    cfg = load_yaml(cfg_path)
    verify_frozen_invariants(cfg)
    return cfg


def verify_frozen_invariants(cfg: dict[str, Any]) -> None:
    """运行时断言冻结配置未被篡改，确保符合全部硬性红线。"""
    s3 = cfg.get("system3_compiler", {})
    if s3.get("allow_model_fallback") is not False:
        raise HaltConditionError("FROZEN_INVARIANT_VIOLATION", "allow_model_fallback 必须锁定为 false")
    if s3.get("allow_freeform_python_codegen") is not False:
        raise HaltConditionError("FROZEN_INVARIANT_VIOLATION", "allow_freeform_python_codegen 必须为 false")
    if int(s3.get("cvr_max_repair_rounds", -1)) != 0:
        raise HaltConditionError("FROZEN_INVARIANT_VIOLATION", "cvr_max_repair_rounds 必须锁定为 0")

    s2 = cfg.get("system2_local_supervisor", {})
    if s2.get("inference_mode") != "single_forward_constrained_logits":
        raise HaltConditionError(
            "FROZEN_INVARIANT_VIOLATION",
            "System 2 必须使用 single_forward_constrained_logits（严禁 model.generate）",
        )
    if int(s2.get("processor_min_pixels", 0)) != 336 * 196 or int(s2.get("processor_max_pixels", 0)) != 336 * 196:
        raise HaltConditionError(
            "FROZEN_INVARIANT_VIOLATION",
            "System 2 AutoProcessor 必须锁死 min_pixels = max_pixels = 65856 (336x196)",
        )

    vp = cfg.get("vision_partitioning", {})
    if vp.get("camera") != "head_camera" or vp.get("multi_view_concat") is not False:
        raise HaltConditionError(
            "FROZEN_INVARIANT_VIOLATION",
            "视觉前端必须锁定单主视角 head_camera 且禁止多视角拼接",
        )
    if list(vp.get("resolution", [])) != [336, 196]:
        raise HaltConditionError("FROZEN_INVARIANT_VIOLATION", "视觉分辨率必须锁定为 [336, 196]")

    s1 = cfg.get("system1_executor", {})
    if s1.get("freeze_weights") is not True or s1.get("shared_weights_with_baseline") is not True:
        raise HaltConditionError("FROZEN_INVARIANT_VIOLATION", "System 1 DP 权重必须冻结且与 Baseline 共享")

    guard = cfg.get("eval_guardrails", {})
    if guard.get("shared_episode_budget") is not True:
        raise HaltConditionError("FROZEN_INVARIANT_VIOLATION", "必须启用 shared_episode_budget")


def load_calibration(
    calib_path: str | Path = "configs/arm_workspace_calibration.yaml",
    project_root: Path = PROJECT_ROOT,
    require_filled: bool = True,
) -> dict[str, Any]:
    """加载机械臂/工作区/相机/DP 标定文件，必要时强制校验所有字段已实测填充。"""
    p = resolve_project_path(calib_path, project_root)
    calib = load_yaml(p)
    if require_filled:
        if calib.get("calibration_status") == "TEMPLATE_UNFILLED":
            raise HaltConditionError(
                "CALIBRATION_UNFILLED",
                f"标定文件仍为未填充模板，请先执行 Stage 0 标定探针: {p}",
            )
        missing = _find_null_fields(calib)
        if missing:
            raise HaltConditionError(
                "CALIBRATION_INCOMPLETE",
                f"标定文件存在未填充的 null 字段: {missing}",
                {"missing_fields": missing, "path": str(p)},
            )
    return calib


def _find_null_fields(obj: Any, prefix: str = "") -> list[str]:
    missing: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            full = f"{prefix}.{k}" if prefix else str(k)
            if v is None:
                missing.append(full)
            elif isinstance(v, (dict, list)):
                missing.extend(_find_null_fields(v, full))
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            if item is None:
                missing.append(f"{prefix}[{i}]")
    return missing


def load_seeds_manifest(
    manifest_path: str | Path = "configs/eval_seeds_manifest.json",
    project_root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    return load_json(resolve_project_path(manifest_path, project_root))
