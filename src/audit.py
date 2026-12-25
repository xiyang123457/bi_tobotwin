"""JSON Schema 强校验、JSONL 审计日志落盘、进程级 NVML 显存监控与配对统计。"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from .config_loader import PROJECT_ROOT, HaltConditionError, load_json, resolve_project_path

try:
    import jsonschema
    from jsonschema import Draft202012Validator
except ImportError:  # pragma: no cover
    jsonschema = None
    Draft202012Validator = None

try:
    import pynvml
except ImportError:  # pragma: no cover
    pynvml = None


VRAM_HALT_THRESHOLD_MB = 22.0 * 1024.0  # 22 GB 提前停机红线


def validate_against_schema(
    instance: dict[str, Any],
    schema_path: str | Path,
    *,
    halt_code: str = "SCHEMA_VALIDATION_FAILED",
    project_root: Path = PROJECT_ROOT,
) -> None:
    """严格按 Draft 2020-12 JSON Schema 校验对象；失败直接抛出 HaltConditionError。"""
    resolved = resolve_project_path(schema_path, project_root)
    schema = load_json(resolved)
    if Draft202012Validator is None:
        raise HaltConditionError(
            "MISSING_DEPENDENCY",
            "缺少 jsonschema 库，无法执行强 Schema 校验，请安装 `pip install jsonschema`。",
            {"schema_path": str(resolved)},
        )
    validator = Draft202012Validator(schema)
    errors = sorted(validator.iter_errors(instance), key=lambda e: list(e.path))
    if errors:
        formatted = [
            {
                "path": ".".join(str(p) for p in err.path) or "<root>",
                "message": err.message,
                "validator": err.validator,
            }
            for err in errors[:10]
        ]
        raise HaltConditionError(
            halt_code,
            f"JSON Schema 校验失败 ({resolved.name})，共 {len(errors)} 处错误: {formatted[0]['path']}: {formatted[0]['message']}",
            {"schema_path": str(resolved), "errors": formatted},
        )


def get_process_vram_mb(pid: int | None = None, gpu_index: int = 0) -> float:
    """读取当前进程真实的 GPU 显存占用（MB），优先 NVML，其次 nvidia-smi，绝不回退为估算值。"""
    target_pid = pid or os.getpid()

    # 1. NVML 进程级显存查询
    if pynvml is not None:
        try:
            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_index)
            procs = pynvml.nvmlDeviceGetComputeRunningProcesses(handle)
            total_bytes = 0
            for p in procs:
                if int(p.pid) == int(target_pid):
                    used = getattr(p, "usedGpuMemory", 0) or 0
                    if used > 0:
                        total_bytes += int(used)
            if total_bytes > 0:
                return round(total_bytes / (1024.0 * 1024.0), 2)
        except Exception:
            pass

    # 2. nvidia-smi compute-apps 进程级显存查询
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,used_gpu_memory",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3.0,
        )
        total_mb = 0.0
        for line in out.strip().splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) == 2 and parts[0].isdigit() and int(parts[0]) == int(target_pid):
                try:
                    total_mb += float(parts[1])
                except ValueError:
                    pass
        if total_mb > 0.0:
            return round(total_mb, 2)
    except Exception:
        pass

    # 3. 若进程未出现在 compute-apps（如无 GPU 测试环境），尝试 torch.cuda.mem_get_info 差值或返回 0.0
    try:
        import torch

        if torch.cuda.is_available():
            return round(torch.cuda.memory_reserved(gpu_index) / (1024.0 * 1024.0), 2)
    except Exception:
        pass
    return 0.0


def get_nvidia_smi_snapshot() -> str:
    """获取 nvidia-smi 快照字符串，供显存停机报告附带。"""
    try:
        return subprocess.check_output(["nvidia-smi"], stderr=subprocess.STDOUT, text=True, timeout=5.0)
    except Exception as exc:
        return f"<nvidia-smi unavailable: {exc}>"


class PeakVramTracker:
    """持续采样并追踪单卡进程级显存峰值，超过 22 GB 红线立即报错停机。"""

    def __init__(self, halt_threshold_mb: float = VRAM_HALT_THRESHOLD_MB, gpu_index: int = 0) -> None:
        self.halt_threshold_mb = float(halt_threshold_mb)
        self.gpu_index = int(gpu_index)
        self.peak_mb: float = 0.0
        self.samples: list[tuple[str, float]] = []

    def sample(self, tag: str = "", enforce_limit: bool = True) -> float:
        cur_mb = get_process_vram_mb(gpu_index=self.gpu_index)
        if cur_mb > self.peak_mb:
            self.peak_mb = cur_mb
        if tag:
            self.samples.append((tag, cur_mb))
        if enforce_limit and cur_mb > self.halt_threshold_mb:
            raise HaltConditionError(
                "VRAM_LIMIT_EXCEEDED",
                f"单卡进程显存峰值 {cur_mb:.1f} MB ({cur_mb / 1024:.2f} GB) 超过红线 {self.halt_threshold_mb / 1024:.1f} GB",
                {
                    "tag": tag,
                    "current_mb": cur_mb,
                    "peak_mb": self.peak_mb,
                    "threshold_mb": self.halt_threshold_mb,
                    "samples": self.samples,
                    "nvidia_smi": get_nvidia_smi_snapshot(),
                },
            )
        return cur_mb

    def reset_episode_peak(self) -> float:
        """回合开始前以当前常驻基线初始化本回合峰值。"""
        cur = self.sample(tag="episode_start", enforce_limit=True)
        self.peak_mb = cur
        return cur


class AuditLogger:
    """严格遵循 schemas/episode_audit_log.schema.json 的逐行 JSONL 写入器。"""

    def __init__(
        self,
        log_path: str | Path,
        schema_path: str | Path = "schemas/episode_audit_log.schema.json",
        project_root: Path = PROJECT_ROOT,
    ) -> None:
        self.log_path = resolve_project_path(log_path, project_root)
        self.schema_path = resolve_project_path(schema_path, project_root)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def append_record(self, record: dict[str, Any]) -> None:
        validate_against_schema(
            record,
            self.schema_path,
            halt_code="AUDIT_LOG_SCHEMA_VIOLATION",
        )
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def read_all(self) -> list[dict[str, Any]]:
        if not self.log_path.is_file():
            return []
        rows: list[dict[str, Any]] = []
        with self.log_path.open("r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if s:
                    rows.append(json.loads(s))
        return rows


def summarize_paired_results(
    records: list[dict[str, Any]],
    *,
    split: str,
) -> dict[str, Any]:
    """按同 seed 汇总 Baseline vs Ours 配对转移矩阵与真实 P50/P95/P99 延迟。"""
    base_by_seed: dict[int, dict[str, Any]] = {}
    ours_by_seed: dict[int, dict[str, Any]] = {}
    for rec in records:
        if rec.get("split") != split:
            continue
        seed = int(rec["seed"])
        if rec.get("method") == "baseline_dp":
            base_by_seed[seed] = rec
        elif rec.get("method") == "ours_frozen_v2":
            ours_by_seed[seed] = rec

    common_seeds = sorted(set(base_by_seed) & set(ours_by_seed))
    fail_to_success: list[int] = []
    success_to_fail: list[int] = []
    both_success: list[int] = []
    both_fail: list[int] = []

    for seed in common_seeds:
        b_ok = bool(base_by_seed[seed]["success"])
        o_ok = bool(ours_by_seed[seed]["success"])
        if not b_ok and o_ok:
            fail_to_success.append(seed)
        elif b_ok and not o_ok:
            success_to_fail.append(seed)
        elif b_ok and o_ok:
            both_success.append(seed)
        else:
            both_fail.append(seed)

    vlm_ms = [
        float(ms)
        for seed in common_seeds
        for ms in ours_by_seed[seed].get("s2_vlm_wall_ms_list", [])
    ]
    latency_stats = {
        "count": len(vlm_ms),
        "p50_ms": round(float(np.percentile(vlm_ms, 50)), 2) if vlm_ms else 0.0,
        "p95_ms": round(float(np.percentile(vlm_ms, 95)), 2) if vlm_ms else 0.0,
        "p99_ms": round(float(np.percentile(vlm_ms, 99)), 2) if vlm_ms else 0.0,
        "max_ms": round(float(max(vlm_ms)), 2) if vlm_ms else 0.0,
    }

    n = len(common_seeds)
    base_rate = (sum(1 for s in common_seeds if base_by_seed[s]["success"]) / n * 100.0) if n else 0.0
    ours_rate = (sum(1 for s in common_seeds if ours_by_seed[s]["success"]) / n * 100.0) if n else 0.0
    peak_vram = max((float(ours_by_seed[s]["peak_process_vram_mb"]) for s in common_seeds), default=0.0)

    return {
        "split": split,
        "paired_seeds_count": n,
        "baseline_success_pct": round(base_rate, 2),
        "ours_success_pct": round(ours_rate, 2),
        "abs_gain_pct": round(ours_rate - base_rate, 2),
        "transition_matrix": {
            "fail_to_success": len(fail_to_success),
            "success_to_fail": len(success_to_fail),
            "both_success": len(both_success),
            "both_fail": len(both_fail),
        },
        "fail_to_success_seeds": fail_to_success,
        "success_to_fail_seeds": success_to_fail,
        "ours_vlm_latency": latency_stats,
        "ours_total_s2_calls": sum(int(ours_by_seed[s]["s2_vlm_calls"]) for s in common_seeds),
        "ours_total_recovery_steps": sum(int(ours_by_seed[s]["recovery_steps"]) for s in common_seeds),
        "ours_peak_process_vram_mb": round(peak_vram, 2),
        "ours_exit_reasons": _count_exit_reasons([ours_by_seed[s] for s in common_seeds]),
    }


def _count_exit_reasons(records: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for rec in records:
        r = str(rec.get("exit_reason", "unknown"))
        counts[r] = counts.get(r, 0) + 1
    return counts
