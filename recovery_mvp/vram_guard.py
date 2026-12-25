"""共享服务器显存硬门控与峰值监控（Guard 5）。

强制规则：
1. 启动任何 GPU 任务前必须显式设置 CUDA_VISIBLE_DEVICES，且仅允许指定白名单卡号（server04: GPU 0 / 1）；
2. 启动前必须实时读取目标卡空闲显存（nvidia-smi / NVML），若空闲显存不足 min_free_vram_gb，立刻报错拒绝启动，严禁挤爆他人任务；
3. 全程记录进程真实峰值显存（torch.cuda.max_memory_allocated + nvidia-smi 进程显存），超过 16.0 GB 强制打印 [VRAM_WARNING]。
"""
from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONSTANTS_PATH = REPO_ROOT / "recovery_mvp" / "configs" / "constants.yaml"


class GPUGuardError(RuntimeError):
    """GPU 卡号违规或共享显卡空闲显存不足时抛出，强制阻止任务启动。"""

    def __init__(self, code: str, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message
        self.details = details or {}


@dataclass(frozen=True)
class GPUStatus:
    index: int
    name: str
    used_mb: float
    free_mb: float
    total_mb: float

    @property
    def free_gb(self) -> float:
        return self.free_mb / 1024.0

    @property
    def used_gb(self) -> float:
        return self.used_mb / 1024.0

    @property
    def total_gb(self) -> float:
        return self.total_mb / 1024.0


def load_gpu_guard_config(constants_path: str | Path = DEFAULT_CONSTANTS_PATH) -> dict[str, Any]:
    with Path(constants_path).open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return dict(data.get("gpu_guard", {}))


def query_gpus_nvidia_smi() -> list[GPUStatus]:
    """调用 nvidia-smi 查询所有物理卡的实时显存占用（MiB）。"""
    cmd = [
        "nvidia-smi",
        "--query-gpu=index,name,memory.used,memory.free,memory.total",
        "--format=csv,noheader,nounits",
    ]
    try:
        out = subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT, timeout=10)
    except Exception as exc:
        raise GPUGuardError("NVIDIA_SMI_FAILED", f"无法执行 nvidia-smi 检查共享显卡显存: {exc}") from exc

    statuses: list[GPUStatus] = []
    for raw_line in out.strip().splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            continue
        statuses.append(
            GPUStatus(
                index=int(parts[0]),
                name=parts[1],
                used_mb=float(parts[2]),
                free_mb=float(parts[3]),
                total_mb=float(parts[4]),
            )
        )
    if not statuses:
        raise GPUGuardError("NO_GPU_FOUND", "nvidia-smi 未返回任何 GPU 状态")
    return statuses


def parse_cuda_visible_devices(env_val: str | None) -> list[int]:
    if env_val is None or not env_val.strip():
        raise GPUGuardError(
            "CUDA_VISIBLE_DEVICES_UNSET",
            "必须显式设置 CUDA_VISIBLE_DEVICES（例如 CUDA_VISIBLE_DEVICES=0 或 1），严禁隐式占卡",
        )
    ids: list[int] = []
    for tok in env_val.split(","):
        tok = tok.strip()
        if not tok:
            continue
        try:
            ids.append(int(tok))
        except ValueError as exc:
            raise GPUGuardError(
                "CUDA_VISIBLE_DEVICES_INVALID",
                f"CUDA_VISIBLE_DEVICES 包含非法整数卡号: '{tok}'（原值 '{env_val}'）",
            ) from exc
    if not ids:
        raise GPUGuardError("CUDA_VISIBLE_DEVICES_EMPTY", "CUDA_VISIBLE_DEVICES 解析后为空")
    return ids


def enforce_gpu_preflight(
    *,
    min_free_vram_gb: float,
    allowed_gpu_ids: list[int] | tuple[int, ...] = (0, 1),
    require_single_gpu: bool = True,
    cuda_visible_devices: str | None = None,
    query_fn: Callable[[], list[GPUStatus]] = query_gpus_nvidia_smi,
) -> list[GPUStatus]:
    """任务启动前强制显存门控：校验卡号合规且空闲显存 >= min_free_vram_gb。"""
    env_val = os.environ.get("CUDA_VISIBLE_DEVICES") if cuda_visible_devices is None else cuda_visible_devices
    selected_ids = parse_cuda_visible_devices(env_val)

    allowed_set = set(int(i) for i in allowed_gpu_ids)
    forbidden = [i for i in selected_ids if i not in allowed_set]
    if forbidden:
        raise GPUGuardError(
            "GPU_ID_FORBIDDEN",
            f"禁止访问 GPU {forbidden}，服务器仅允许使用 {sorted(allowed_set)}",
            {"selected_ids": selected_ids, "allowed_gpu_ids": sorted(allowed_set)},
        )

    if require_single_gpu and len(selected_ids) != 1:
        raise GPUGuardError(
            "MULTI_GPU_FORBIDDEN",
            f"共享卡单进程策略要求仅指定 1 张卡，当前 CUDA_VISIBLE_DEVICES={selected_ids}",
            {"selected_ids": selected_ids},
        )

    all_gpus = {g.index: g for g in query_fn()}
    checked: list[GPUStatus] = []
    for gid in selected_ids:
        if gid not in all_gpus:
            raise GPUGuardError(
                "GPU_INDEX_NOT_FOUND",
                f"指定的 GPU {gid} 不在 nvidia-smi 列表中（可见: {sorted(all_gpus.keys())}）",
            )
        st = all_gpus[gid]
        if st.free_gb < float(min_free_vram_gb):
            raise GPUGuardError(
                "INSUFFICIENT_FREE_VRAM",
                (
                    f"GPU {gid} ({st.name}) 空闲显存不足: 当前空闲 {st.free_gb:.2f} GB "
                    f"（已用 {st.used_gb:.2f}/{st.total_gb:.2f} GB），"
                    f"低于任务最低安全要求 {min_free_vram_gb:.2f} GB，拒绝启动以避免挤 OOM 他人任务！"
                ),
                {
                    "gpu_index": gid,
                    "free_gb": round(st.free_gb, 3),
                    "used_gb": round(st.used_gb, 3),
                    "total_gb": round(st.total_gb, 3),
                    "required_free_gb": float(min_free_vram_gb),
                },
            )
        checked.append(st)
    return checked


def get_torch_peak_vram_gb() -> float:
    try:
        import torch

        if torch.cuda.is_available():
            return float(torch.cuda.max_memory_allocated()) / (1024.0 ** 3)
    except Exception:
        pass
    return 0.0


def get_process_nvml_vram_gb(pid: int | None = None) -> float:
    """查询当前进程在 nvidia-smi 中占用的真实显存（含 CUDA context / SAPIEN / Vulkan）。"""
    target_pid = os.getpid() if pid is None else int(pid)
    cmd = [
        "nvidia-smi",
        "--query-compute-apps=pid,used_gpu_memory",
        "--format=csv,noheader,nounits",
    ]
    try:
        out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL, timeout=10)
        total_mb = 0.0
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2 and parts[0].isdigit() and int(parts[0]) == target_pid:
                total_mb += float(parts[1])
        return total_mb / 1024.0
    except Exception:
        return 0.0


class VRAMMonitor:
    """运行期峰值显存监控器（超过 warning_gb 打印 [VRAM_WARNING]）。"""

    def __init__(self, *, warning_gb: float = 16.0, target_max_gb: float = 15.0) -> None:
        self.warning_gb = float(warning_gb)
        self.target_max_gb = float(target_max_gb)
        self.peak_gb: float = 0.0
        self.warned: bool = False

    def reset(self) -> None:
        self.peak_gb = 0.0
        self.warned = False
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass

    def sample(self, tag: str = "") -> float:
        cur_gb = max(get_torch_peak_vram_gb(), get_process_nvml_vram_gb())
        if cur_gb > self.peak_gb:
            self.peak_gb = cur_gb
        if self.peak_gb > self.warning_gb and not self.warned:
            self.warned = True
            print(
                f"[VRAM_WARNING] 峰值显存达到 {self.peak_gb:.2f} GB > {self.warning_gb:.1f} GB "
                f"(红线 <= {self.target_max_gb:.1f} GB, tag={tag})",
                file=sys.stderr,
            )
        return self.peak_gb
