#!/usr/bin/env python3
"""云端 RTX 3090 / 4090 开机 10 秒自检脚本（deploy/preflight_check.py）。"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.audit import get_process_vram_mb
from src.config_loader import FROZEN_READONLY_FILES, load_frozen_config
from src.vlm.s3_compiler import load_env_file


def check(name: str, ok: bool, detail: str) -> bool:
    tag = "PASS" if ok else "FAIL"
    print(f"[{tag}] {name}: {detail}")
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description="RoboTwin 2.0 + Frozen Pack v2.0 开机自检")
    parser.add_argument("--robotwin-root", type=str, default=os.environ.get("ROBOTWIN_ROOT", "/root/autodl-tmp/RoboTwin"))
    parser.add_argument("--skip-robotwin", action="store_true")
    args = parser.parse_args()

    all_ok = True

    # 1. 只读冻结文件完整性
    missing_frozen = [f for f in FROZEN_READONLY_FILES if not (PROJECT_ROOT / f).is_file()]
    if missing_frozen:
        all_ok &= check("Frozen Pack", False, f"缺失冻结文件: {missing_frozen}")
    else:
        cfg = load_frozen_config()
        all_ok &= check(
            "Frozen Pack",
            True,
            f"tag={cfg['experiment_tag']}, s3={cfg['system3_compiler']['model']}, s2={cfg['system2_local_supervisor']['vlm_model']}",
        )

    # 2. PyTorch + CUDA + 24GB 显存提示
    try:
        import torch

        cuda_ok = torch.cuda.is_available()
        if cuda_ok:
            name = torch.cuda.get_device_name(0)
            total_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            detail = f"torch {torch.__version__}, GPU={name} ({total_gb:.1f} GB)"
            if total_gb < 22.0:
                detail += " [WARN: <24GB，仅适合本地轻测，正式共驻评测需 3090/4090 24GB]"
        else:
            detail = f"torch {torch.__version__}, CUDA unavailable"
        all_ok &= check("PyTorch/CUDA", cuda_ok, detail)
    except Exception as exc:
        all_ok &= check("PyTorch/CUDA", False, str(exc))

    # 3. 进程级 NVML 显存采集
    try:
        mb = get_process_vram_mb()
        all_ok &= check("NVML/VRAM Probe", True, f"current_process_vram={mb:.1f} MB")
    except Exception as exc:
        all_ok &= check("NVML/VRAM Probe", False, str(exc))

    # 4. SAPIEN + RoboTwin
    try:
        import sapien

        all_ok &= check("SAPIEN", True, f"version={getattr(sapien, '__version__', 'ok')}")
    except Exception as exc:
        all_ok &= check("SAPIEN", False, str(exc))

    if not args.skip_robotwin:
        rt = Path(args.robotwin_root)
        ok_rt = (rt / "envs" / "handover_block.py").is_file()
        all_ok &= check("RoboTwin Repo", ok_rt, f"{rt} (handover_block.py={'found' if ok_rt else 'missing'})")

    # 5. VLM + Schema + DP + Planner 依赖栈
    from importlib import metadata as importlib_metadata

    for pkg in ("transformers", "bitsandbytes", "jsonschema", "dill", "hydra", "mplib", "curobo"):
        try:
            mod = __import__(pkg)
            try:
                ver = importlib_metadata.version(pkg if pkg != "hydra" else "hydra-core")
            except Exception:
                ver = getattr(mod, "__version__", "installed")
            all_ok &= check(f"Pkg:{pkg}", True, str(ver))
        except Exception as exc:
            all_ok &= check(f"Pkg:{pkg}", False, str(exc))

    # 6. Gemini API Key (.env)
    load_env_file()
    has_key = bool(
        os.environ.get("GEMINI_API_KEY")
        or os.environ.get("GOOGLE_API_KEY")
        or os.environ.get("VERTEX_API_KEY")
        or os.environ.get("VERTEX_ACCESS_TOKEN")
    )
    check(
        "System-3 API Key",
        has_key,
        "已配置（可用于 Stage 2 离线编译）" if has_key else "未配置（请在项目根目录创建 .env，Stage 2 编译前必需）",
    )

    print("\n=== Preflight Summary:", "ALL READY" if all_ok else "NEEDS ATTENTION", "===")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
