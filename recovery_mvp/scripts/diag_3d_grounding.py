#!/usr/bin/env python3
"""Gate 0 离线体检：2D + 5×5 深度中位数反投影 3D 定位误差诊断（diag_3d_grounding.py）。

红线约束（mvp_spec_for_ai.md 2.1 & 3.4 节）：
1. 本脚本为 Guard 1 显式允许的离线诊断脚本，仅在独立校准图上核验反投影 3D 误差与相机坐标系约定；
2. 验收门禁：20 张校准图平均 3D 位置 L2 误差 < 0.025 m（2.5 cm），否则返回非零退出码阻止进入正式实验；
3. 支持 --use_vlm（端到端 Qwen2.5-VL-3B 2D 定位 + Depth 反投影）与 --oracle_2d_projection（仅校验深度与外参坐标系符号约定）。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from recovery_mvp.env_wrapper.clean_obs_wrapper import CleanObsWrapper
from recovery_mvp.env_wrapper.grounding_3d import (
    project_world_to_pixel_cv,
    unproject_2d_to_3d,
    unproject_bbox_to_3d,
    unproject_pixel_gl_to_world,
)
from recovery_mvp.vram_guard import GPUGuardError, enforce_gpu_preflight


def evaluate_grounding_samples(
    samples: Sequence[dict[str, Any]],
    *,
    max_allowed_error_m: float = 0.025,
) -> dict[str, Any]:
    """对离线样本列表（每项含 depth_head, K, E_cv, gt_xyz, pred_uv 或 pred_bbox, 可选 cam2world_gl）计算 3D 反投影误差。"""
    errors_m: list[float] = []
    gl_cv_diffs_m: list[float] = []
    failures: list[dict[str, Any]] = []

    for idx, item in enumerate(samples):
        gt_xyz = np.asarray(item["gt_xyz"], dtype=np.float64).reshape(3)
        K = np.asarray(item["cam_intrinsics_head"], dtype=np.float64)
        E_cv = np.asarray(item["cam_extrinsics_head"], dtype=np.float64)
        depth = item["depth_head"]
        table_z = item.get("table_z_hint")

        if item.get("pred_bbox") is not None:
            res = unproject_bbox_to_3d(
                item["pred_bbox"],
                depth,
                K,
                E_cv,
                coord_mode=item.get("coord_mode", "pixel"),
                table_z_hint=table_z,
            )
        else:
            res = unproject_2d_to_3d(
                item["pred_uv"],
                depth,
                K,
                E_cv,
                coord_mode=item.get("coord_mode", "pixel"),
                table_z_hint=table_z,
            )

        if not res.ok or res.xyz is None:
            failures.append({"sample_idx": idx, "error_code": res.error_code, "detail": res.detail})
            continue

        err = float(np.linalg.norm(res.xyz - gt_xyz))
        errors_m.append(err)

        if item.get("cam2world_gl") is not None and res.pixel_uv is not None and res.z_med_m is not None:
            xyz_gl = unproject_pixel_gl_to_world(
                res.pixel_uv[0], res.pixel_uv[1], res.z_med_m, K, item["cam2world_gl"]
            )
            gl_cv_diffs_m.append(float(np.linalg.norm(res.xyz - xyz_gl)))

    valid_n = len(errors_m)
    mean_err = float(np.mean(errors_m)) if errors_m else float("inf")
    median_err = float(np.median(errors_m)) if errors_m else float("inf")
    p95_err = float(np.percentile(errors_m, 95)) if errors_m else float("inf")
    max_err = float(np.max(errors_m)) if errors_m else float("inf")
    max_gl_cv_diff = float(np.max(gl_cv_diffs_m)) if gl_cv_diffs_m else 0.0

    passed = (valid_n == len(samples)) and (valid_n > 0) and (mean_err < float(max_allowed_error_m))
    return {
        "total_samples": len(samples),
        "valid_samples": valid_n,
        "failed_samples": failures,
        "mean_error_m": round(mean_err, 5) if np.isfinite(mean_err) else None,
        "median_error_m": round(median_err, 5) if np.isfinite(median_err) else None,
        "p95_error_m": round(p95_err, 5) if np.isfinite(p95_err) else None,
        "max_error_m": round(max_err, 5) if np.isfinite(max_err) else None,
        "max_cv_vs_gl_diff_m": round(max_gl_cv_diff, 6),
        "threshold_m": float(max_allowed_error_m),
        "passed": bool(passed),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="离线 20 张校准图 3D 深度反投影误差体检 (<2.5cm)")
    parser.add_argument("--task", type=str, default="handover_block")
    parser.add_argument("--robotwin_root", type=str, required=True)
    parser.add_argument("--env_mode", type=str, default="demo_randomized", choices=["demo_clean", "demo_randomized"])
    parser.add_argument("--num_images", type=int, default=20)
    parser.add_argument("--seed_start", type=int, default=0)
    parser.add_argument("--use_vlm", action="store_true", help="使用本地 Qwen2.5-VL-3B 做端到端 2D 定位；默认用 GT 投影点核验深度与外参符号")
    parser.add_argument("--vlm_model_path", type=str, default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--quantization", type=str, default="bnb_nf4", choices=["bnb_nf4", "awq_marlin"])
    parser.add_argument("--target_desc", type=str, default="target manipulation object")
    parser.add_argument("--max_error_m", type=float, default=0.025)
    parser.add_argument("--min_free_vram_gb", type=float, default=8.0)
    parser.add_argument("--out_json", type=str, default=None)
    args = parser.parse_args()

    try:
        enforce_gpu_preflight(min_free_vram_gb=args.min_free_vram_gb, allowed_gpu_ids=(0, 1))
    except GPUGuardError as exc:
        print(f"[GPU_GUARD_BLOCKED] {exc}", file=sys.stderr)
        return 2

    vlm = None
    if args.use_vlm:
        from recovery_mvp.system2.qwen3b_client import Qwen3BClient

        vlm = Qwen3BClient(model_id=args.vlm_model_path, quantization=args.quantization, lazy_load=False)

    env = CleanObsWrapper(robotwin_root=args.robotwin_root, task_name=args.task, env_mode=args.env_mode)
    hooks = env.get_privileged_eval_hooks()
    samples: list[dict[str, Any]] = []
    try:
        for i in range(int(args.num_images)):
            seed = int(args.seed_start) + i
            obs = env.reset(seed=seed)
            gt_objs = hooks.list_dynamic_objects_gt()
            if not gt_objs:
                continue
            gt_xyz = gt_objs[0]["pos_xyz"]
            if vlm is not None:
                g2d = vlm.locate_target_2d(obs["rgb_head"], target_description=args.target_desc)
                pred_uv = g2d.point_uv if g2d.ok else (-1.0, -1.0)
                pred_bbox = g2d.bbox_xyxy if g2d.ok else None
                cmode = g2d.coord_mode
            else:
                u, v, _ = project_world_to_pixel_cv(gt_xyz, obs["cam_intrinsics_head"], obs["cam_extrinsics_head"])
                pred_uv = (u, v)
                pred_bbox = None
                cmode = "pixel"

            samples.append(
                {
                    "seed": seed,
                    "depth_head": obs["depth_head"],
                    "cam_intrinsics_head": obs["cam_intrinsics_head"],
                    "cam_extrinsics_head": obs["cam_extrinsics_head"],
                    "gt_xyz": gt_xyz,
                    "pred_uv": pred_uv,
                    "pred_bbox": pred_bbox,
                    "coord_mode": cmode,
                    "table_z_hint": 0.74,
                }
            )
    finally:
        env.close()

    report = evaluate_grounding_samples(samples, max_allowed_error_m=args.max_error_m)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
