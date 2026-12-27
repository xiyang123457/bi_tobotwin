#!/usr/bin/env python3
"""Gate 0 离线体检：2D + 5×5 深度中位数反投影 3D 定位误差诊断（diag_3d_grounding.py）。

红线约束（mvp_spec_for_ai.md 2.1 & 3.4 节）：
1. 本脚本为 Guard 1 显式允许的离线诊断脚本，仅在独立校准图上核验反投影 3D 误差与相机坐标系约定；
2. 验收门禁：20 张校准图平均 3D 位置 L2 误差 < 0.025 m（2.5 cm），否则返回非零退出码阻止进入正式实验；
3. 支持 --use_vlm（端到端 Qwen2.5-VL-3B 2D 定位 + Depth 反投影）与默认纯几何表面反投影校验（校验深度与内外参符号约定）。
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import re
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from recovery_mvp.env_wrapper.clean_obs_wrapper import CleanObsWrapper
from recovery_mvp.env_wrapper.grounding_3d import (
    estimate_table_z_from_depth,
    project_world_to_pixel_cv,
    unproject_2d_to_3d,
    unproject_bbox_to_3d,
    unproject_pixel_gl_to_world,
)
from recovery_mvp.vram_guard import GPUGuardError, enforce_gpu_preflight

_CLUTTER_NAME_RE = re.compile(r"^\d{3}_")
_IGNORED_BG_TOKENS = ("ground", "table", "wall", "desk", "floor", "room")


def _quat_wxyz_to_rotmat(quat_wxyz: np.ndarray) -> np.ndarray:
    q = np.asarray(quat_wxyz, dtype=np.float64).reshape(4)
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = q / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _pose_to_mat44(pose: Any) -> np.ndarray:
    if hasattr(pose, "to_transformation_matrix"):
        return np.asarray(pose.to_transformation_matrix(), dtype=np.float64).reshape(4, 4)
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = _quat_wxyz_to_rotmat(np.asarray(pose.q, dtype=np.float64))
    mat[:3, 3] = np.asarray(pose.p, dtype=np.float64).reshape(3)
    return mat


def _is_clutter_name(name: str) -> bool:
    return bool(_CLUTTER_NAME_RE.match((name or "").strip()))


def _collect_candidate_targets(env: CleanObsWrapper, hooks: Any) -> list[dict[str, Any]]:
    """收集场景中可供几何反投影校验的候选目标，区分任务核心对象与背景随机杂物。"""
    candidates_by_name: dict[str, dict[str, Any]] = {}
    ordered_names: list[str] = []

    raw_env = getattr(env, "_env", None)
    robot_links: set[str] = set()
    if raw_env is not None:
        robot = getattr(raw_env, "robot", None)
        if robot is not None:
            for attr in ("left_entity", "right_entity"):
                ent = getattr(robot, attr, None)
                if ent is not None:
                    robot_links.add(ent.get_name() or "")
                    for lk in ent.get_links():
                        robot_links.add(lk.get_name() or "")

        # 1) 优先收集任务类实例直接挂载的核心目标对象（如 box / target_box 等）
        for attr_name, val in vars(raw_env).items():
            if attr_name.startswith("_") or val is None:
                continue
            if not (hasattr(val, "get_pose") and hasattr(val, "get_name")):
                continue
            name = (val.get_name() or attr_name or "").strip()
            if not name or name in robot_links:
                continue
            if any(tok in name.lower() for tok in _IGNORED_BG_TOKENS):
                continue
            if _is_clutter_name(name):
                continue
            pose = val.get_pose()
            pos = np.asarray(pose.p, dtype=np.float64).reshape(3)
            quat = np.asarray(pose.q, dtype=np.float64).reshape(4)
            if name not in candidates_by_name:
                candidates_by_name[name] = {
                    "name": name,
                    "actor": val,
                    "pos_xyz": pos,
                    "quat_wxyz": quat,
                    "is_task_attr": True,
                    "is_core": True,
                }
                ordered_names.append(name)

    # 2) 合并 hooks.list_dynamic_objects_gt() 中的全部动态对象
    for item in hooks.list_dynamic_objects_gt():
        name = str(item["name"])
        if name in candidates_by_name:
            continue
        candidates_by_name[name] = {
            "name": name,
            "actor": item["actor"],
            "pos_xyz": np.asarray(item["pos_xyz"], dtype=np.float64).reshape(3),
            "quat_wxyz": np.asarray(item["quat_wxyz"], dtype=np.float64).reshape(4),
            "is_task_attr": False,
            "is_core": not _is_clutter_name(name),
        }
        ordered_names.append(name)

    out = [candidates_by_name[n] for n in ordered_names]
    # 优先级：任务显式核心属性 > 其他非杂物核心动态对象 > 随机杂物
    out.sort(key=lambda c: (0 if c["is_task_attr"] else (1 if c["is_core"] else 2), c["name"]))
    return out


def _resolve_visible_surface_reference(
    candidate: dict[str, Any],
    K: np.ndarray,
    E_cv: np.ndarray,
    *,
    img_w: int,
    img_h: int,
    margin_px: float = 4.0,
) -> dict[str, Any] | None:
    """仅利用物体自身几何碰撞盒与相机外参计算面向主相机且在有效视野内的表面参考点（零深度偷看）。"""
    actor = candidate["actor"]
    ent = getattr(actor, "actor", actor)
    T_wo = _pose_to_mat44(ent.get_pose()) if hasattr(ent, "get_pose") else np.eye(4, dtype=np.float64)
    if not hasattr(ent, "get_pose"):
        T_wo[:3, :3] = _quat_wxyz_to_rotmat(candidate["quat_wxyz"])
        T_wo[:3, 3] = candidate["pos_xyz"]

    T_cw = np.eye(4, dtype=np.float64)
    e_arr = np.asarray(E_cv, dtype=np.float64)
    if e_arr.shape == (4, 4):
        T_cw = e_arr
    else:
        T_cw[:3, :] = e_arr
    cam_pos_w = np.linalg.inv(T_cw)[:3, 3]

    # 查找 PhysxCollisionShapeBox，枚举 6 个面，选择面向相机且位于安全像素视野内的表面中心
    box_faces: list[tuple[int, float, np.ndarray, tuple[float, float], str]] = []
    if hasattr(ent, "get_components"):
        for comp in ent.get_components():
            if not hasattr(comp, "get_collision_shapes"):
                continue
            for shape in comp.get_collision_shapes():
                if not hasattr(shape, "get_half_size"):
                    continue
                hx, hy, hz = [float(x) for x in shape.get_half_size()]
                T_ls = _pose_to_mat44(shape.get_local_pose()) if hasattr(shape, "get_local_pose") else np.eye(4)
                T_ws = T_wo @ T_ls
                R_ws = T_ws[:3, :3]
                t_ws = T_ws[:3, 3]

                local_faces = [
                    (np.array([0.0, 0.0, hz]), np.array([0.0, 0.0, 1.0])),
                    (np.array([0.0, 0.0, -hz]), np.array([0.0, 0.0, -1.0])),
                    (np.array([hx, 0.0, 0.0]), np.array([1.0, 0.0, 0.0])),
                    (np.array([-hx, 0.0, 0.0]), np.array([-1.0, 0.0, 0.0])),
                    (np.array([0.0, hy, 0.0]), np.array([0.0, 1.0, 0.0])),
                    (np.array([0.0, -hy, 0.0]), np.array([0.0, -1.0, 0.0])),
                ]
                for p_loc, n_loc in local_faces:
                    p_w = R_ws @ p_loc + t_ws
                    n_w = R_ws @ n_loc
                    n_norm = float(np.linalg.norm(n_w))
                    if n_norm < 1e-9:
                        continue
                    n_w = n_w / n_norm
                    # 排除朝下底面
                    if n_w[2] < -0.5:
                        continue
                    v_to_cam = cam_pos_w - p_w
                    dist = float(np.linalg.norm(v_to_cam))
                    if dist < 1e-6:
                        continue
                    facing = float(np.dot(n_w, v_to_cam / dist))
                    # 要求面明确朝向相机，避免掠射角导致 5×5 补丁跨边缘
                    if facing <= 0.25:
                        continue
                    try:
                        u, v, z = project_world_to_pixel_cv(p_w, K, T_cw)
                    except ValueError:
                        continue
                    if z <= 0.05:
                        continue
                    if margin_px <= u <= (img_w - 1 - margin_px) and margin_px <= v <= (img_h - 1 - margin_px):
                        is_top = n_w[2] > 0.7
                        priority = 0 if is_top else 1
                        mode = "box_top_surface_center" if is_top else "box_visible_face_center"
                        box_faces.append((priority, -facing, p_w, (u, v), mode))

    if box_faces:
        box_faces.sort(key=lambda x: (x[0], x[1]))
        _, _, p_w, uv, mode = box_faces[0]
        return {"gt_xyz": p_w, "uv": uv, "ref_mode": mode}

    # 非 box 几何体回退到物体原点并校验是否在主相机有效视野内
    p_orig = np.asarray(candidate["pos_xyz"], dtype=np.float64).reshape(3)
    try:
        u, v, z = project_world_to_pixel_cv(p_orig, K, T_cw)
    except ValueError:
        return None
    if z > 0.05 and margin_px <= u <= (img_w - 1 - margin_px) and margin_px <= v <= (img_h - 1 - margin_px):
        return {"gt_xyz": p_orig, "uv": (u, v), "ref_mode": "actor_origin"}
    return None


def _select_target_and_reference(
    candidates: Sequence[dict[str, Any]],
    K: np.ndarray,
    E_cv: np.ndarray,
    *,
    img_w: int,
    img_h: int,
    target_name: str | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    if not candidates:
        return None, None
    if target_name is not None:
        matched = [c for c in candidates if c["name"] == target_name]
        if not matched:
            return None, None
        cand = matched[0]
        ref = _resolve_visible_surface_reference(cand, K, E_cv, img_w=img_w, img_h=img_h)
        return cand, ref

    # 默认优先选择在主相机视野内且具备清晰可见表面参考点的任务核心目标
    for cand in candidates:
        ref = _resolve_visible_surface_reference(cand, K, E_cv, img_w=img_w, img_h=img_h)
        if ref is not None:
            return cand, ref
    return candidates[0], None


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
    mean_rounded = round(mean_err, 5) if np.isfinite(mean_err) else None
    return {
        "total_samples": len(samples),
        "valid_samples": valid_n,
        "failed_samples": failures,
        "mean_error_m": mean_rounded,
        "surface_mean_error_m": mean_rounded,
        "median_error_m": round(median_err, 5) if np.isfinite(median_err) else None,
        "p95_error_m": round(p95_err, 5) if np.isfinite(p95_err) else None,
        "max_error_m": round(max_err, 5) if np.isfinite(max_err) else None,
        "max_cv_vs_gl_diff_m": round(max_gl_cv_diff, 6),
        "cv_gl_checked_samples": len(gl_cv_diffs_m),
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
    parser.add_argument("--target_name", type=str, default=None, help="可选指定校验目标 actor 名称（默认自动优先选中视野内任务核心对象）")
    parser.add_argument("--use_vlm", action="store_true", help="使用本地 Qwen2.5-VL-3B 做端到端 2D 定位；默认用可见表面几何参考点核验深度与外参符号")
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
    skipped_unstable_seeds: list[dict[str, Any]] = []
    selected_target_names: list[str] = []
    surface_reference_modes: list[str] = []
    target_n = int(args.num_images)
    max_scan = max(target_n * 5, 100)
    try:
        for offset in range(max_scan):
            if len(samples) >= target_n:
                break
            seed = int(args.seed_start) + offset
            try:
                obs = env.reset(seed=seed)
            except Exception as exc:
                if type(exc).__name__ == "UnStableError":
                    skipped_unstable_seeds.append({"seed": seed, "reason": str(exc)})
                    print(f"[diag_3d_grounding] skip unstable scene seed={seed}: {exc}", file=sys.stderr)
                    env.close()
                    continue
                raise

            candidates = _collect_candidate_targets(env, hooks)
            if not candidates:
                continue

            img_h, img_w = int(obs["depth_head"].shape[0]), int(obs["depth_head"].shape[1])
            chosen, surf_ref = _select_target_and_reference(
                candidates,
                obs["cam_intrinsics_head"],
                obs["cam_extrinsics_head"],
                img_w=img_w,
                img_h=img_h,
                target_name=args.target_name,
            )
            if chosen is None:
                continue

            cam2world_gl = None
            raw_env = getattr(env, "_env", None)
            if raw_env is not None and hasattr(raw_env, "get_obs"):
                raw_obs = raw_env.get_obs()
                hc = raw_obs.get("observation", {}).get("head_camera", {})
                if hc.get("cam2world_gl") is not None:
                    cam2world_gl = np.asarray(hc["cam2world_gl"], dtype=np.float64)

            if surf_ref is not None:
                gt_xyz = surf_ref["gt_xyz"]
                ref_uv = surf_ref["uv"]
                ref_mode = surf_ref["ref_mode"]
            else:
                gt_xyz = chosen["pos_xyz"]
                u_o, v_o, _ = project_world_to_pixel_cv(gt_xyz, obs["cam_intrinsics_head"], obs["cam_extrinsics_head"])
                ref_uv = (u_o, v_o)
                ref_mode = "actor_origin_oob"

            if vlm is not None:
                g2d = vlm.locate_target_2d(obs["rgb_head"], target_description=args.target_desc)
                pred_uv = g2d.point_uv if g2d.ok else (-1.0, -1.0)
                pred_bbox = g2d.bbox_xyxy if g2d.ok else None
                cmode = g2d.coord_mode
            else:
                pred_uv = ref_uv
                pred_bbox = None
                cmode = "pixel"

            table_z_est = estimate_table_z_from_depth(
                obs["depth_head"],
                obs["cam_intrinsics_head"],
                obs["cam_extrinsics_head"],
            )
            selected_target_names.append(str(chosen["name"]))
            surface_reference_modes.append(str(ref_mode))
            samples.append(
                {
                    "seed": seed,
                    "target_name": str(chosen["name"]),
                    "surface_ref_mode": str(ref_mode),
                    "depth_head": obs["depth_head"],
                    "cam_intrinsics_head": obs["cam_intrinsics_head"],
                    "cam_extrinsics_head": obs["cam_extrinsics_head"],
                    "cam2world_gl": cam2world_gl,
                    "gt_xyz": gt_xyz,
                    "pred_uv": pred_uv,
                    "pred_bbox": pred_bbox,
                    "coord_mode": cmode,
                    "table_z_hint": table_z_est,
                }
            )
    finally:
        env.close()

    report = evaluate_grounding_samples(samples, max_allowed_error_m=args.max_error_m)
    report["used_seeds"] = [int(s["seed"]) for s in samples]
    report["skipped_unstable_seeds"] = skipped_unstable_seeds
    report["selected_target_names"] = selected_target_names
    report["selected_target_counts"] = dict(Counter(selected_target_names))
    report["surface_reference_modes"] = dict(Counter(surface_reference_modes))
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
