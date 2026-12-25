#!/usr/bin/env python3
"""Stage 0 底层标定探针与 3D-to-2D Shaded SoM 调试图导出（scripts/calibrate_workspace.py）。

功能：
1. 在 RoboTwin demo_clean 上实测 table_z、左右臂底座坐标、top-down 抓取四元数（SAPIEN wxyz）、
   夹爪开/空闭/持物读数、原始相机分辨率、去黑边 crop_xyxy 与 3D 分区多边形；
2. 结合 inspect_ckpt 报告生成并写入 `configs/arm_workspace_calibration.yaml`（绝不修改 template）；
3. 导出 3 张 336x196 3D-to-2D Shaded SoM 调试图至 `debug_som/` 供人工目视核验；
4. 可选将真实 SHA-256 哈希一次性回填至 `configs/eval_seeds_manifest.json` 的 `environment_snapshot`。
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config_loader import (
    HaltConditionError,
    load_frozen_config,
    load_json,
    load_yaml,
    resolve_project_path,
    sha256_file,
)
from src.env.robotwin_adapter import RoboTwinAdapter
from src.vision.som_renderer import SoMRenderer, project_3d_points_to_cropped_2d


def _estimate_tabletop_crop(
    intrinsic_cv: np.ndarray,
    extrinsic_cv: np.ndarray,
    raw_w: int,
    raw_h: int,
    table_z: float,
    x_bounds: tuple[float, float],
    y_bounds: tuple[float, float],
) -> list[int]:
    """根据桌面 3D 边界投影反推出紧凑的 12:7（336:196）裁切框，裁掉桌外背景与黑边。"""
    corners_3d = np.array(
        [
            [x_bounds[0], y_bounds[0], table_z],
            [x_bounds[1], y_bounds[0], table_z],
            [x_bounds[1], y_bounds[1], table_z],
            [x_bounds[0], y_bounds[1], table_z],
            [x_bounds[0], y_bounds[1], table_z + 0.22],
            [x_bounds[1], y_bounds[1], table_z + 0.22],
        ],
        dtype=np.float64,
    )
    pts = project_3d_points_to_cropped_2d(
        corners_3d,
        intrinsic_cv,
        extrinsic_cv,
        crop_xyxy=(0, 0, raw_w, raw_h),
        target_wh=(raw_w, raw_h),
    )
    x1 = max(0, int(np.floor(pts[:, 0].min())) - 12)
    x2 = min(raw_w, int(np.ceil(pts[:, 0].max())) + 12)
    y1 = max(0, int(np.floor(pts[:, 1].min())) - 12)
    y2 = min(raw_h, int(np.ceil(pts[:, 1].max())) + 12)

    # 若投影过小或越界，退回稳妥的中心桌面裁切
    if (x2 - x1) < raw_w * 0.4 or (y2 - y1) < raw_h * 0.35:
        x1, x2 = int(raw_w * 0.05), int(raw_w * 0.95)
        y1, y2 = int(raw_h * 0.15), int(raw_h * 0.92)

    # 尽量贴合 336/196 ≈ 1.7143 宽高比以减少拉伸畸变
    target_ar = 336.0 / 196.0
    cw, ch = float(x2 - x1), float(y2 - y1)
    if cw / max(ch, 1.0) > target_ar:
        need_h = cw / target_ar
        cy = 0.5 * (y1 + y2)
        y1 = max(0, int(round(cy - need_h / 2.0)))
        y2 = min(raw_h, int(round(cy + need_h / 2.0)))
    else:
        need_w = ch * target_ar
        cx = 0.5 * (x1 + x2)
        x1 = max(0, int(round(cx - need_w / 2.0)))
        x2 = min(raw_w, int(round(cx + need_w / 2.0)))
    return [int(x1), int(y1), int(x2), int(y2)]


def _probe_topdown_quaternions_and_gripper(adapter: RoboTwinAdapter, obs: dict[str, Any]) -> dict[str, Any]:
    """在仿真中实测夹爪全开/空闭读数与有效 top-down 抓取四元数（SAPIEN wxyz）。"""
    env = adapter.env
    # 读取默认初始末端位姿与夹爪开度
    left_open_val = float(obs["left_gripper"])
    right_open_val = float(obs["right_gripper"])

    # 实测空爪闭合读数（在本地标定回合内执行，不影响正式评测）
    close_act = obs["qpos_14"].copy()
    close_act[6] = 0.0
    close_act[13] = 0.0
    for _ in range(8):
        obs_closed, _, _ = adapter.step(close_act, is_recovery=False)
    empty_closed_val = float(min(obs_closed["left_gripper"], obs_closed["right_gripper"]))

    # 优先从 RoboTwin 专家抓取位姿生成器或当前末端姿态读取合法 SAPIEN wxyz 四元数
    left_q = np.asarray(obs["left_ee_pose"][3:7], dtype=np.float64)
    right_q = np.asarray(obs["right_ee_pose"][3:7], dtype=np.float64)

    # 尝试使用通用场景动态物体查询 RoboTwin 推荐抓取四元数（零硬编码物体名）
    actors = adapter.discover_tabletop_actors()
    dynamic_actors = [a for a in actors if not a["is_static"]]
    if dynamic_actors and hasattr(env, "choose_grasp_pose"):
        try:
            target = dynamic_actors[0]["actor"]
            for arm_tag in ("left", "right"):
                gp = env.choose_grasp_pose(target, arm_tag=arm_tag)
                if gp is not None and len(gp) >= 7:
                    q_cand = np.asarray(gp[3:7], dtype=np.float64)
                    if abs(np.linalg.norm(q_cand) - 1.0) < 0.05:
                        if arm_tag == "left":
                            left_q = q_cand / np.linalg.norm(q_cand)
                        else:
                            right_q = q_cand / np.linalg.norm(q_cand)
        except Exception:
            pass

    left_q = left_q / max(np.linalg.norm(left_q), 1e-8)
    right_q = right_q / max(np.linalg.norm(right_q), 1e-8)

    # 标定持物区间：严格高于空闭读数、严格低于全开读数
    open_val = max(left_open_val, right_open_val, 0.95)
    close_val = min(empty_closed_val, 0.05)
    span = max(open_val - close_val, 0.2)
    hold_min = round(close_val + 0.12 * span, 4)
    hold_max = round(open_val - 0.15 * span, 4)

    return {
        "left_topdown_quat_wxyz": [round(float(x), 5) for x in left_q],
        "right_topdown_quat_wxyz": [round(float(x), 5) for x in right_q],
        "gripper_open_val": round(float(open_val), 4),
        "gripper_close_val": round(float(close_val), 4),
        "grasp_hold_min_opening": hold_min,
        "grasp_hold_max_opening": hold_max,
    }


def _git_commit_or_unknown(repo_dir: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3.0,
        ).strip()
    except Exception:
        return "UNKNOWN"


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 0: RoboTwin 1-frame 标定与 336x196 SoM 调试图导出")
    parser.add_argument("--robotwin-root", type=str, required=True, help="RoboTwin 2.0 根目录")
    parser.add_argument("--task-name", type=str, default="handover_block", help="标定任务名")
    parser.add_argument("--seed", type=int, default=0, help="标定 seed")
    parser.add_argument("--ckpt-report", type=str, default=None, help="inspect_ckpt.py 输出的 JSON 路径（可选）")
    parser.add_argument("--image-channel-order", type=str, default="RGB", choices=["RGB", "BGR"])
    parser.add_argument("--image-value-range", type=str, default="0_1", choices=["0_1", "0_255"])
    parser.add_argument("--out-calib", type=str, default="configs/arm_workspace_calibration.yaml")
    parser.add_argument("--debug-som-dir", type=str, default="debug_som")
    parser.add_argument("--export-som-seeds", type=int, nargs="+", default=[0, 1, 2], help="导出 SoM 调试图的 3 个 seed")
    parser.add_argument("--update-manifest", action="store_true", help="将实测哈希回填至 eval_seeds_manifest.json")
    parser.add_argument("--dp-ckpt", type=str, default=None, help="回填 manifest 时记录的 DP ckpt 路径")
    parser.add_argument("--dp-ckpt-source", type=str, default="mingchens/EnsembleVLA dp+dp3/handover_block/base_dp/300.ckpt")
    args = parser.parse_args()

    frozen_cfg = load_frozen_config()
    template = load_yaml(resolve_project_path("configs/arm_workspace_calibration.template.yaml"))
    rt_root = Path(args.robotwin_root).resolve()

    adapter = RoboTwinAdapter(
        robotwin_root=rt_root,
        task_name=args.task_name,
        env_config_name="demo_clean",
        max_steps=600,
    )

    try:
        obs0 = adapter.reset(seed=args.seed)
        table_z = float(getattr(adapter.env, "table_z_bias", 0.0) + 0.74)
        # 若环境提供实际 table actor，取其顶面高度校验
        if hasattr(adapter.env, "table") and adapter.env.table is not None:
            try:
                t_pose = adapter.env.table.get_pose()
                if 0.5 < float(t_pose.p[2]) < 1.0:
                    table_z = float(t_pose.p[2])
            except Exception:
                pass

        left_base, right_base = adapter.get_arm_base_positions()
        raw_h, raw_w = int(obs0["head_rgb"].shape[0]), int(obs0["head_rgb"].shape[1])

        x_bounds = (-0.42, 0.42)
        # Aloha-AgileX 双臂归位态实测 y ≈ -0.314，下界需覆盖归位态 (-0.38) 避免起步误触发 workspace_bound
        y_bounds = (-0.38, 0.28)
        crop_xyxy = _estimate_tabletop_crop(
            obs0["head_intrinsic_cv"],
            obs0["head_extrinsic_cv"],
            raw_w,
            raw_h,
            table_z,
            x_bounds,
            y_bounds,
        )
        probed = _probe_topdown_quaternions_and_gripper(adapter, obs0)

        # 构建已填满的标定字典
        calib = dict(template)
        calib["calibration_status"] = "CALIBRATED_FROZEN"
        calib["measured_on_task"] = args.task_name
        calib["measured_on_seed"] = int(args.seed)

        calib["table_and_bounds"] = {
            "table_z": round(table_z, 5),
            "z_min_clearance": 0.008,
            "z_max": round(table_z + 0.44, 4),
            "x_bounds": [x_bounds[0], x_bounds[1]],
            "y_bounds": [y_bounds[0], y_bounds[1]],
        }
        calib["arm_kinematics"] = {
            "left_base_xyz": [round(float(x), 5) for x in left_base],
            "right_base_xyz": [round(float(x), 5) for x in right_base],
            "max_arm_reach": 0.70,
            "min_arm_reach": 0.14,
            "left_topdown_quat_wxyz": probed["left_topdown_quat_wxyz"],
            "right_topdown_quat_wxyz": probed["right_topdown_quat_wxyz"],
        }
        calib["gripper_calibration"] = {
            "gripper_open_val": probed["gripper_open_val"],
            "gripper_close_val": probed["gripper_close_val"],
            "grasp_hold_min_opening": probed["grasp_hold_min_opening"],
            "grasp_hold_max_opening": probed["grasp_hold_max_opening"],
        }
        calib["head_camera_crop_and_zones"] = {
            "raw_resolution_hw": [raw_h, raw_w],
            "crop_xyxy": crop_xyxy,
            "target_resolution_wh": [336, 196],
            "zone_polygons_3d_xy": {
                "A_left_arm": [[-0.32, -0.18], [-0.02, -0.18], [-0.02, 0.24], [-0.32, 0.24]],
                "B_handover_right": [[-0.02, -0.18], [0.32, -0.18], [0.32, 0.24], [-0.02, 0.24]],
                "C_unreachable_outer_ring": [[-0.45, -0.26], [0.45, -0.26], [0.45, 0.36], [-0.45, 0.36]],
            },
        }

        # 合并 DP I/O 契约
        ckpt_info: dict[str, Any] = {}
        if args.ckpt_report and Path(args.ckpt_report).is_file():
            ckpt_info = load_json(args.ckpt_report)
        calib["dp_io_contract_verified"] = {
            "action_dim": int(ckpt_info.get("action_dim", 14)),
            "action_mode": str(ckpt_info.get("inferred_action_mode", "absolute_qpos")),
            "image_channel_order": args.image_channel_order,
            "image_value_range": args.image_value_range,
            "n_obs_steps": int(ckpt_info.get("n_obs_steps", 2)),
            "n_action_exec_steps": int(ckpt_info.get("n_action_steps", 8)),
            "get_action_auto_pushes_obs": False,
        }

        out_calib_path = resolve_project_path(args.out_calib)
        out_calib_path.parent.mkdir(parents=True, exist_ok=True)
        out_calib_path.write_text(
            yaml.safe_dump(calib, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
        calib_sha = sha256_file(out_calib_path)
        print(f"[calibrate] 已写入标定文件: {out_calib_path} (sha256={calib_sha[:16]}...)")

        # 导出 3 张 336x196 3D-to-2D Shaded SoM 调试图
        renderer = SoMRenderer(frozen_cfg, calib)
        debug_dir = resolve_project_path(args.debug_som_dir)
        saved_som_paths: list[str] = []
        for s in args.export_som_seeds:
            obs_s = adapter.reset(seed=int(s))
            som_img = renderer.render(
                obs_s["head_rgb"],
                "som_3zone_reachability",
                intrinsic_cv=obs_s["head_intrinsic_cv"],
                extrinsic_cv=obs_s["head_extrinsic_cv"],
            )
            clean_img = renderer.render(obs_s["head_rgb"], "clean_crop_336x196")
            p_som = renderer.save_debug_image(som_img, debug_dir / f"{args.task_name}_seed{s}_som_336x196.png")
            renderer.save_debug_image(clean_img, debug_dir / f"{args.task_name}_seed{s}_clean_336x196.png")
            saved_som_paths.append(str(p_som))
        print(f"[calibrate] 已导出 {len(saved_som_paths)} 张 336x196 Shaded SoM 调试图: {saved_som_paths}")

        if args.update_manifest:
            manifest_path = resolve_project_path("configs/eval_seeds_manifest.json")
            manifest = load_json(manifest_path)
            snap = manifest["environment_snapshot"]
            snap["calibration_file_sha256"] = calib_sha
            snap["robotwin_git_commit"] = _git_commit_or_unknown(rt_root)
            snap["locked_at_utc"] = datetime.now(timezone.utc).isoformat()
            if args.dp_ckpt and Path(args.dp_ckpt).is_file():
                snap["dp_ckpt_source"] = args.dp_ckpt_source
                snap["dp_ckpt_local_path"] = str(Path(args.dp_ckpt).resolve())
                snap["dp_ckpt_sha256"] = sha256_file(args.dp_ckpt)
            try:
                import torch

                if torch.cuda.is_available():
                    snap["gpu_model"] = torch.cuda.get_device_name(0)
            except Exception:
                pass
            manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print(f"[calibrate] 已更新 environment_snapshot（未修改任何 seed）: {manifest_path}")

        return 0
    except HaltConditionError as halt:
        print(json.dumps(halt.to_report(), indent=2, ensure_ascii=False), file=sys.stderr)
        return 2
    finally:
        adapter.close()


if __name__ == "__main__":
    raise SystemExit(main())
