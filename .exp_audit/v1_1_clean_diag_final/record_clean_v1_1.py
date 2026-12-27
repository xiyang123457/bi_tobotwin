#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
import torch
import yaml

REPO_ROOT = Path("/home/yangxi/bi_tobotwin")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from recovery_mvp.env_wrapper.budgeted_env_wrapper import BudgetedEnvWrapper
from recovery_mvp.env_wrapper.clean_obs_wrapper import CleanObsWrapper
from recovery_mvp.scripts.run_eval import (
    group_control_policy,
    load_and_guard_frozen_playbook,
    resolve_task_entry,
    run_single_episode,
)
from recovery_mvp.system1.frozen_dp_runner import FrozenDPRunner
from recovery_mvp.system1.ik_safety_gate import IKSafetyGate
from recovery_mvp.system1.inpainting_handoff import HandoffController
from recovery_mvp.system1.universal_primitives import UniversalPrimitivePlanner
from recovery_mvp.system2.anomaly_detector import DualSourceAnomalyDetector
from recovery_mvp.system2.playbook_router import PlaybookRouter
from recovery_mvp.system2.qwen3b_client import Qwen3BClient
from recovery_mvp.vram_guard import VRAMMonitor, enforce_gpu_preflight


def annotate_frame(frame_rgb: np.ndarray, title: str, seed: int, step_idx: int, ok: bool) -> np.ndarray:
    img = np.ascontiguousarray(frame_rgb.copy())
    h, w = img.shape[:2]
    bar_h = min(26, max(20, h // 11))
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (w, bar_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.58, img, 0.42, 0, img)
    status_str = "OK" if ok else "FAIL"
    prefix = f"{title} | s={seed} | t={step_idx} | "
    cv2.putText(img, prefix, (5, bar_h - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 1, cv2.LINE_AA)
    (tw, _), _ = cv2.getTextSize(prefix, cv2.FONT_HERSHEY_SIMPLEX, 0.40, 1)
    color = (80, 255, 100) if ok else (255, 95, 95)
    cv2.putText(img, status_str, (5 + tw, bar_h - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)
    return img


def save_h264_mp4(frames: list[np.ndarray], out_path: Path, fps: int = 20) -> None:
    if not frames:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(
        str(out_path),
        fps=fps,
        codec="libx264",
        pixelformat="yuv420p",
        macro_block_size=1,
        output_params=["-movflags", "+faststart"],
    ) as writer:
        for fr in frames:
            writer.append_data(fr)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", type=str, required=True)
    parser.add_argument("--display_title", type=str, required=True)
    parser.add_argument("--file_tag", type=str, required=True)
    parser.add_argument("--playbook", type=str, default="none")
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--success_dir", type=str, required=True)
    parser.add_argument("--logs_out_jsonl", type=str, required=True)
    parser.add_argument("--dp_ckpt", type=str, required=True)
    parser.add_argument("--robotwin_root", type=str, required=True)
    parser.add_argument("--seeds", type=str, required=True)
    parser.add_argument("--tau_var", type=float, default=0.12)
    parser.add_argument("--min_free_vram_gb", type=float, default=10.0)
    args = parser.parse_args()

    # 仅允许服务器 04 白名单 GPU 0 / GPU 1（严禁触碰 2-7 号卡）
    enforce_gpu_preflight(min_free_vram_gb=args.min_free_vram_gb, allowed_gpu_ids=(0, 1))
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]

    constants = yaml.safe_load((REPO_ROOT / "recovery_mvp/configs/constants.yaml").read_text(encoding="utf-8"))
    tasks_cfg = yaml.safe_load((REPO_ROOT / "recovery_mvp/configs/tasks_mvp.yaml").read_text(encoding="utf-8"))
    task_name, task_info = resolve_task_entry("handover_block", tasks_cfg)
    max_steps = int(task_info["max_steps"])

    playbook, pb_sha = load_and_guard_frozen_playbook(args.playbook, group=args.group)
    enable_recovery, handoff_mode, use_vlm = group_control_policy(args.group)

    dp_runner = FrozenDPRunner.from_checkpoint(args.dp_ckpt, robotwin_root=args.robotwin_root, require_ema=True)
    vlm_client = (
        Qwen3BClient(model_id="Qwen/Qwen2.5-VL-3B-Instruct", quantization="bnb_nf4", lazy_load=False)
        if (enable_recovery and use_vlm)
        else None
    )
    detector = DualSourceAnomalyDetector.from_constants(constants, tau_var=args.tau_var) if enable_recovery else None
    router = (
        PlaybookRouter(
            playbook,
            require_frozen=True,
            use_vlm=use_vlm,
            table_z=float(constants["robot_calibration"]["table_z"]),
        )
        if (enable_recovery and playbook is not None)
        else None
    )
    ik_gate = (
        IKSafetyGate(calibration=constants["robot_calibration"], gate_cfg=constants["system1"]["ik_safety_gate"])
        if enable_recovery
        else None
    )
    prim_planner = UniversalPrimitivePlanner() if enable_recovery else None
    handoff_ctrl = (
        HandoffController(
            handoff_mode=handoff_mode,
            k_prefix=int(constants["system1"]["inpainting"]["k_prefix"]),
            soft_mask_weights=constants["system1"]["inpainting"]["soft_mask_weights"],
        )
        if enable_recovery
        else None
    )
    vram_monitor = VRAMMonitor(
        warning_gb=float(constants["gpu_guard"]["online_vram_warning_gb"]),
        target_max_gb=float(constants["gpu_guard"]["online_vram_target_max_gb"]),
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    success_dir = Path(args.success_dir)
    success_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "episodes.jsonl"
    if jsonl_path.exists():
        jsonl_path.unlink()

    clean_env = CleanObsWrapper(
        robotwin_root=args.robotwin_root,
        task_name=task_name,
        env_mode="demo_clean",
        max_steps=max_steps,
    )
    b_env = BudgetedEnvWrapper(clean_env, max_steps=max_steps)

    try:
        for idx, seed in enumerate(seeds):
            # 固定每回合随机种子以确保四组完全公平同噪声流对照
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            np.random.seed(seed)

            rec, frames = run_single_episode(
                task_name=task_name,
                group=args.group,
                split="clean_diag_v1_1",
                seed=seed,
                budgeted_env=b_env,
                dp_runner=dp_runner,
                detector=detector,
                router=router,
                vlm_client=vlm_client,
                ik_gate=ik_gate,
                prim_planner=prim_planner,
                handoff_ctrl=handoff_ctrl,
                calibration_cfg=constants["robot_calibration"],
                playbook_sha256=pb_sha,
                vram_monitor=vram_monitor,
                record_video=True,
            )
            ok = bool(rec["success"])
            annotated = [
                annotate_frame(fr, args.display_title, seed, i, ok)
                for i, fr in enumerate(frames)
            ]
            vid_path = out_dir / f"{args.file_tag}_clean_seed{seed}.mp4"
            save_h264_mp4(annotated, vid_path, fps=20)
            if ok:
                succ_path = success_dir / f"SUCCESS_{args.file_tag}_seed{seed}.mp4"
                shutil.copy2(vid_path, succ_path)
            with jsonl_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(
                f"[{args.display_title}] seed={seed} ({idx+1}/{len(seeds)}) ok={ok} "
                f"steps={rec['total_steps']}(dp={rec['dp_steps']},prim={rec['primitive_steps']}) "
                f"trig={rec['num_triggers']} abort={rec['abort_reason']} "
                f"acc={rec['peak_handoff_acc_rad_s2']:.2f} surv30={rec['handoff_30step_survived']} "
                f"vram={rec['peak_vram_gb']:.2f}GB pb_sha={str(pb_sha)[:12]}",
                flush=True,
            )
    finally:
        b_env.close()

    logs_out = Path(args.logs_out_jsonl)
    logs_out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(jsonl_path, logs_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
