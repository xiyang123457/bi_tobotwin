#!/usr/bin/env python3
"""Stage 2 System 3 离线编译、Tokenizer 单 Token 校验与单卡共驻显存压测（scripts/compile_playbook.py）。

功能：
1. 读取任务自然语言指令与 1 张初始 head_camera RGB 图像；
2. 调用 System3Compiler（锁定 gemini-helium，allow_model_fallback=False，max_retries=5）
   离线单次编译生成 `playbooks/{task_name}_v1.json`；
3. 严格通过 `schemas/stage_predicate_playbook.schema.json` + 语义不变量校验 + Qwen2.5 tokenizer 单 Token 校验；
4. 可选执行 `--verify-coresident-vram`：单卡同机加载 SAPIEN + 冻结 DP + 4-bit Qwen2.5-VL-3B，
   校验真实进程级 NVML 显存峰值 <= 22 GB（超限立刻 HALT 停机汇报）。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.audit import PeakVramTracker
from src.config_loader import (
    HaltConditionError,
    load_calibration,
    load_frozen_config,
    load_json,
    resolve_project_path,
    sha256_file,
)
from src.vlm.qwen3b_probe import Qwen3BProbe
from src.vlm.s3_compiler import System3Compiler


def _load_init_image_and_instruction(args: argparse.Namespace) -> tuple[Image.Image, str]:
    if args.init_image:
        img = Image.open(args.init_image).convert("RGB")
        inst = args.task_instruction or f"Complete the dual-arm tabletop manipulation task: {args.task_name.replace('_', ' ')}."
        return img, inst

    if not args.robotwin_root:
        raise ValueError("未提供 --init-image 时，必须提供 --robotwin-root 以抓取真实初始帧")

    from src.env.robotwin_adapter import RoboTwinAdapter

    adapter = RoboTwinAdapter(
        robotwin_root=args.robotwin_root,
        task_name=args.task_name,
        env_config_name="demo_clean",
        max_steps=600,
    )
    try:
        obs = adapter.reset(seed=args.seed)
        img = Image.fromarray(obs["head_rgb"], mode="RGB")
        inst = adapter.get_task_instruction(override=args.task_instruction)
        return img, inst
    finally:
        adapter.close()


def _verify_coresident_vram(
    *,
    frozen_cfg: dict,
    calib_path: str,
    robotwin_root: str,
    dp_ckpt: str,
    task_name: str,
    playbook: dict,
    vlm_model_override: str | None,
) -> dict:
    from src.env.robotwin_adapter import RoboTwinAdapter
    from src.policy.dp_handoff_controller import FrozenDPController
    from src.vision.som_renderer import SoMRenderer

    tracker = PeakVramTracker()
    calib = load_calibration(calib_path, require_filled=True)
    tracker.sample("init")

    adapter = RoboTwinAdapter(
        robotwin_root=robotwin_root,
        task_name=task_name,
        env_config_name="demo_clean",
        max_steps=600,
        calibration=calib,
    )
    try:
        obs = adapter.reset(seed=0)
        v_sapien = tracker.sample("after_sapien_reset")

        dp_ctrl = FrozenDPController.from_checkpoint(
            dp_ckpt,
            calibration=calib,
            robotwin_root=robotwin_root,
            device="cuda",
        )
        dp_ctrl.reset_episode(obs)
        _ = dp_ctrl.get_next_action(obs, already_pushed=True)
        v_dp = tracker.sample("after_dp_load_and_infer")

        probe = Qwen3BProbe(frozen_cfg, model_path_override=vlm_model_override, lazy_load=False)
        probe.verify_playbook_tokens(playbook)
        probe.warmup(n=3)

        renderer = SoMRenderer(frozen_cfg, calib)
        stage0 = playbook["stages"][0]
        img = renderer.render(
            obs["head_rgb"],
            stage0["visual_overlay"],
            intrinsic_cv=obs["head_intrinsic_cv"],
            extrinsic_cv=obs["head_extrinsic_cv"],
        )
        res = probe.probe(
            img,
            overlay_mode=stage0["visual_overlay"],
            question=stage0["s2_probe"]["question"],
            choices=stage0["s2_probe"]["choices"],
        )
        v_all = tracker.sample("after_qwen3b_probe")
        return {
            "vram_after_sapien_mb": v_sapien,
            "vram_after_dp_mb": v_dp,
            "vram_after_qwen3b_mb": v_all,
            "peak_process_vram_mb": tracker.peak_mb,
            "vram_limit_mb": tracker.halt_threshold_mb,
            "sample_probe_pred": res.pred,
            "sample_probe_probs": res.probs,
            "sample_probe_wall_ms": res.wall_ms,
        }
    finally:
        adapter.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 2: System 3 离线编译 + Schema/Tokenizer 校验 + 共驻显存检查")
    parser.add_argument("--config", type=str, default="configs/ours_frozen_v2.yaml")
    parser.add_argument("--task-name", type=str, default="handover_block")
    parser.add_argument("--task-instruction", type=str, default=None, help="自然语言任务指令（默认自动读取 RoboTwin 任务描述）")
    parser.add_argument("--init-image", type=str, default=None, help="初始 head_camera 图像路径（不填则自动从 RoboTwin 抓取）")
    parser.add_argument("--robotwin-root", type=str, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-playbook", type=str, default=None, help="默认 playbooks/{task_name}_v1.json")
    parser.add_argument("--skip-tokenizer-check", action="store_true", help="无本地/缓存 tokenizer 时跳过（正式 Stage 2 禁止跳过）")
    parser.add_argument("--vlm-model-path", type=str, default=None, help="可选本地 Qwen2.5-VL-3B 缓存路径")
    parser.add_argument("--verify-coresident-vram", action="store_true", help="验证单卡共驻 SAPIEN + DP + 4-bit 3B 显存 <= 22 GB")
    parser.add_argument("--dp-ckpt", type=str, default=None, help="--verify-coresident-vram 所需的 DP ckpt 路径")
    parser.add_argument("--calib", type=str, default="configs/arm_workspace_calibration.yaml")
    parser.add_argument("--update-manifest", action="store_true", help="将 playbook 路径与 SHA-256 回填至 manifest")
    args = parser.parse_args()

    try:
        frozen_cfg = load_frozen_config(args.config)
        out_path = resolve_project_path(args.out_playbook or f"playbooks/{args.task_name}_v1.json")

        init_img, task_inst = _load_init_image_and_instruction(args)
        compiler = System3Compiler(frozen_cfg)
        playbook = compiler.compile_playbook(
            task_name=args.task_name,
            task_instruction=task_inst,
            init_image=init_img,
            output_path=out_path,
        )
        pb_sha = sha256_file(out_path)

        summary: dict = {
            "status": "PASS",
            "playbook_path": str(out_path),
            "playbook_sha256": pb_sha,
            "stages": [s["stage_id"] for s in playbook["stages"]],
            "audit_meta": playbook["audit_meta"],
        }

        if not args.skip_tokenizer_check:
            probe = Qwen3BProbe(frozen_cfg, model_path_override=args.vlm_model_path, lazy_load=True)
            token_map = probe.verify_playbook_tokens(playbook)
            summary["tokenizer_single_token_map"] = token_map

        if args.verify_coresident_vram:
            if not args.robotwin_root or not args.dp_ckpt:
                raise ValueError("--verify-coresident-vram 必须提供 --robotwin-root 与 --dp-ckpt")
            summary["coresident_vram_check"] = _verify_coresident_vram(
                frozen_cfg=frozen_cfg,
                calib_path=args.calib,
                robotwin_root=args.robotwin_root,
                dp_ckpt=args.dp_ckpt,
                task_name=args.task_name,
                playbook=playbook,
                vlm_model_override=args.vlm_model_path,
            )

        if args.update_manifest:
            manifest_path = resolve_project_path("configs/eval_seeds_manifest.json")
            manifest = load_json(manifest_path)
            manifest["environment_snapshot"]["playbook_local_path"] = str(out_path.resolve())
            manifest["environment_snapshot"]["playbook_sha256"] = pb_sha
            manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    except HaltConditionError as halt:
        report = halt.to_report()
        halt_path = resolve_project_path("logs/halt_stage2_report.json")
        halt_path.parent.mkdir(parents=True, exist_ok=True)
        halt_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2, ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
