#!/usr/bin/env python3
"""Stage 1 Sanity Check 与 Stage 3 同 Seed 配对评测入口（scripts/eval_paired.py）。

严格遵循规范红线：
1. Baseline 与 Ours 运行期校验共享完全相同的冻结 DP checkpoint（SHA-256 一致、requires_grad=False）；
2. Baseline 与 Ours 共享相同的 EpisodeBudget(max_steps)，恢复原语每步真实计入；
3. 在线评测期间 System 3 调用次数严格为 0，所有 S2 问题与选项均从编译好的 Playbook JSON 动态读取；
4. 每回合严格通过 schemas/episode_audit_log.schema.json 校验后追加写入 logs/{experiment_tag}.jsonl；
5. 自动保存最多 5 条 Ours 失败视频用于人工复盘；
6. Stage 1（sanity_check_clean）自动检查 [20.0%, 80.0%] 有效窗口，超界立即 HALT 停机汇报。
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.audit import AuditLogger, PeakVramTracker, summarize_paired_results
from src.config_loader import (
    HaltConditionError,
    load_calibration,
    load_frozen_config,
    load_seeds_manifest,
    resolve_project_path,
    sha256_file,
)
from src.env.robotwin_adapter import RoboTwinAdapter
from src.policy.dp_handoff_controller import FrozenDPController
from src.primitives.ik_checker import IKChecker
from src.primitives.recovery_primitives import AnchorResolver, RecoveryPrimitives
from src.router.playbook_router import EventGate, PlaybookRouter
from src.vision.som_renderer import SoMRenderer
from src.vlm.qwen3b_probe import Qwen3BProbe


def _make_runtime_error_record(
    *,
    experiment_tag: str,
    method: str,
    task_name: str,
    split: str,
    seed: int,
    dp_ckpt_sha256: str,
    max_steps: int,
    vram_tracker: PeakVramTracker,
    playbook_sha256: str | None = None,
    playbook_model: str | None = None,
    compile_api_calls_shared: int = 0,
) -> dict[str, Any]:
    return {
        "experiment_tag": experiment_tag,
        "method": method,
        "task_name": task_name,
        "split": split,
        "seed": int(seed),
        "dp_ckpt_sha256": dp_ckpt_sha256,
        "playbook_sha256": playbook_sha256,
        "playbook_model": playbook_model,
        "compile_api_calls_shared": int(compile_api_calls_shared),
        "success": False,
        "exit_reason": "runtime_error",
        "env_steps": 0,
        "max_steps": int(max_steps),
        "recovery_steps": 0,
        "recovery_calls": 0,
        "s2_vlm_calls": 0,
        "s2_vlm_wall_ms_list": [],
        "recovery_wall_ms_total": 0.0,
        "dp_infer_calls": 0,
        "handoff_count": 0,
        "peak_process_vram_mb": float(vram_tracker.sample("runtime_error")),
        "saved_video_path": None,
        "events": [],
    }


def _save_rollout_video(frames: list[np.ndarray], out_path: Path, fps: int = 20) -> str | None:
    if not frames:
        return None
    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import imageio.v2 as imageio

        with imageio.get_writer(str(out_path), fps=fps) as writer:
            for fr in frames:
                writer.append_data(fr)
        return str(out_path)
    except Exception:
        # 备选：存为关键帧拼图 PNG，确保失败现场不丢失
        from PIL import Image

        idx = np.linspace(0, len(frames) - 1, num=min(8, len(frames)), dtype=int)
        strip = np.concatenate([frames[i] for i in idx], axis=1)
        png_path = out_path.with_suffix(".png")
        Image.fromarray(strip, mode="RGB").save(png_path)
        return str(png_path)


def run_baseline_episode(
    *,
    adapter: RoboTwinAdapter,
    dp_ctrl: FrozenDPController,
    seed: int,
    split: str,
    task_name: str,
    experiment_tag: str,
    vram_tracker: PeakVramTracker,
    record_frames: bool = False,
) -> tuple[dict[str, Any], list[np.ndarray]]:
    """Baseline：纯冻结 Diffusion Policy 裸跑（0 VLM 调用，0 恢复原语）。"""
    obs = adapter.reset(seed=seed)
    dp_ctrl.reset_episode(obs)
    vram_tracker.reset_episode_peak()

    frames: list[np.ndarray] = [obs["head_rgb"].copy()] if record_frames else []
    success = False
    exit_reason = "max_steps_reached"

    first_step = True
    while not adapter.budget.exhausted():
        action = dp_ctrl.get_next_action(obs, already_pushed=first_step)
        first_step = False
        obs, success, _ = adapter.step(action, is_recovery=False)
        if record_frames:
            frames.append(obs["head_rgb"].copy())
        if adapter.budget.env_steps % 50 == 0:
            vram_tracker.sample("baseline_step")
        if success:
            exit_reason = "task_success"
            break

    peak_vram = vram_tracker.sample("baseline_end")
    record = {
        "experiment_tag": experiment_tag,
        "method": "baseline_dp",
        "task_name": task_name,
        "split": split,
        "seed": int(seed),
        "dp_ckpt_sha256": dp_ctrl.ckpt_sha256,
        "playbook_sha256": None,
        "playbook_model": None,
        "compile_api_calls_shared": 0,
        "success": bool(success),
        "exit_reason": exit_reason,
        "env_steps": int(adapter.budget.env_steps),
        "max_steps": int(adapter.budget.max_steps),
        "recovery_steps": 0,
        "recovery_calls": 0,
        "s2_vlm_calls": 0,
        "s2_vlm_wall_ms_list": [],
        "recovery_wall_ms_total": 0.0,
        "dp_infer_calls": int(dp_ctrl.dp_infer_calls),
        "handoff_count": 0,
        "peak_process_vram_mb": round(float(peak_vram), 2),
        "saved_video_path": None,
        "events": [],
    }
    return record, frames


def run_ours_episode(
    *,
    adapter: RoboTwinAdapter,
    dp_ctrl: FrozenDPController,
    event_gate: EventGate,
    som_renderer: SoMRenderer,
    vlm_probe: Qwen3BProbe,
    router: PlaybookRouter,
    primitives: RecoveryPrimitives,
    playbook_sha256: str,
    seed: int,
    split: str,
    task_name: str,
    experiment_tag: str,
    vram_tracker: PeakVramTracker,
    record_frames: bool = False,
) -> tuple[dict[str, Any], list[np.ndarray]]:
    """Ours：共享冻结 DP + CPU EventGate + 336x196 SoM + 4-bit 3B 单前向 + 4 原子恢复原语。"""
    obs = adapter.reset(seed=seed)
    dp_ctrl.reset_episode(obs)
    event_gate.reset()
    router.reset()
    vram_tracker.reset_episode_peak()

    frames: list[np.ndarray] = [obs["head_rgb"].copy()] if record_frames else []
    s2_wall_ms_list: list[float] = []
    recovery_wall_ms_total = 0.0
    events: list[dict[str, Any]] = []

    success = False
    exit_reason = "max_steps_reached"
    first_step = True
    just_handed_off = False
    last_action: np.ndarray | None = None

    while not adapter.budget.exhausted():
        # System 1：冻结 DP 正常高频单步弹栈执行
        action = dp_ctrl.get_next_action(obs, already_pushed=(first_step or just_handed_off))
        first_step = False
        just_handed_off = False
        last_action = action

        obs, success, _ = adapter.step(action, is_recovery=False)
        if record_frames:
            frames.append(obs["head_rgb"].copy())
        if success:
            exit_reason = "task_success"
            break
        if adapter.budget.exhausted():
            break

        # System 2：纯 CPU 事件门控（每步 < 0.2 ms；正常情况 0 VLM 唤醒）
        proprio = adapter.get_proprio_state(obs)
        trigger = event_gate.check(obs, proprio_state=proprio, last_action_14=last_action)
        if trigger is None:
            continue

        # 异常触发 -> 按 Playbook 当前阶段动态渲染 336x196 视觉输入并单前向查询 3B
        stage = router.get_current_stage()
        overlay_mode = str(stage["visual_overlay"])
        s2_probe_cfg = stage["s2_probe"]

        vis_img = som_renderer.render(
            obs["head_rgb"],
            overlay_mode,
            intrinsic_cv=obs["head_intrinsic_cv"],
            extrinsic_cv=obs["head_extrinsic_cv"],
        )
        probe_res = vlm_probe.probe(
            vis_img,
            overlay_mode=overlay_mode,
            question=str(s2_probe_cfg["question"]),
            choices=list(s2_probe_cfg["choices"]),
        )
        s2_wall_ms_list.append(probe_res.wall_ms)
        vram_tracker.sample("after_s2_probe")

        decision = router.route(probe_res.pred, proprio)
        primitives_status: list[str] = []

        # 分支 A：确定性 OOD 不可达拒答（零虚假恢复、诚实退出）
        if decision.terminal_mode == "abort_ood_unreachable":
            events.append(
                {
                    "step": int(adapter.budget.env_steps),
                    "stage": decision.stage_id,
                    "trigger": trigger,
                    "proprio": proprio,
                    "vlm_pred": probe_res.pred,
                    "vlm_probs": probe_res.probs,
                    "s2_vlm_wall_ms": probe_res.wall_ms,
                    "routed_fault": decision.fault_type,
                    "terminal_mode": "abort_ood_unreachable",
                    "primitives_status": [],
                    "next_stage": None,
                }
            )
            exit_reason = "abort_ood_unreachable"
            break

        # 分支 B：执行 Playbook 指定的原子原语序列（含零副作用 IK 链预检与共享步数计费）
        t_rec0 = time.perf_counter()
        ik_aborted = False
        for step_spec in decision.recovery_seq:
            prim_res, obs = primitives.execute_step(
                step_spec,
                adapter=adapter,
                obs=obs,
                dp_controller=dp_ctrl,
            )
            primitives_status.append(f"{prim_res.primitive}:{prim_res.status}")
            if record_frames:
                frames.append(obs["head_rgb"].copy())

            if adapter.is_success():
                success = True
                exit_reason = "task_success"
                break
            if prim_res.status == "unreachable":
                ik_aborted = True
                exit_reason = "ik_unreachable_exit"
                break
            if prim_res.status == "budget_exhausted":
                exit_reason = "max_steps_reached"
                break
            if prim_res.status == "grasp_empty":
                # 抓空后执行安全交还并结束本次恢复，进入冷却期防止震荡
                _, obs = primitives.resume_dp(adapter, obs, park_arm=None, dp_controller=dp_ctrl)
                primitives_status.append("resume_dp:ok_after_grasp_empty")
                break

        recovery_wall_ms_total += (time.perf_counter() - t_rec0) * 1000.0
        next_stage = None if ik_aborted else (decision.resume_stage or decision.stage_id)

        events.append(
            {
                "step": int(adapter.budget.env_steps),
                "stage": decision.stage_id,
                "trigger": trigger,
                "proprio": proprio,
                "vlm_pred": probe_res.pred,
                "vlm_probs": probe_res.probs,
                "s2_vlm_wall_ms": probe_res.wall_ms,
                "routed_fault": decision.fault_type,
                "terminal_mode": "handoff_dp",
                "primitives_status": primitives_status,
                "next_stage": next_stage,
            }
        )

        if success or ik_aborted or adapter.budget.exhausted():
            break

        # 交还控制权完成：推进 stage，置冷却期 20 步
        if next_stage is not None:
            router.set_stage(next_stage)
        event_gate.on_recovery_handoff()
        just_handed_off = True

    peak_vram = vram_tracker.sample("ours_end")
    audit_meta = router.playbook.get("audit_meta", {})
    record = {
        "experiment_tag": experiment_tag,
        "method": "ours_frozen_v2",
        "task_name": task_name,
        "split": split,
        "seed": int(seed),
        "dp_ckpt_sha256": dp_ctrl.ckpt_sha256,
        "playbook_sha256": playbook_sha256,
        "playbook_model": str(audit_meta.get("compiled_by_model", "gemini-helium")),
        "compile_api_calls_shared": int(audit_meta.get("compile_api_calls", 1)),
        "success": bool(success),
        "exit_reason": exit_reason,
        "env_steps": int(adapter.budget.env_steps),
        "max_steps": int(adapter.budget.max_steps),
        "recovery_steps": int(adapter.budget.recovery_steps),
        "recovery_calls": int(event_gate.recovery_calls),
        "s2_vlm_calls": len(s2_wall_ms_list),
        "s2_vlm_wall_ms_list": s2_wall_ms_list,
        "recovery_wall_ms_total": round(float(recovery_wall_ms_total), 2),
        "dp_infer_calls": int(dp_ctrl.dp_infer_calls),
        "handoff_count": int(dp_ctrl.handoff_count),
        "peak_process_vram_mb": round(float(peak_vram), 2),
        "saved_video_path": None,
        "events": events,
    }
    return record, frames


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 1 Sanity Check 与 Stage 3 同 Seed 配对评测")
    parser.add_argument("--config", type=str, default="configs/ours_frozen_v2.yaml")
    parser.add_argument("--calib", type=str, default="configs/arm_workspace_calibration.yaml")
    parser.add_argument("--robotwin-root", type=str, required=True)
    parser.add_argument("--dp-ckpt", type=str, required=True)
    parser.add_argument("--playbook", type=str, default=None, help="Ours 模式必需：S3 离线编译产物 JSON 路径")
    parser.add_argument(
        "--split",
        type=str,
        required=True,
        choices=["sanity_check_clean", "id_demo_clean", "ood_demo_randomized", "ood_zone_c_refusal"],
    )
    parser.add_argument(
        "--methods",
        type=str,
        nargs="+",
        default=["baseline_dp", "ours_frozen_v2"],
        choices=["baseline_dp", "ours_frozen_v2"],
    )
    parser.add_argument("--task-name", type=str, default=None, help="默认读取 frozen config primary_task")
    parser.add_argument("--anchor-mode", type=str, default="sim_generic", choices=["sim_generic", "rgbd_centroid"])
    parser.add_argument("--vlm-model-path", type=str, default=None)
    parser.add_argument("--output-jsonl", type=str, default=None, help="默认 logs/{experiment_tag}.jsonl")
    parser.add_argument("--fast-paired-subset", action="store_true", help="时间紧张模式：Ours 仅跑全部 Baseline 失败 seed + 随机 10 个成功 seed")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="可选快速试跑子集 seed（不修改冻结 manifest，仅调试用）")
    parser.add_argument("--min-fail-videos", type=int, default=3, help="每组（每个 method + split）至少录制的失败视频数")
    parser.add_argument("--min-success-videos", type=int, default=2, help="每组（每个 method + split）至少录制的成功视频数")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    try:
        frozen_cfg = load_frozen_config(args.config)
        calib = load_calibration(args.calib, require_filled=True)
        manifest = load_seeds_manifest(frozen_cfg["eval_guardrails"]["seeds_manifest_path"])

        exp_tag = str(frozen_cfg["experiment_tag"])
        task_name = args.task_name or str(frozen_cfg["task_selection"]["primary_task"])
        max_steps = int(frozen_cfg["eval_guardrails"]["max_steps_by_task"][task_name])

        split_info = manifest["splits"][args.split]
        env_config_name = str(split_info["env_config"])
        seeds = [int(s) for s in (args.seeds if args.seeds is not None else split_info["seeds"])]

        log_path = resolve_project_path(args.output_jsonl or f"logs/{exp_tag}.jsonl")
        audit_logger = AuditLogger(log_path, schema_path=frozen_cfg["eval_guardrails"]["audit_log_schema_path"])
        vram_tracker = PeakVramTracker()
        max_fail_videos = max(
            int(frozen_cfg["eval_guardrails"].get("save_failure_rollout_videos_max", 5)),
            int(args.min_fail_videos),
        )
        target_base_fail_videos = max(0, int(args.min_fail_videos))
        target_base_success_videos = max(0, int(args.min_success_videos))
        target_ours_fail_videos = max(0, max_fail_videos)
        target_ours_success_videos = max(0, int(args.min_success_videos))
        video_dir = resolve_project_path(f"logs/videos/{args.split}")

        # 共享同一份冻结 DP 实例（强制校验 SHA-256 与冻结状态）
        dp_ctrl = FrozenDPController.from_checkpoint(
            args.dp_ckpt,
            calibration=calib,
            robotwin_root=args.robotwin_root,
            device=args.device,
        )
        dp_sha = dp_ctrl.ckpt_sha256
        vram_tracker.sample("after_dp_load")

        adapter = RoboTwinAdapter(
            robotwin_root=args.robotwin_root,
            task_name=task_name,
            env_config_name=env_config_name,
            max_steps=max_steps,
            calibration=calib,
            need_depth=(args.anchor_mode == "rgbd_centroid"),
        )

        existing_records = audit_logger.read_all()
        done_keys = {
            (r["split"], r["method"], int(r["seed"])): r
            for r in existing_records
            if r.get("split") == args.split
        }
        baseline_records: dict[int, dict[str, Any]] = {
            int(r["seed"]): r
            for (sp, m, _), r in done_keys.items()
            if sp == args.split and m == "baseline_dp"
        }
        try:
            # 1. 运行 Baseline（先跑完整个固定 seed 列表，支持断点续跑与 UnStableError 容错）
            if "baseline_dp" in args.methods:
                saved_base_fail = sum(1 for r in baseline_records.values() if not r["success"] and r.get("saved_video_path"))
                saved_base_succ = sum(1 for r in baseline_records.values() if r["success"] and r.get("saved_video_path"))
                for idx, seed in enumerate(seeds):
                    if (args.split, "baseline_dp", int(seed)) in done_keys:
                        print(f"[baseline_dp] {args.split} seed={seed} ({idx + 1}/{len(seeds)}) 已存在记录，断点跳过")
                        continue
                    need_vid = (saved_base_fail < target_base_fail_videos) or (
                        saved_base_succ < target_base_success_videos
                    )
                    try:
                        rec, frames = run_baseline_episode(
                            adapter=adapter,
                            dp_ctrl=dp_ctrl,
                            seed=seed,
                            split=args.split,
                            task_name=task_name,
                            experiment_tag=exp_tag,
                            vram_tracker=vram_tracker,
                            record_frames=need_vid,
                        )
                    except HaltConditionError:
                        raise
                    except Exception as exc:
                        print(f"[baseline_dp] {args.split} seed={seed} 仿真环境初始化/运行异常 ({type(exc).__name__}: {exc})，记录 runtime_error 并继续")
                        rec = _make_runtime_error_record(
                            experiment_tag=exp_tag,
                            method="baseline_dp",
                            task_name=task_name,
                            split=args.split,
                            seed=seed,
                            dp_ckpt_sha256=dp_sha,
                            max_steps=max_steps,
                            vram_tracker=vram_tracker,
                        )
                        frames = []
                    if need_vid and frames:
                        if not rec["success"] and saved_base_fail < target_base_fail_videos:
                            vpath = _save_rollout_video(frames, video_dir / f"baseline_fail_seed{seed}.mp4")
                            rec["saved_video_path"] = vpath
                            saved_base_fail += 1
                        elif rec["success"] and saved_base_succ < target_base_success_videos:
                            vpath = _save_rollout_video(frames, video_dir / f"baseline_success_seed{seed}.mp4")
                            rec["saved_video_path"] = vpath
                            saved_base_succ += 1
                    audit_logger.append_record(rec)
                    baseline_records[seed] = rec
                    print(
                        f"[baseline_dp] {args.split} seed={seed} ({idx + 1}/{len(seeds)}) "
                        f"success={rec['success']} steps={rec['env_steps']}/{max_steps} exit={rec['exit_reason']}"
                    )
                print(
                    f"[baseline_dp] {args.split} 视频录制完成: fail={saved_base_fail}/{target_base_fail_videos}, "
                    f"success={saved_base_succ}/{target_base_success_videos}, dir={video_dir}"
                )

                # Stage 1 强门控：校验 [20.0%, 80.0%] 有效窗口（仅在完整 10-seed 正式 Stage 1 时触发 HALT）
                if args.split == "sanity_check_clean" and args.seeds is None:
                    n_ok = sum(1 for r in baseline_records.values() if r["success"])
                    rate_pct = (n_ok / len(seeds) * 100.0) if seeds else 0.0
                    lo, hi = [float(x) for x in frozen_cfg["task_selection"]["baseline_dp_valid_band_pct"]]
                    print(f"[Stage 1 Sanity] Baseline 10-seed 成功率: {n_ok}/{len(seeds)} ({rate_pct:.1f}%), 有效窗口: [{lo}%, {hi}%]")
                    if rate_pct < lo or rate_pct > hi:
                        raise HaltConditionError(
                            "BASELINE_OUT_OF_VALID_BAND",
                            f"Stage 1 10-seed Baseline 成功率 {rate_pct:.1f}% ({n_ok}/{len(seeds)}) 超出有效窗口 [{lo}%, {hi}%]，立即停机等待人工决策",
                            {
                                "split": args.split,
                                "success_count": n_ok,
                                "total_seeds": len(seeds),
                                "success_rate_pct": rate_pct,
                                "valid_band_pct": [lo, hi],
                                "dp_ckpt_sha256": dp_sha,
                                "sample_video": next(
                                    (r["saved_video_path"] for r in baseline_records.values() if r["saved_video_path"]),
                                    None,
                                ),
                            },
                        )

            # 2. 运行 Ours（共享完全相同的冻结 DP 实例）
            if "ours_frozen_v2" in args.methods:
                if not args.playbook:
                    raise ValueError("运行 ours_frozen_v2 必须提供 --playbook 路径")
                pb_path = resolve_project_path(args.playbook)
                pb_sha = sha256_file(pb_path)
                router = PlaybookRouter.from_file(
                    pb_path,
                    schema_path=frozen_cfg["system3_compiler"]["playbook_schema_path"],
                )
                vlm_probe = Qwen3BProbe(frozen_cfg, model_path_override=args.vlm_model_path, lazy_load=False)
                vlm_probe.verify_playbook_tokens(router.playbook)
                vlm_probe.warmup(n=3)
                vram_tracker.sample("after_qwen3b_load_and_warmup")

                som_renderer = SoMRenderer(frozen_cfg, calib)
                event_gate = EventGate(frozen_cfg, calib)
                ik_checker = IKChecker(frozen_cfg, calib)
                anchor_resolver = AnchorResolver(calib, mode=args.anchor_mode)
                primitives = RecoveryPrimitives(frozen_cfg, calib, ik_checker, anchor_resolver)

                # 可选省时配对子集（全失败 + 随机 10 成功）
                ours_seeds = list(seeds)
                if args.fast_paired_subset and baseline_records:
                    fail_s = [s for s in seeds if not baseline_records[s]["success"]]
                    succ_s = [s for s in seeds if baseline_records[s]["success"]]
                    rng = random.Random(2026)
                    chosen_succ = sorted(rng.sample(succ_s, min(10, len(succ_s))))
                    ours_seeds = sorted(set(fail_s) | set(chosen_succ))
                    print(f"[ours_frozen_v2] 启用省时配对子集: {len(fail_s)} 失败 + {len(chosen_succ)} 成功 = {len(ours_seeds)} seeds")

                saved_fail_videos = sum(
                    1 for (sp, m, _), r in done_keys.items()
                    if sp == args.split and m == "ours_frozen_v2" and not r["success"] and r.get("saved_video_path")
                )
                saved_succ_videos = sum(
                    1 for (sp, m, _), r in done_keys.items()
                    if sp == args.split and m == "ours_frozen_v2" and r["success"] and r.get("saved_video_path")
                )
                audit_meta = router.playbook.get("audit_meta") or {}
                for idx, seed in enumerate(ours_seeds):
                    if (args.split, "ours_frozen_v2", int(seed)) in done_keys:
                        print(f"[ours_frozen_v2] {args.split} seed={seed} ({idx + 1}/{len(ours_seeds)}) 已存在记录，断点跳过")
                        continue
                    need_record = (saved_fail_videos < target_ours_fail_videos) or (
                        saved_succ_videos < target_ours_success_videos
                    )
                    try:
                        rec, frames = run_ours_episode(
                            adapter=adapter,
                            dp_ctrl=dp_ctrl,
                            event_gate=event_gate,
                            som_renderer=som_renderer,
                            vlm_probe=vlm_probe,
                            router=router,
                            primitives=primitives,
                            playbook_sha256=pb_sha,
                            seed=seed,
                            split=args.split,
                            task_name=task_name,
                            experiment_tag=exp_tag,
                            vram_tracker=vram_tracker,
                            record_frames=need_record,
                        )
                    except HaltConditionError:
                        raise
                    except Exception as exc:
                        print(f"[ours_frozen_v2] {args.split} seed={seed} 仿真环境初始化/运行异常 ({type(exc).__name__}: {exc})，记录 runtime_error 并继续")
                        rec = _make_runtime_error_record(
                            experiment_tag=exp_tag,
                            method="ours_frozen_v2",
                            task_name=task_name,
                            split=args.split,
                            seed=seed,
                            dp_ckpt_sha256=dp_sha,
                            max_steps=max_steps,
                            vram_tracker=vram_tracker,
                            playbook_sha256=pb_sha,
                            playbook_model=str(audit_meta.get("compiled_by_model", "gemini-helium")),
                            compile_api_calls_shared=int(audit_meta.get("compile_api_calls", 1)),
                        )
                        frames = []
                    if need_record and frames:
                        if not rec["success"] and saved_fail_videos < target_ours_fail_videos:
                            vpath = _save_rollout_video(frames, video_dir / f"ours_fail_seed{seed}.mp4")
                            rec["saved_video_path"] = vpath
                            saved_fail_videos += 1
                        elif rec["success"] and saved_succ_videos < target_ours_success_videos:
                            vpath = _save_rollout_video(frames, video_dir / f"ours_success_seed{seed}.mp4")
                            rec["saved_video_path"] = vpath
                            saved_succ_videos += 1
                    audit_logger.append_record(rec)
                    print(
                        f"[ours_frozen_v2] {args.split} seed={seed} ({idx + 1}/{len(ours_seeds)}) "
                        f"success={rec['success']} steps={rec['env_steps']}/{max_steps} "
                        f"rec_steps={rec['recovery_steps']} s2_calls={rec['s2_vlm_calls']} exit={rec['exit_reason']}"
                    )
                print(
                    f"[ours_frozen_v2] {args.split} 视频录制完成: fail={saved_fail_videos}/{target_ours_fail_videos}, "
                    f"success={saved_succ_videos}/{target_ours_success_videos}, dir={video_dir}"
                )

        finally:
            adapter.close()

        # 汇总输出配对结果
        all_rows = audit_logger.read_all()
        summary = summarize_paired_results(all_rows, split=args.split)
        summary_path = resolve_project_path(f"logs/summary_{args.split}.json")
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print("\n=== Paired Evaluation Summary ===")
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    except HaltConditionError as halt:
        report = halt.to_report()
        halt_path = resolve_project_path(f"logs/halt_{args.split}_report.json")
        halt_path.parent.mkdir(parents=True, exist_ok=True)
        halt_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2, ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
