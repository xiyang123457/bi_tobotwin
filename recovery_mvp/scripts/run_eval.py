#!/usr/bin/env python3
"""统一隔离评测入口（run_eval.py，严格对齐 mvp_spec_for_ai.md 4.1 & 4.2 节）。

硬守卫（启动即强制校验，违背立即退出）：
1. Guard 3（防泄露）：严禁加载任何 *_calib.json！仅允许 --split test 或 ood_unreachable；
   若同目录存在对应 *_calib.json，强制断言 set(calib) & set(eval) == set()；
2. Guard 3（只读冻结）：除 G1_frozen_dp 外，必须加载 frozen=true 的只读 Playbook JSON，
   严禁修改手册或触发任何 System 3 编译；
3. Guard 2（统一预算）：DP 与 5 个通用原语经同一 BudgetedEnvWrapper 统一扣步；
4. Guard 5（显存红线）：启动前校验 CUDA_VISIBLE_DEVICES ∈ {0, 1} 且空闲显存达标，全程记录 peak_vram_gb；
5. 全程留痕：按锁定 JSONL Schema 追加写入 <out_dir>/episodes.jsonl，可选录制关键 MP4。
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from recovery_mvp.env_wrapper.budgeted_env_wrapper import BudgetedEnvWrapper
from recovery_mvp.env_wrapper.clean_obs_wrapper import CleanObsWrapper
from recovery_mvp.env_wrapper.grounding_3d import estimate_table_z_from_depth
from recovery_mvp.system1.frozen_dp_runner import FrozenDPRunner
from recovery_mvp.system1.ik_safety_gate import IKSafetyGate
from recovery_mvp.system1.inpainting_handoff import HandoffController, HandoffMode, compute_peak_handoff_acc
from recovery_mvp.system1.universal_primitives import PrimitiveContext, UniversalPrimitivePlanner
from recovery_mvp.system2.anomaly_detector import DualSourceAnomalyDetector
from recovery_mvp.system2.playbook_router import PlaybookRouter
from recovery_mvp.system3.patch_validator import assert_valid_playbook, compute_playbook_sha256
from recovery_mvp.vram_guard import GPUGuardError, VRAMMonitor, enforce_gpu_preflight

VALID_GROUPS = (
    "G1_frozen_dp",
    "G1_base_frozen",
    "G2_static_blind_hardcut",
    "G3_calibrated_hardcut",
    "G3_calib_typed_hardcut",
    "G4_calibrated_inpainting",
    "G4_calib_typed_inpainting",
    "G4_no_vlm_ablation",
)

VALID_EVAL_SPLITS = (
    "test",
    "stage0_test",
    "clean_sanity",
    "stage0_clean_sanity",
    "ood_unreachable",
)


def reset_episode_rng(seed: int) -> None:
    """Guard 5 (v1.2): 每回合严格重置 Python / NumPy / PyTorch / CUDA 随机种子，杜绝跨回合漂移。"""
    s = int(seed)
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def _canonical_split_name(split: str) -> str:
    s = str(split).strip().lower()
    if s in ("stage0_test", "test"):
        return "test"
    if s in ("stage0_clean_sanity", "clean_sanity"):
        return "clean_sanity"
    return s


def load_detector_params(
    params_path: str | Path,
    *,
    expected_ckpt_sha256: str | None = None,
) -> dict[str, Any]:
    """加载演示集真实标定的 detector 参数并核验权重哈希一致。"""
    p = Path(params_path)
    if not p.is_file():
        raise FileNotFoundError(f"calibrated_detector_params.json 不存在: {p}")
    doc = json.loads(p.read_text(encoding="utf-8"))
    if "tau_var" not in doc or not np.isfinite(float(doc["tau_var"])):
        raise ValueError(f"非法 detector_params 文件（缺少有效 tau_var）: {p}")
    if expected_ckpt_sha256 and doc.get("ckpt_sha256") and str(doc["ckpt_sha256"]) != str(expected_ckpt_sha256):
        raise ValueError(
            f"detector_params 权重哈希不匹配: file={doc.get('ckpt_sha256')}, actual={expected_ckpt_sha256}"
        )
    return doc


def build_frozen_policy_runner(
    *,
    policy_type: str,
    ckpt_path: str | Path,
    robotwin_root: str | Path,
    constants: dict[str, Any],
    require_ema: bool = True,
) -> Any:
    ptype = str(policy_type).strip().lower()
    if ptype == "dp":
        return FrozenDPRunner.from_checkpoint(ckpt_path, robotwin_root=robotwin_root, require_ema=require_ema)
    if ptype == "dp3":
        from recovery_mvp.system1.frozen_dp3_runner import FrozenDP3Runner

        dp3_cfg = constants.get("system1", {}).get("dp3", {})
        return FrozenDP3Runner.from_checkpoint(
            ckpt_path,
            robotwin_root=robotwin_root,
            require_ema=require_ema,
            dp3_cfg=dp3_cfg,
        )
    raise ValueError(f"不支持的 policy_type='{policy_type}'，仅允许 'dp' 或 'dp3'")


def resolve_task_entry(task_arg: str, tasks_cfg: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    tasks = tasks_cfg.get("tasks", {})
    if task_arg in tasks:
        return task_arg, tasks[task_arg]
    for canonical, info in tasks.items():
        if info.get("alias") == task_arg:
            return canonical, info
    raise KeyError(f"未注册任务 '{task_arg}'")


def load_and_guard_eval_seeds(
    seed_path: str | Path,
    *,
    expected_split: str,
    calib_sibling_path: str | Path | None = None,
) -> dict[str, Any]:
    """Guard 3：强校验评测种子仅来自 test 或 ood_unreachable，且与 calib 物理无交集。"""
    p = Path(seed_path)
    if "calib" in p.name.lower():
        raise PermissionError(f"Guard 3 拦截：run_eval 严禁加载校准集种子 '{p}'")
    data = json.loads(p.read_text(encoding="utf-8"))
    actual_split = _canonical_split_name(str(data.get("split", "")))
    want_split = _canonical_split_name(expected_split)
    if actual_split == "calib" or actual_split != want_split:
        raise PermissionError(f"Guard 3 拦截：'{p}' 的 split='{actual_split}' 与期望 '{want_split}' 不符")

    import hashlib

    calc_sha = hashlib.sha256(
        json.dumps([int(s) for s in data["seeds"]], separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if data.get("sha256") != calc_sha:
        raise ValueError(f"种子清单 SHA-256 校验失败: {p}")

    if calib_sibling_path is not None and Path(calib_sibling_path).is_file():
        calib_data = json.loads(Path(calib_sibling_path).read_text(encoding="utf-8"))
        overlap = set(int(s) for s in calib_data["seeds"]) & set(int(s) for s in data["seeds"])
        if overlap:
            raise PermissionError(f"Guard 3 拦截：校准集与评测集存在泄露交集: {sorted(overlap)}")
    return data


def load_and_guard_frozen_playbook(playbook_arg: str | None, *, group: str) -> tuple[dict[str, Any] | None, str | None]:
    """Guard 3 & 4：G1 不加载手册；G2/G3/G4 必须加载 frozen=true 且通过 Linter 的只读手册。"""
    if group in ("G1_frozen_dp", "G1_base_frozen"):
        return None, None
    if not playbook_arg or playbook_arg.lower() == "none":
        raise ValueError(f"实验组 {group} 必须通过 --playbook 提供冻结 Playbook JSON")
    p = Path(playbook_arg)
    if not p.is_file():
        raise FileNotFoundError(f"Playbook 文件不存在: {p}")
    pb = json.loads(p.read_text(encoding="utf-8"))
    assert_valid_playbook(pb, require_frozen=True)
    return pb, compute_playbook_sha256(pb)


def group_control_policy(group: str) -> tuple[bool, HandoffMode, bool]:
    """返回 (enable_recovery, handoff_mode, use_vlm)。"""
    if group in ("G1_frozen_dp", "G1_base_frozen"):
        return False, "hard_cut", False
    if group in ("G2_static_blind_hardcut", "G3_calibrated_hardcut", "G3_calib_typed_hardcut"):
        return True, "hard_cut", True
    if group in ("G4_calibrated_inpainting", "G4_calib_typed_inpainting"):
        return True, "inpainting", True
    if group == "G4_no_vlm_ablation":
        return True, "inpainting", False
    raise ValueError(f"未知实验组: {group}")


def _save_mp4(frames: list[np.ndarray], out_path: Path, fps: int = 20) -> None:
    if not frames:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    import imageio.v2 as imageio

    with imageio.get_writer(str(out_path), fps=fps) as writer:
        for fr in frames:
            writer.append_data(fr)


def run_single_episode(
    *,
    task_name: str,
    group: str,
    split: str,
    seed: int,
    budgeted_env: BudgetedEnvWrapper,
    dp_runner: Any,
    detector: DualSourceAnomalyDetector | None,
    router: PlaybookRouter | None,
    vlm_client: Any | None,
    ik_gate: IKSafetyGate | None,
    prim_planner: UniversalPrimitivePlanner | None,
    handoff_ctrl: HandoffController | None,
    calibration_cfg: dict[str, Any],
    playbook_sha256: str | None,
    vram_monitor: VRAMMonitor,
    record_video: bool = False,
    policy_type: str = "dp",
    seeds_sha256: str | None = None,
) -> tuple[dict[str, Any], list[np.ndarray]]:
    """执行单回合严格隔离评测，返回符合 mvp_spec_for_ai_v1_2.md 4.2 节的记录字典。"""
    enable_recovery, handoff_mode, _ = group_control_policy(group)
    reset_episode_rng(seed)
    vram_monitor.reset()

    obs = budgeted_env.reset(seed=seed)
    hooks = budgeted_env.clean_env.get_privileged_eval_hooks()
    if split == "ood_unreachable":
        hooks.place_unreachable_ood(seed, calibration_cfg)
        obs = budgeted_env.clean_env.get_clean_obs(step_idx=0)
        budgeted_env.last_obs = obs

    dp_runner.reset_episode(obs)
    if detector is not None:
        detector.reset()
    if router is not None:
        router.reset()

    frames: list[np.ndarray] = [obs["rgb_head"].copy()] if record_video else []
    success = False
    aborted_safely = False
    abort_reason: str | None = None
    num_triggers = 0
    trigger_types: list[str] = []
    vlm_calls_total = 0
    physical_veto_hits = 0
    secondary_collisions = 0
    s2_latencies: list[float] = []
    s2_decision_latencies: list[float] = []
    s2_grounding_2d_latencies: list[float] = []
    grounding_2d_calls_total = 0
    runtime_error: str | None = None

    # 跟踪每次交接后的 30 步存活与交接时刻索引
    handoff_steps: list[int] = []
    handoff_survived_flags: list[bool] = []
    pending_handoff_step: int | None = None

    first_step = True
    just_handed_off = False
    last_action: np.ndarray | None = None
    dt_sec = float(calibration_cfg.get("control_dt_sec", 0.04))

    while not budgeted_env.budget.exhausted:
        act, started_chunk = dp_runner.get_next_action(obs, already_pushed=(first_step or just_handed_off))
        first_step = False
        just_handed_off = False
        last_action = act

        obs, exhausted, _ = budgeted_env.step(act, source="dp")
        if record_video:
            frames.append(obs["rgb_head"].copy())
        if hooks.has_secondary_collision():
            secondary_collisions += 1

        if pending_handoff_step is not None:
            if (budgeted_env.budget.total_steps - pending_handoff_step) >= 30:
                handoff_survived_flags.append(True)
                pending_handoff_step = None

        if hooks.is_success():
            success = True
            if pending_handoff_step is not None:
                handoff_survived_flags.append(True)
                pending_handoff_step = None
            break
        if exhausted:
            if pending_handoff_step is not None:
                handoff_survived_flags.append(False)
                pending_handoff_step = None
            break

        if not enable_recovery or detector is None or router is None or ik_gate is None or prim_planner is None or handoff_ctrl is None:
            continue

        sigma_dp = None
        if started_chunk and detector.should_check_dp_variance(dp_runner.chunk_cycle_idx):
            _, sigma_dp = dp_runner.sample_action_chunks(n_samples=detector.n_var_samples)

        anom = detector.update(obs, last_action_14d=last_action, sigma_dp=sigma_dp)
        hold_state = detector.get_steady_hold_state()
        if budgeted_env.budget.total_steps % 10 == 0:
            router.sync_stage(obs, vlm_client=None, steady_hold_state=hold_state, eval_visual=False)
        if not anom.triggered or anom.anomaly_type is None:
            continue

        # 若在交接后 30 步窗口内再次触发异常 -> 判定该次交接 30 步未存活
        if pending_handoff_step is not None:
            handoff_survived_flags.append(False)
            pending_handoff_step = None

        num_triggers += 1
        trigger_types.append(str(anom.anomaly_type))
        route = router.route(
            anomaly_type=anom.anomaly_type,
            clean_obs=obs,
            vlm_client=vlm_client,
            override_handoff_mode=handoff_mode,
            steady_hold_state=hold_state,
            kinematics=budgeted_env.kinematics,
            auto_sync_stage=True,
        )
        s2_latencies.append(float(route.latency_ms))
        s2_decision_latencies.append(float(route.decision_latency_ms))
        g_calls = int(route.grounding_2d_calls)
        grounding_2d_calls_total += g_calls
        if g_calls > 0:
            s2_grounding_2d_latencies.append(float(route.grounding_2d_latency_ms))
        vlm_calls_total += int(route.vlm_calls_count)
        physical_veto_hits += int(route.physical_veto_hits)
        vram_monitor.sample("after_s2_route")

        if route.safe_abort:
            aborted_safely = True
            abort_reason = route.abort_reason or "router_safe_abort"
            break

        table_z_est = estimate_table_z_from_depth(
            obs["depth_head"],
            obs["cam_intrinsics_head"],
            obs["cam_extrinsics_head"],
            fallback_table_z=float(calibration_cfg.get("table_z", 0.74)),
        )
        prim_tail_actions: list[np.ndarray] = []
        prim_aborted = False

        for bound_step in route.bound_actions:
            ctx = PrimitiveContext(
                kinematics=budgeted_env.kinematics,
                ik_gate=ik_gate,
                calibration=calibration_cfg,
                ee_pose_left=obs["ee_pose_left"],
                ee_pose_right=obs["ee_pose_right"],
                table_z_estimate=table_z_est,
            )
            plan = prim_planner.plan_single(
                bound_step.primitive,
                bound_step.args,
                qpos_curr=obs["qpos_14d"],
                ctx=ctx,
            )
            if not plan.feasible or plan.safe_abort:
                aborted_safely = True
                abort_reason = plan.reason_code
                prim_aborted = True
                break

            def _on_prim_step(step_obs: dict[str, Any], _a: np.ndarray) -> None:
                nonlocal secondary_collisions
                # 关键：原语执行期间每步持续压入真实观测队列（G4 inpainting 不断流；G2/G3 交接时会清空重填）
                dp_runner.push_obs(step_obs)
                if record_video:
                    frames.append(step_obs["rgb_head"].copy())
                if hooks.has_secondary_collision():
                    secondary_collisions += 1

            exec_sum = budgeted_env.execute_trajectory(
                plan.traj,
                source="primitive",
                on_step_obs=_on_prim_step,
                stop_check_fn=hooks.is_success,
            )
            obs = exec_sum.last_obs
            prim_tail_actions.extend(exec_sum.executed_actions)
            if hooks.is_success():
                success = True
                break
            if exec_sum.budget_exhausted:
                break

        if success or prim_aborted or budgeted_env.budget.exhausted:
            break

        # 执行 hard_cut 或 inpainting 交接回冻结 DP
        if prim_tail_actions:
            handoff_t = budgeted_env.budget.total_steps
            handoff_ctrl.handoff_to_dp(
                dp_runner,
                post_recovery_obs=obs,
                primitive_tail_actions=prim_tail_actions,
            )
            handoff_steps.append(handoff_t)
            pending_handoff_step = handoff_t
            detector.on_handoff()
            just_handed_off = True

    budgeted_env.budget.check_invariant()
    peak_vram_gb = round(float(vram_monitor.sample("episode_end")), 3)

    peak_acc = 0.0
    if handoff_steps:
        peak_acc = max(
            compute_peak_handoff_acc(budgeted_env.qpos_trace, t_h, dt_sec=dt_sec)
            for t_h in handoff_steps
        )

    survived_30: bool | None = None
    if handoff_steps:
        survived_30 = bool(handoff_survived_flags) and all(handoff_survived_flags)

    avg_lat_ms = round(float(np.mean(s2_latencies)), 2) if s2_latencies else 0.0
    p95_lat_ms = round(float(np.percentile(s2_latencies, 95)), 2) if s2_latencies else 0.0
    avg_dec_lat_ms = round(float(np.mean(s2_decision_latencies)), 2) if s2_decision_latencies else 0.0
    p95_dec_lat_ms = round(float(np.percentile(s2_decision_latencies, 95)), 2) if s2_decision_latencies else 0.0
    avg_g2d_lat_ms = round(float(np.mean(s2_grounding_2d_latencies)), 2) if s2_grounding_2d_latencies else 0.0
    p95_g2d_lat_ms = round(float(np.percentile(s2_grounding_2d_latencies, 95)), 2) if s2_grounding_2d_latencies else 0.0
    prim_steps = int(budgeted_env.budget.primitive_steps)
    effective_recovery = bool(success and num_triggers > 0 and prim_steps > 0)
    is_clean_sanity = _canonical_split_name(split) == "clean_sanity"
    non_recovery_drift = bool((not is_clean_sanity) and enable_recovery and success and num_triggers == 0 and prim_steps == 0)

    record = {
        "task": task_name,
        "policy_type": str(policy_type),
        "group": group,
        "split": split,
        "seed": int(seed),
        "ckpt_sha256": dp_runner.ckpt_sha256,
        "dp_ckpt_sha256": dp_runner.ckpt_sha256,
        "playbook_sha256": playbook_sha256,
        "seeds_sha256": seeds_sha256,
        "success": bool(success),
        "effective_recovery_success": effective_recovery,
        "non_recovery_drift_success": non_recovery_drift,
        "safe_abort": bool(aborted_safely),
        "aborted_safely": bool(aborted_safely),
        "abort_reason": abort_reason,
        "total_steps": int(budgeted_env.budget.total_steps),
        "dp_steps": int(budgeted_env.budget.dp_steps),
        "primitive_steps": prim_steps,
        "max_steps": int(budgeted_env.max_steps),
        "num_triggers": int(num_triggers),
        "trigger_types": trigger_types,
        "vlm_calls_total": int(vlm_calls_total),
        "physical_veto_hits": int(physical_veto_hits),
        "mean_route_latency_ms": avg_lat_ms,
        "p95_route_latency_ms": p95_lat_ms,
        "mean_decision_latency_ms": avg_dec_lat_ms,
        "p95_decision_latency_ms": p95_dec_lat_ms,
        "mean_grounding_2d_latency_ms": avg_g2d_lat_ms,
        "p95_grounding_2d_latency_ms": p95_g2d_lat_ms,
        "grounding_2d_calls_total": int(grounding_2d_calls_total),
        "avg_system2_latency_ms": avg_lat_ms,
        "survival_at_30": survived_30,
        "handoff_30step_survived": survived_30,
        "peak_handoff_acc_rad_s2": round(float(peak_acc), 4),
        "peak_vram_gb": peak_vram_gb,
        "secondary_collision_count": int(secondary_collisions),
        "runtime_error": runtime_error,
    }
    return record, frames


def main() -> int:
    parser = argparse.ArgumentParser(description="Recovery MVP v1.3 统一隔离评测入口（mvp_spec_for_ai_v1_3.md 4.2 节）")
    parser.add_argument("--task", type=str, required=True)
    parser.add_argument("--policy_type", type=str, default="dp", choices=["dp", "dp3"])
    parser.add_argument("--group", type=str, required=True, choices=list(VALID_GROUPS))
    parser.add_argument("--split", type=str, required=True, choices=list(VALID_EVAL_SPLITS))
    parser.add_argument("--env_mode", type=str, default=None, choices=["demo_clean", "demo_randomized"])
    parser.add_argument("--playbook", type=str, default="none")
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--dp_ckpt", "--ckpt", dest="dp_ckpt", type=str, required=True)
    parser.add_argument("--robotwin_root", type=str, required=True)
    parser.add_argument("--seeds_file", type=str, default=None)
    parser.add_argument("--stage0", action="store_true", help="读取 stage0 种子测试清单")
    parser.add_argument("--vlm_model_path", type=str, default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--quantization", type=str, default="bnb_nf4", choices=["bnb_nf4", "awq_marlin"])
    parser.add_argument("--detector_params", type=str, default=None, help="已标定的 calibrated_detector_params.json 路径")
    parser.add_argument("--tau_var", type=float, default=None)
    parser.add_argument("--save_videos", type=int, default=4, help="最多保存多少条代表性对比 MP4")
    parser.add_argument("--min_free_vram_gb", type=float, default=16.0)
    args = parser.parse_args()

    constants = yaml.safe_load((REPO_ROOT / "recovery_mvp/configs/constants.yaml").read_text(encoding="utf-8"))
    tasks_cfg = yaml.safe_load((REPO_ROOT / "recovery_mvp/configs/tasks_mvp.yaml").read_text(encoding="utf-8"))
    task_name, task_info = resolve_task_entry(args.task, tasks_cfg)
    max_steps = int(task_info["max_steps"])

    # Guard 5: 共享显卡显存预检
    try:
        enforce_gpu_preflight(min_free_vram_gb=args.min_free_vram_gb, allowed_gpu_ids=(0, 1))
    except GPUGuardError as exc:
        print(f"[GPU_GUARD_BLOCKED] {exc}", file=sys.stderr)
        return 2

    # Guard 3: 强制只读测试/零误伤/不可达种子校验 + 严禁加载 calib
    use_stage0 = bool(args.stage0 or args.split.startswith("stage0_"))
    split_section = task_info["stage0_splits" if use_stage0 else "stage1_splits"]
    canon_split = _canonical_split_name(args.split)
    if args.seeds_file:
        seed_path = Path(args.seeds_file)
    else:
        if canon_split == "test":
            key = "test_file"
        elif canon_split == "clean_sanity":
            key = "clean_sanity_file"
        else:
            key = "ood_unreachable_file"
        seed_path = REPO_ROOT / split_section[key]
    calib_sibling = REPO_ROOT / split_section["calib_file"]
    seed_doc = load_and_guard_eval_seeds(seed_path, expected_split=args.split, calib_sibling_path=calib_sibling)
    env_mode = args.env_mode or str(seed_doc.get("env_mode") or split_section.get("env_mode") or "demo_randomized")

    # Guard 3 & 4: 强校验只读冻结 Playbook
    playbook, pb_sha = load_and_guard_frozen_playbook(args.playbook, group=args.group)
    enable_recovery, handoff_mode, use_vlm = group_control_policy(args.group)

    dp_runner = build_frozen_policy_runner(
        policy_type=args.policy_type,
        ckpt_path=args.dp_ckpt,
        robotwin_root=args.robotwin_root,
        constants=constants,
        require_ema=True,
    )
    tau_var_val = 0.12 if args.tau_var is None else float(args.tau_var)
    if args.detector_params:
        det_doc = load_detector_params(args.detector_params, expected_ckpt_sha256=dp_runner.ckpt_sha256)
        tau_var_val = float(det_doc["tau_var"])

    vlm_client = None
    if enable_recovery and use_vlm:
        from recovery_mvp.system2.qwen3b_client import Qwen3BClient

        vlm_client = Qwen3BClient(model_id=args.vlm_model_path, quantization=args.quantization, lazy_load=False)

    ad_cfg = constants.get("system2", {}).get("anomaly_detector", {})
    detector = DualSourceAnomalyDetector.from_constants(constants, tau_var=tau_var_val) if enable_recovery else None
    router = (
        PlaybookRouter(
            playbook,
            require_frozen=True,
            use_vlm=use_vlm,
            table_z=float(constants["robot_calibration"]["table_z"]),
            d_empty_default_m=float(ad_cfg.get("d_empty_default_m", 0.005)),
            fk_ee_crop_ratio=float(constants.get("system2", {}).get("fk_ee_crop_ratio", 0.45)),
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

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "episodes.jsonl"
    vram_monitor = VRAMMonitor(
        warning_gb=float(constants["gpu_guard"]["online_vram_warning_gb"]),
        target_max_gb=float(constants["gpu_guard"]["online_vram_target_max_gb"]),
    )

    clean_env = CleanObsWrapper(
        robotwin_root=args.robotwin_root,
        task_name=task_name,
        env_mode=env_mode,
        max_steps=max_steps,
    )
    b_env = BudgetedEnvWrapper(clean_env, max_steps=max_steps)

    saved_vids = 0
    try:
        for idx, seed in enumerate(seed_doc["seeds"]):
            rec_vid = saved_vids < int(args.save_videos)
            rec, frames = run_single_episode(
                task_name=task_name,
                group=args.group,
                split=args.split,
                seed=int(seed),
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
                record_video=rec_vid,
                policy_type=args.policy_type,
                seeds_sha256=str(seed_doc.get("sha256")),
            )
            with jsonl_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if rec_vid and frames:
                _save_mp4(frames, out_dir / "videos" / f"{args.group}_{args.split}_seed{seed}.mp4")
                saved_vids += 1
            print(
                f"[{args.group}] {task_name}/{args.split} seed={seed} ({idx + 1}/{len(seed_doc['seeds'])}) "
                f"success={rec['success']} eff_rec={rec['effective_recovery_success']} drift={rec['non_recovery_drift_success']} "
                f"safe_abort={rec['aborted_safely']} steps={rec['total_steps']}/{max_steps} "
                f"veto={rec['physical_veto_hits']} vlm={rec['vlm_calls_total']} "
                f"acc={rec['peak_handoff_acc_rad_s2']:.2f} "
                f"dec_lat={rec['mean_decision_latency_ms']:.1f}ms g2d_lat={rec['mean_grounding_2d_latency_ms']:.1f}ms "
                f"(g2d_calls={rec['grounding_2d_calls_total']}) tot_lat={rec['mean_route_latency_ms']:.1f}ms "
                f"vram={rec['peak_vram_gb']:.2f}GB"
            )
    finally:
        b_env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
