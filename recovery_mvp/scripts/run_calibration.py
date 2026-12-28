#!/usr/bin/env python3
"""Guard 3 物理隔离校准流水线（run_calibration.py）。

职责与强红线（mvp_spec_for_ai.md 2.3 & 5 节）：
1. mine-seeds：在 demo_randomized 下运行冻结 G1_frozen_dp 筛出 30 个必败种子（Stage 0）或 65 个种子（Stage 1），
   一次性切分为互不相交的 *_calib.json 与 *_test.json（含 SHA-256），强断言 set(calib) & set(test) == set()；
2. compile-g2：仅以任务文字 + 1 张初始图运行 AgentChordAdaptedCompiler，产出并冻结 agentchord_static.json；
3. calibrate：严禁读取任何 *_test.json 或 *_ood_unreachable.json！
   - 仅从 DP 训练集提取合法关键帧 -> 编译 Gen 0 (playbook_gen0.json)；
   - 仅在 *_calib.json 上运行最多 2 轮失败收集 -> 交给 Gemini 4 Neon (Medium) 生成通用规则补丁；
   - 经 patch_validator 强拦截硬编码坐标 -> 冻结产出 playbook_genK.json (frozen=true + SHA256)。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from recovery_mvp.env_wrapper.budgeted_env_wrapper import BudgetedEnvWrapper
from recovery_mvp.env_wrapper.clean_obs_wrapper import CleanObsWrapper
from recovery_mvp.system1.frozen_dp_runner import FrozenDPRunner
from recovery_mvp.system1.ik_safety_gate import IKSafetyGate
from recovery_mvp.system1.inpainting_handoff import HandoffController
from recovery_mvp.system1.universal_primitives import PrimitiveContext, UniversalPrimitivePlanner
from recovery_mvp.system2.anomaly_detector import DualSourceAnomalyDetector, calibrate_tau_var_from_demos
from recovery_mvp.system2.playbook_router import PlaybookRouter
from recovery_mvp.system3.agentchord_adapted import AgentChordAdaptedCompiler
from recovery_mvp.system3.compiler_neon import FailureSlice, System3Compiler
from recovery_mvp.system3.demo_keyframe_extractor import extract_demo_keyframes_from_hdf5_dir
from recovery_mvp.vram_guard import GPUGuardError, enforce_gpu_preflight


def resolve_task_name(task_arg: str, tasks_cfg: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    tasks = tasks_cfg.get("tasks", {})
    if task_arg in tasks:
        return task_arg, tasks[task_arg]
    for canonical, info in tasks.items():
        if info.get("alias") == task_arg:
            return canonical, info
    raise KeyError(f"未在 tasks_mvp.yaml 中找到任务 '{task_arg}'（已注册: {sorted(tasks.keys())}）")


def compute_seeds_sha256(seeds: Sequence[int]) -> str:
    canonical = json.dumps([int(s) for s in seeds], separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def save_seed_manifest(
    path: str | Path,
    *,
    task: str,
    split: str,
    env_mode: str,
    seeds: Sequence[int],
    readonly: bool = False,
) -> dict[str, Any]:
    seed_list = [int(s) for s in seeds]
    if len(seed_list) != len(set(seed_list)):
        raise ValueError(f"种子列表存在重复: {seed_list}")
    payload = {
        "task": str(task),
        "split": str(split),
        "env_mode": str(env_mode),
        "count": len(seed_list),
        "seeds": seed_list,
        "sha256": compute_seeds_sha256(seed_list),
        "readonly": bool(readonly),
    }
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


def load_seed_manifest(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    data = json.loads(p.read_text(encoding="utf-8"))
    expected = compute_seeds_sha256(data["seeds"])
    if data.get("sha256") != expected:
        raise ValueError(f"种子清单 SHA-256 校验失败: {p} (recorded={data.get('sha256')}, actual={expected})")
    return data


def split_and_lock_seeds(
    *,
    task: str,
    env_mode: str,
    failed_seeds: Sequence[int],
    calib_count: int,
    test_count: int,
    calib_path: str | Path,
    test_path: str | Path,
    ood_seeds: Sequence[int] | None = None,
    ood_path: str | Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """一次性切分并锁死互不相交的校准集与只读测试集（Guard 3）。"""
    uniq = list(dict.fromkeys(int(s) for s in failed_seeds))
    need = int(calib_count) + int(test_count)
    if len(uniq) < need:
        raise ValueError(f"筛出的失败种子不足: 需要 {need} 个（{calib_count}+{test_count}），当前仅 {len(uniq)} 个")

    calib_seeds = uniq[: int(calib_count)]
    test_seeds = uniq[int(calib_count) : need]
    assert set(calib_seeds).isdisjoint(set(test_seeds)), "Guard 3 违背: calib 与 test 存在交集"

    if ood_seeds is not None:
        ood_set = set(int(s) for s in ood_seeds)
        assert set(calib_seeds).isdisjoint(ood_set), "Guard 3 违背: calib 与 ood_unreachable 存在交集"
        assert set(test_seeds).isdisjoint(ood_set), "Guard 3 违背: test 与 ood_unreachable 存在交集"
        if ood_path is not None:
            save_seed_manifest(ood_path, task=task, split="ood_unreachable", env_mode="demo_clean_ood_unreachable", seeds=list(ood_seeds), readonly=True)

    c_doc = save_seed_manifest(calib_path, task=task, split="calib", env_mode=env_mode, seeds=calib_seeds, readonly=False)
    t_doc = save_seed_manifest(test_path, task=task, split="test", env_mode=env_mode, seeds=test_seeds, readonly=True)
    return c_doc, t_doc


def assert_is_calib_seed_file(seed_path: str | Path) -> dict[str, Any]:
    """Guard 3：run_calibration 严禁触碰任何 test 或 ood_unreachable 种子文件。"""
    p = Path(seed_path)
    name_low = p.name.lower()
    if "test" in name_low or "ood" in name_low or "calib" not in name_low:
        raise PermissionError(f"Guard 3 拦截：run_calibration 仅允许读取 *_calib.json，拒绝 '{p}'")
    doc = load_seed_manifest(p)
    if str(doc.get("split", "")).lower() != "calib":
        raise PermissionError(f"Guard 3 拦截：文件 '{p}' 的 split={doc.get('split')}，必须为 'calib'")
    return doc


def _run_calibration_episode_collect_slice(
    *,
    budgeted_env: BudgetedEnvWrapper,
    dp_runner: FrozenDPRunner,
    detector: DualSourceAnomalyDetector,
    router: PlaybookRouter,
    vlm_client: Any,
    ik_gate: IKSafetyGate,
    prim_planner: UniversalPrimitivePlanner,
    handoff_ctrl: HandoffController,
    calibration_cfg: dict[str, Any],
    seed: int,
) -> tuple[bool, FailureSlice | None]:
    obs = budgeted_env.reset(seed=seed)
    hooks = budgeted_env.clean_env.get_privileged_eval_hooks()
    dp_runner.reset_episode(obs)
    detector.reset()
    router.reset()

    last_frames: list[np.ndarray] = [obs["rgb_head"].copy()]
    last_anomaly = "timeout"
    exit_reason = "max_steps_reached"
    first_step = True
    last_action: np.ndarray | None = None

    while not budgeted_env.budget.exhausted:
        act, started_chunk = dp_runner.get_next_action(obs, already_pushed=first_step)
        first_step = False
        last_action = act
        obs, exhausted, _ = budgeted_env.step(act, source="dp")
        if budgeted_env.budget.total_steps % 20 == 0:
            last_frames = (last_frames + [obs["rgb_head"].copy()])[-4:]
        if hooks.is_success():
            return True, None
        if exhausted:
            break

        sigma_dp = None
        if started_chunk and detector.should_check_dp_variance(dp_runner.chunk_cycle_idx):
            _, sigma_dp = dp_runner.sample_action_chunks(n_samples=detector.n_var_samples)

        anom = detector.update(obs, last_action_14d=last_action, sigma_dp=sigma_dp)
        hold_state = detector.get_steady_hold_state()
        if budgeted_env.budget.total_steps % 10 == 0:
            router.sync_stage(obs, vlm_client=None, steady_hold_state=hold_state, eval_visual=False)
        if not anom.triggered or anom.anomaly_type is None:
            continue

        last_anomaly = anom.anomaly_type
        last_frames = (last_frames + [obs["rgb_head"].copy()])[-4:]
        router.sync_stage(obs, vlm_client=vlm_client, steady_hold_state=hold_state, eval_visual=True)
        route = router.route(
            anomaly_type=anom.anomaly_type,
            clean_obs=obs,
            vlm_client=vlm_client,
            steady_hold_state=hold_state,
            kinematics=budgeted_env.kinematics,
            auto_sync_stage=False,
        )
        if route.safe_abort:
            exit_reason = f"safe_abort:{route.abort_reason}"
            break

        prim_tail: list[np.ndarray] = []
        aborted = False
        for step_act in route.bound_actions:
            ctx = PrimitiveContext(
                kinematics=budgeted_env.kinematics,
                ik_gate=ik_gate,
                calibration=calibration_cfg,
                ee_pose_left=obs["ee_pose_left"],
                ee_pose_right=obs["ee_pose_right"],
            )
            plan = prim_planner.plan_single(step_act.primitive, step_act.args, qpos_curr=obs["qpos_14d"], ctx=ctx)
            if not plan.feasible or plan.safe_abort:
                exit_reason = f"ik_safe_abort:{plan.reason_code}"
                aborted = True
                break
            summary = budgeted_env.execute_trajectory(
                plan.traj,
                source="primitive",
                on_step_obs=lambda step_obs, _a: dp_runner.push_obs(step_obs),
                stop_check_fn=hooks.is_success,
            )
            obs = summary.last_obs
            prim_tail.extend(summary.executed_actions)
            if hooks.is_success():
                return True, None
            if summary.budget_exhausted:
                break
        if aborted or budgeted_env.budget.exhausted:
            break
        if prim_tail:
            handoff_ctrl.handoff_to_dp(dp_runner, post_recovery_obs=obs, primitive_tail_actions=prim_tail)
            detector.on_handoff()
            first_step = True

    fslice = FailureSlice(
        seed=seed,
        stage_id=str(router.current_stage["stage_id"]),
        anomaly_type=last_anomaly,
        exit_reason=exit_reason,
        step_idx=budgeted_env.budget.total_steps,
        frames_rgb=last_frames[-3:],
        summary_text=(
            f"seed={seed}, stage={router.current_stage['stage_id']}, anomaly={last_anomaly}, "
            f"exit={exit_reason}, steps={budgeted_env.budget.total_steps}/{budgeted_env.max_steps}"
        ),
    )
    return False, fslice


def calibrate_and_save_tau_var(
    *,
    policy_runner: Any,
    demo_clean_obs_sequences: Sequence[Sequence[dict[str, Any]]],
    out_path: str | Path,
    task_name: str,
    policy_type: str,
    quantile: float = 0.95,
    multiplier: float = 1.25,
    n_samples: int = 4,
    frames_per_demo: int = 6,
) -> dict[str, Any]:
    """仅利用冻结底座的合法训练演示统计标定 tau_var，写盘并绑定 ckpt_sha256（Guard 3 零测试泄露）。"""
    sigmas: list[float] = []
    for ep_obs in demo_clean_obs_sequences:
        T = len(ep_obs)
        if T == 0:
            continue
        idxs = sorted(set(int(round(p * (T - 1))) for p in np.linspace(0.05, 0.90, num=max(1, frames_per_demo))))
        policy_runner.reset_episode(ep_obs[0])
        cur = 0
        for target_i in idxs:
            while cur < target_i:
                cur += 1
                policy_runner.push_obs(ep_obs[cur])
            _, sig = policy_runner.sample_action_chunks(n_samples=n_samples)
            if np.isfinite(sig):
                sigmas.append(float(sig))

    tau_var = calibrate_tau_var_from_demos(sigmas, quantile=quantile, multiplier=multiplier)
    payload = {
        "schema_version": "1.2",
        "task": str(task_name),
        "policy_type": str(policy_type),
        "ckpt_sha256": str(policy_runner.ckpt_sha256),
        "num_demos": len(demo_clean_obs_sequences),
        "num_samples": len(sigmas),
        "quantile": float(quantile),
        "multiplier": float(multiplier),
        "sigma_dp_median": round(float(np.median(sigmas)), 6),
        "sigma_dp_q95": round(float(np.quantile(sigmas, quantile)), 6),
        "tau_var": round(float(tau_var), 6),
    }
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


def _load_demo_clean_obs_from_hdf5_dir(
    raw_demo_dir: str | Path,
    *,
    max_episodes: int = 20,
) -> list[list[dict[str, Any]]]:
    """从合法 demo_clean HDF5 目录读取用于 tau_var 标定的合法观测序列（零特权读取）。"""
    import glob
    import h5py
    from recovery_mvp.system3.demo_keyframe_extractor import _decode_rgb_frame

    demo_dir = Path(raw_demo_dir)
    data_subdir = demo_dir / "data" if (demo_dir / "data").is_dir() else demo_dir
    files = sorted(glob.glob(str(data_subdir / "episode_*.hdf5")))[: int(max_episodes)]
    if not files:
        raise FileNotFoundError(f"在 {data_subdir} 下未找到任何 episode_*.hdf5 训练演示")

    seqs: list[list[dict[str, Any]]] = []
    for fp in files:
        with h5py.File(fp, "r") as f:
            if "joint_action" in f and "vector" in f["joint_action"]:
                q = np.asarray(f["joint_action"]["vector"], dtype=np.float64)
            elif "state" in f and isinstance(f["state"], h5py.Group):
                st = f["state"]
                la = np.asarray(st["left_arm_joint_states"], dtype=np.float64)
                lg = np.asarray(st["left_ee_joint_states"], dtype=np.float64).reshape(la.shape[0], -1)
                ra = np.asarray(st["right_arm_joint_states"], dtype=np.float64)
                rg = np.asarray(st["right_ee_joint_states"], dtype=np.float64).reshape(ra.shape[0], -1)
                q = np.concatenate([la, lg, ra, rg], axis=-1)
            else:
                continue

            T = int(q.shape[0])
            # 仅抽取关键采样帧（首帧 + 6 处进度点及其前一帧以覆盖 n_obs_steps=2）加速 I/O
            pivots = sorted(set([0] + [int(round(p * (T - 1))) for p in np.linspace(0.05, 0.90, num=6)]))
            need_idx = sorted({max(0, i - 1) for i in pivots} | set(pivots))

            has_obs = "observation" in f and "head_camera" in f["observation"]
            has_vis = "vision" in f and "cam_head" in f["vision"]
            ep_obs: list[dict[str, Any]] = []
            for t in need_idx:
                item: dict[str, Any] = {
                    "qpos_14d": q[t],
                    "step_idx": int(t),
                    "max_steps": T,
                    "gripper_opening_left": float(q[t, 6]),
                    "gripper_opening_right": float(q[t, 13]),
                    "ee_pose_left": np.zeros(7, dtype=np.float64),
                    "ee_pose_right": np.zeros(7, dtype=np.float64),
                }
                if has_obs:
                    ob = f["observation"]
                    hc = ob["head_camera"]
                    item["rgb_head"] = _decode_rgb_frame(hc["rgb"][t])
                    if "depth" in hc:
                        d = np.asarray(hc["depth"][t], dtype=np.float32)
                        if np.isfinite(d).any() and float(np.nanmax(d)) > 20.0:
                            d = d / 1000.0
                        item["depth_head"] = d
                    if "intrinsic_cv" in hc:
                        item["cam_intrinsics_head"] = np.asarray(hc["intrinsic_cv"][t], dtype=np.float64)
                    if "extrinsic_cv" in hc:
                        item["cam_extrinsics_head"] = np.asarray(hc["extrinsic_cv"][t], dtype=np.float64)
                    item["rgb_left_wrist"] = (
                        _decode_rgb_frame(ob["left_camera"]["rgb"][t])
                        if "left_camera" in ob and "rgb" in ob["left_camera"]
                        else item["rgb_head"]
                    )
                    item["rgb_right_wrist"] = (
                        _decode_rgb_frame(ob["right_camera"]["rgb"][t])
                        if "right_camera" in ob and "rgb" in ob["right_camera"]
                        else item["rgb_head"]
                    )
                elif has_vis:
                    vis = f["vision"]
                    ch = vis["cam_head"]
                    item["rgb_head"] = _decode_rgb_frame(ch["colors"][t])
                    if "depths" in ch:
                        d = np.asarray(ch["depths"][t], dtype=np.float32)
                        if np.isfinite(d).any() and float(np.nanmax(d)) > 20.0:
                            d = d / 1000.0
                        item["depth_head"] = d
                    item["rgb_left_wrist"] = (
                        _decode_rgb_frame(vis["cam_left_wrist"]["colors"][t])
                        if "cam_left_wrist" in vis
                        else item["rgb_head"]
                    )
                    item["rgb_right_wrist"] = (
                        _decode_rgb_frame(vis["cam_right_wrist"]["colors"][t])
                        if "cam_right_wrist" in vis
                        else item["rgb_head"]
                    )
                if "pointcloud" in f:
                    item["demo_pointcloud"] = np.asarray(f["pointcloud"][t], dtype=np.float32)
                ep_obs.append(item)
            if ep_obs:
                seqs.append(ep_obs)
    return seqs


def main() -> int:
    parser = argparse.ArgumentParser(description="Guard 3 种子切分、tau_var 标定、AgentChord G2 编译与验证集校准脚本")
    parser.add_argument("--mode", type=str, required=True, choices=["mine-seeds", "compile-g2", "calibrate", "calibrate-tau-var"])
    parser.add_argument("--task", type=str, default="stack_blocks_two")
    parser.add_argument("--policy_type", type=str, default="dp", choices=["dp", "dp3"])
    parser.add_argument("--stage", type=int, default=0, choices=[0, 1])
    parser.add_argument("--robotwin_root", type=str, required=True)
    parser.add_argument("--dp_ckpt", "--ckpt", dest="dp_ckpt", type=str, default=None)
    parser.add_argument("--raw_demo_dir", type=str, default=None, help="底座训练 demo_clean 原始 HDF5 目录（用于合法关键帧与 tau_var 标定）")
    parser.add_argument("--calib_seeds", type=str, default=None, help="已锁定的 *_calib.json 路径")
    parser.add_argument("--detector_params", type=str, default=None, help="已标定的 calibrated_detector_params.json 路径")
    parser.add_argument("--playbook_subdir", type=str, default="v1_2", help="手册版本子目录（默认 v1_2）")
    parser.add_argument("--vlm_model_path", type=str, default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--quantization", type=str, default="bnb_nf4", choices=["bnb_nf4", "awq_marlin"])
    parser.add_argument("--seed_scan_start", type=int, default=1000)
    parser.add_argument("--max_seed_scan", type=int, default=200)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--min_free_vram_gb", type=float, default=16.0)
    args = parser.parse_args()

    constants = yaml.safe_load((REPO_ROOT / "recovery_mvp/configs/constants.yaml").read_text(encoding="utf-8"))
    tasks_cfg = yaml.safe_load((REPO_ROOT / "recovery_mvp/configs/tasks_mvp.yaml").read_text(encoding="utf-8"))
    task_name, task_info = resolve_task_name(args.task, tasks_cfg)
    max_steps = int(task_info["max_steps"])
    split_cfg = task_info["stage0_splits" if args.stage == 0 else "stage1_splits"]
    pb_dir = REPO_ROOT / "recovery_mvp" / "playbooks" / task_name / args.playbook_subdir

    # 共享显卡硬门控
    req_vram = 6.0 if args.mode == "compile-g2" else float(args.min_free_vram_gb)
    try:
        enforce_gpu_preflight(min_free_vram_gb=req_vram, allowed_gpu_ids=(0, 1))
    except GPUGuardError as exc:
        print(f"[GPU_GUARD_BLOCKED] {exc}", file=sys.stderr)
        return 2

    from recovery_mvp.scripts.run_eval import build_frozen_policy_runner, load_detector_params, reset_episode_rng

    if args.mode == "calibrate-tau-var":
        if not args.dp_ckpt or not args.raw_demo_dir:
            raise ValueError("calibrate-tau-var 必须提供 --ckpt/--dp_ckpt 与 --raw_demo_dir")
        runner = build_frozen_policy_runner(
            policy_type=args.policy_type,
            ckpt_path=args.dp_ckpt,
            robotwin_root=args.robotwin_root,
            constants=constants,
            require_ema=True,
        )
        demo_seqs = _load_demo_clean_obs_from_hdf5_dir(args.raw_demo_dir, max_episodes=20)
        ad_cfg = constants.get("system2", {}).get("anomaly_detector", {})
        out_p = Path(args.detector_params) if args.detector_params else (pb_dir / "calibrated_detector_params.json")
        res = calibrate_and_save_tau_var(
            policy_runner=runner,
            demo_clean_obs_sequences=demo_seqs,
            out_path=out_p,
            task_name=task_name,
            policy_type=args.policy_type,
            quantile=float(ad_cfg.get("var_demo_quantile", 0.95)),
            multiplier=float(ad_cfg.get("var_quantile_multiplier", 1.25)),
            n_samples=int(ad_cfg.get("n_var_samples", 4)),
        )
        print(f"[OK] Calibrated tau_var={res['tau_var']} (q95={res['sigma_dp_q95']}, n={res['num_samples']}) -> {out_p}")
        return 0

    if args.mode == "mine-seeds":
        if not args.dp_ckpt:
            raise ValueError("mine-seeds 必须提供 --dp_ckpt/--ckpt")
        need = int(split_cfg["calib_count"]) + int(split_cfg["test_count"])
        need_clean = int(split_cfg.get("clean_sanity_count", 0))
        dp_runner = build_frozen_policy_runner(
            policy_type=args.policy_type,
            ckpt_path=args.dp_ckpt,
            robotwin_root=args.robotwin_root,
            constants=constants,
            require_ema=True,
        )
        clean_env = CleanObsWrapper(robotwin_root=args.robotwin_root, task_name=task_name, env_mode=split_cfg["env_mode"], max_steps=max_steps)
        b_env = BudgetedEnvWrapper(clean_env, max_steps=max_steps)
        failed: list[int] = []
        succeeded: list[int] = []
        try:
            for s in range(args.seed_scan_start, args.seed_scan_start + args.max_seed_scan):
                reset_episode_rng(s)
                try:
                    obs = b_env.reset(seed=s)
                except Exception as exc:
                    if type(exc).__name__ == "UnStableError":
                        print(f"[mine-seeds] skip unstable seed={s}: {exc}")
                        continue
                    raise
                hooks = clean_env.get_privileged_eval_hooks()
                dp_runner.reset_episode(obs)
                first = True
                ok = False
                while not b_env.budget.exhausted:
                    act, _ = dp_runner.get_next_action(obs, already_pushed=first)
                    first = False
                    obs, exhausted, _ = b_env.step(act, source="dp")
                    if hooks.is_success():
                        ok = True
                        break
                    if exhausted:
                        break
                if ok:
                    if len(succeeded) < need_clean:
                        succeeded.append(s)
                        print(f"[mine-seeds] found clean_sanity seed={s} ({len(succeeded)}/{need_clean})")
                else:
                    if len(failed) < need:
                        failed.append(s)
                        print(f"[mine-seeds] found failure seed={s} ({len(failed)}/{need})")
                if len(failed) >= need and len(succeeded) >= need_clean:
                    break
        finally:
            b_env.close()

        ood_seeds = list(range(5000, 5000 + int(split_cfg.get("ood_unreachable_count", 0)))) if args.stage == 1 else None
        ood_path = (REPO_ROOT / split_cfg["ood_unreachable_file"]) if args.stage == 1 else None
        c_doc, t_doc = split_and_lock_seeds(
            task=task_name,
            env_mode=split_cfg["env_mode"],
            failed_seeds=failed,
            calib_count=int(split_cfg["calib_count"]),
            test_count=int(split_cfg["test_count"]),
            calib_path=REPO_ROOT / split_cfg["calib_file"],
            test_path=REPO_ROOT / split_cfg["test_file"],
            ood_seeds=ood_seeds,
            ood_path=ood_path,
        )
        if need_clean > 0 and split_cfg.get("clean_sanity_file"):
            assert set(succeeded).isdisjoint(set(c_doc["seeds"])) and set(succeeded).isdisjoint(set(t_doc["seeds"]))
            s_doc = save_seed_manifest(
                REPO_ROOT / split_cfg["clean_sanity_file"],
                task=task_name,
                split="clean_sanity",
                env_mode=split_cfg["env_mode"],
                seeds=succeeded[:need_clean],
                readonly=True,
            )
            print(f"[OK] Locked clean_sanity ({s_doc['count']}, sha={s_doc['sha256'][:12]})")
        print(f"[OK] Locked calib ({c_doc['count']}, sha={c_doc['sha256'][:12]}) & test ({t_doc['count']}, sha={t_doc['sha256'][:12]})")
        return 0

    if args.mode == "compile-g2":
        clean_env = CleanObsWrapper(robotwin_root=args.robotwin_root, task_name=task_name, env_mode="demo_clean", max_steps=max_steps)
        try:
            init_obs = clean_env.reset(seed=0)
            inst = clean_env.get_task_instruction()
        finally:
            clean_env.close()

        g2_compiler = AgentChordAdaptedCompiler(
            compiler_model=str(constants["system3"]["compiler_model"]),
            thinking_level=str(constants["system3"]["thinking_level"]),
        )
        art = g2_compiler.compile_static_playbook(
            task_name=task_name,
            task_instruction=inst,
            init_rgb=init_obs["rgb_head"],
            output_path=pb_dir / "agentchord_static.json",
            save_intermediate_dir=pb_dir / "agentchord_trace",
        )
        print(f"[OK] G2 AgentChord static playbook frozen: {pb_dir / 'agentchord_static.json'} (sha256={art.playbook_sha256})")
        return 0

    # mode == "calibrate"
    calib_path = Path(args.calib_seeds) if args.calib_seeds else (REPO_ROOT / split_cfg["calib_file"])
    calib_doc = assert_is_calib_seed_file(calib_path)
    if not args.raw_demo_dir or not args.dp_ckpt:
        raise ValueError("calibrate 必须提供 --raw_demo_dir 与 --dp_ckpt")

    max_rounds = min(int(args.rounds), int(constants["system3"]["max_calibration_rounds"]))
    kf_bundle = extract_demo_keyframes_from_hdf5_dir(
        args.raw_demo_dir,
        task_name=task_name,
        save_dir=pb_dir / "demo_keyframes",
    )

    clean_env = CleanObsWrapper(robotwin_root=args.robotwin_root, task_name=task_name, env_mode=calib_doc["env_mode"], max_steps=max_steps)
    init_obs = clean_env.reset(seed=int(calib_doc["seeds"][0]))
    inst = clean_env.get_task_instruction()

    s3 = System3Compiler(
        compiler_model=str(constants["system3"]["compiler_model"]),
        thinking_level=str(constants["system3"]["thinking_level"]),
    )
    current_pb = s3.compile_gen0(
        task_name=task_name,
        task_instruction=inst,
        init_rgb=init_obs["rgb_head"],
        keyframe_bundle=kf_bundle,
        output_path=pb_dir / "playbook_gen0.json",
    )

    from recovery_mvp.system2.qwen3b_client import Qwen3BClient

    dp_runner = build_frozen_policy_runner(
        policy_type=args.policy_type,
        ckpt_path=args.dp_ckpt,
        robotwin_root=args.robotwin_root,
        constants=constants,
        require_ema=True,
    )
    tau_var_val = None
    if args.detector_params:
        tau_var_val = float(load_detector_params(args.detector_params, expected_ckpt_sha256=dp_runner.ckpt_sha256)["tau_var"])
    vlm = Qwen3BClient(model_id=args.vlm_model_path, quantization=args.quantization, lazy_load=False)
    detector = DualSourceAnomalyDetector.from_constants(constants, tau_var=tau_var_val)
    ik_gate = IKSafetyGate(calibration=constants["robot_calibration"], gate_cfg=constants["system1"]["ik_safety_gate"])
    prim_planner = UniversalPrimitivePlanner()
    handoff_ctrl = HandoffController(
        handoff_mode="inpainting",
        k_prefix=int(constants["system1"]["inpainting"]["k_prefix"]),
        soft_mask_weights=constants["system1"]["inpainting"]["soft_mask_weights"],
    )
    b_env = BudgetedEnvWrapper(clean_env, max_steps=max_steps)

    try:
        for rnd in range(1, max_rounds + 1):
            router = PlaybookRouter(current_pb, require_frozen=False, use_vlm=True, table_z=float(constants["robot_calibration"]["table_z"]))
            slices: list[FailureSlice] = []
            for s in calib_doc["seeds"]:
                ok, fslice = _run_calibration_episode_collect_slice(
                    budgeted_env=b_env,
                    dp_runner=dp_runner,
                    detector=detector,
                    router=router,
                    vlm_client=vlm,
                    ik_gate=ik_gate,
                    prim_planner=prim_planner,
                    handoff_ctrl=handoff_ctrl,
                    calibration_cfg=constants["robot_calibration"],
                    seed=int(s),
                )
                if not ok and fslice is not None:
                    slices.append(fslice)

            is_final = rnd == max_rounds
            out_file = (pb_dir / "playbook_genK.json") if is_final else (pb_dir / f"playbook_gen{rnd}.json")
            current_pb = s3.calibrate_from_failures(
                base_playbook=current_pb,
                failure_slices=slices,
                calib_seeds_sha256=str(calib_doc["sha256"]),
                next_generation=f"gen_{rnd}",
                freeze=is_final,
                output_path=out_file,
            )
            print(f"[calibrate] round={rnd}/{max_rounds}, failures={len(slices)}/{len(calib_doc['seeds'])}, saved={out_file}")
    finally:
        b_env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
