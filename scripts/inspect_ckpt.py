#!/usr/bin/env python3
"""Stage 0 权重静态拆包与 1 帧前向探针（scripts/inspect_ckpt.py）。

功能：
1. 计算社区/官方 DP checkpoint 的真实 SHA-256；
2. 静态拆包检查 cfg.shape_meta、动作维度（14D）、n_obs_steps、n_action_steps 与 normalizer 统计；
3. 可选执行 1 帧离线前向探针（基于真实 demo_clean 首帧），对比 RGB vs BGR 预测跳变并推断绝对/增量模式与夹爪区间。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config_loader import HaltConditionError, sha256_file
from src.policy.dp_handoff_controller import FrozenDPController, _ensure_dp_paths


def _extract_normalizer_summary(state_dict: dict[str, Any]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for k, v in state_dict.items():
        if "normalizer" in k and isinstance(v, torch.Tensor):
            arr = v.detach().cpu().float().numpy()
            if arr.size <= 32:
                summary[k] = [round(float(x), 5) for x in arr.reshape(-1)]
            else:
                summary[k] = {
                    "shape": list(arr.shape),
                    "min": round(float(arr.min()), 5),
                    "max": round(float(arr.max()), 5),
                }
    return summary


def inspect_checkpoint_static(ckpt_path: Path, robotwin_root: Path | None = None) -> dict[str, Any]:
    import dill
    from omegaconf import OmegaConf

    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint 不存在: {ckpt_path}")

    ckpt_sha = sha256_file(ckpt_path)
    _ensure_dp_paths(robotwin_root)
    payload = torch.load(str(ckpt_path), map_location="cpu", pickle_module=dill)

    if not isinstance(payload, dict):
        raise HaltConditionError("DP_CKPT_UNSUPPORTED", f"Checkpoint 顶层不是 dict: {type(payload)}")

    cfg = payload.get("cfg")
    state_dicts = payload.get("state_dicts", {})
    if cfg is None or not state_dicts:
        raise HaltConditionError(
            "DP_CKPT_UNSUPPORTED",
            f"Checkpoint 缺少 cfg 或 state_dicts，实际顶层键: {list(payload.keys())}",
        )

    cfg_dict = OmegaConf.to_container(cfg, resolve=False) if hasattr(cfg, "_metadata") else dict(cfg)
    shape_meta = cfg_dict.get("shape_meta", {})
    obs_meta = shape_meta.get("obs", {})
    action_shape = shape_meta.get("action", {}).get("shape")
    action_dim = int(action_shape[0]) if action_shape else None

    sd_key = "ema_model" if state_dicts.get("ema_model") is not None else "model"
    norm_summary = _extract_normalizer_summary(state_dicts[sd_key])

    # 尝试从 action normalizer 统计量推断 absolute_qpos vs delta_qpos
    inferred_action_mode = "absolute_qpos"
    for k, vals in norm_summary.items():
        if "action" in k and "input_stats.max" in k and isinstance(vals, list) and len(vals) == 14:
            if max(abs(x) for x in vals[:6]) < 0.25:
                inferred_action_mode = "delta_qpos"

    report = {
        "ckpt_path": str(ckpt_path.resolve()),
        "ckpt_sha256": ckpt_sha,
        "epoch": payload.get("epoch"),
        "global_step": payload.get("global_step"),
        "state_dict_keys": sorted(state_dicts.keys()),
        "selected_weights": sd_key,
        "policy_target": cfg_dict.get("policy", {}).get("_target_"),
        "n_obs_steps": int(cfg_dict.get("n_obs_steps", 2)),
        "n_action_steps": int(cfg_dict.get("n_action_steps", 8)),
        "horizon": int(cfg_dict.get("horizon", 16)),
        "action_dim": action_dim,
        "obs_shape_meta": obs_meta,
        "inferred_action_mode": inferred_action_mode,
        "normalizer_summary": norm_summary,
    }
    if action_dim != 14:
        raise HaltConditionError(
            "DP_ACTION_DIM_MISMATCH",
            f"期望双臂 14D 动作空间，但 checkpoint 为 {action_dim}D",
            report,
        )
    return report


def run_one_frame_probe(
    ckpt_path: Path,
    static_report: dict[str, Any],
    *,
    robotwin_root: Path,
    task_name: str,
    seed: int,
    device: str,
) -> dict[str, Any]:
    from src.env.robotwin_adapter import RoboTwinAdapter

    adapter = RoboTwinAdapter(
        robotwin_root=robotwin_root,
        task_name=task_name,
        env_config_name="demo_clean",
        max_steps=600,
    )
    try:
        obs = adapter.reset(seed=seed)
        results: dict[str, Any] = {}
        for ch_order in ("RGB", "BGR"):
            for val_range in ("0_1", "0_255"):
                dummy_calib = {
                    "dp_io_contract_verified": {
                        "action_mode": static_report["inferred_action_mode"],
                        "image_channel_order": ch_order,
                        "image_value_range": val_range,
                        "n_obs_steps": static_report["n_obs_steps"],
                        "n_action_exec_steps": static_report["n_action_steps"],
                    }
                }
                ctrl = FrozenDPController.from_checkpoint(
                    ckpt_path,
                    calibration=dummy_calib,
                    robotwin_root=robotwin_root,
                    device=device,
                )
                ctrl.reset_episode(obs)
                pred0 = ctrl.get_next_action(obs, already_pushed=True)
                jump = np.abs(pred0 - obs["qpos_14"])
                results[f"{ch_order}_{val_range}"] = {
                    "pred_action_0": [round(float(x), 4) for x in pred0],
                    "agent_pos_0": [round(float(x), 4) for x in obs["qpos_14"]],
                    "arm_max_abs_jump_rad": round(float(max(jump[0:6].max(), jump[7:13].max())), 4),
                    "left_grip_pred": round(float(pred0[6]), 4),
                    "right_grip_pred": round(float(pred0[13]), 4),
                }
        return {"seed": seed, "combinations": results}
    finally:
        adapter.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 0: DP checkpoint 静态拆包与 1 帧前向探针")
    parser.add_argument("--ckpt", type=str, required=True, help="DP checkpoint (.ckpt) 路径")
    parser.add_argument("--robotwin-root", type=str, default=None, help="RoboTwin 根目录（启用 policy/DP 路径与 1 帧探针）")
    parser.add_argument("--task-name", type=str, default="handover_block", help="探针任务名")
    parser.add_argument("--seed", type=int, default=0, help="1 帧前向探针 seed")
    parser.add_argument("--run-forward-probe", action="store_true", help="在真实 RoboTwin 首帧上执行 RGB/BGR 前向探针")
    parser.add_argument("--device", type=str, default="cuda", help="cuda 或 cpu")
    parser.add_argument("--out-json", type=str, default=None, help="将探针报告保存为 JSON 文件")
    args = parser.parse_args()

    rt_root = Path(args.robotwin_root).resolve() if args.robotwin_root else None
    try:
        report = inspect_checkpoint_static(Path(args.ckpt), robotwin_root=rt_root)
        if args.run_forward_probe:
            if rt_root is None:
                raise ValueError("--run-forward-probe 必须同时指定 --robotwin-root")
            report["one_frame_probe"] = run_one_frame_probe(
                Path(args.ckpt),
                report,
                robotwin_root=rt_root,
                task_name=args.task_name,
                seed=args.seed,
                device=args.device,
            )
    except HaltConditionError as halt:
        print(json.dumps(halt.to_report(), indent=2, ensure_ascii=False), file=sys.stderr)
        return 2

    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text)
    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
