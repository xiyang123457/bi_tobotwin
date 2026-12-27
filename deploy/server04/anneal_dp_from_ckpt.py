#!/usr/bin/env python3
"""独立三路相机 EMA Diffusion Policy 大 Batch DDP 余弦退火续训脚本。

设计目标与约束：
1. 100% 复用官方 RoboTwin / XPolicyLab DP 配置、数据集、normalizer 与模型结构，
   不修改 robotworkspace.py、train_base_dp_3cam.sh 或任何不可变文件；
2. 支持单卡与双卡 DDP（torchrun --nproc_per_node=2 + NCCL + DistributedSampler），
   通过 _LossDDPWrapper 确保 DDP.forward() 正确触发梯度 all-reduce；
3. 从已有 checkpoint（如 200.ckpt）热启动：
   - 所有 rank 加载 state_dicts["model"]（strict=True）并校验 normalizer 与数据集一致；
   - rank 0 加载 state_dicts["ema_model"]（strict=True）并用官方 EMAModel 平滑更新
     （设置 min_value=0.95, max_value=0.9999, optimization_step >= 2，防止初期 decay=0 洗掉已有 EMA）；
   - 初始化全新 AdamW + Cosine LR 退火（warmup -> 0）；
4. 遇 NaN/Inf loss 立即 raise RuntimeError（严禁 try/except: pass）；
5. 同步原子落盘 .ckpt（use_thread=False），格式与 RobotWorkspace.save_checkpoint 及
   FrozenDPRunner.from_checkpoint(..., require_ema=True) 100% 兼容。
"""
from __future__ import annotations

import argparse
import copy
import datetime
import hashlib
import json
import os
import pathlib
import random
import sys
import time
from typing import Any

import dill
import hydra
import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from omegaconf import OmegaConf
from torch.nn.modules.batchnorm import _BatchNorm
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler


def sha256_file(path: str | pathlib.Path) -> str:
    h = hashlib.sha256()
    with pathlib.Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _copy_to_cpu(x: Any) -> Any:
    if isinstance(x, torch.Tensor):
        return x.detach().to("cpu")
    if isinstance(x, dict):
        return {k: _copy_to_cpu(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_copy_to_cpu(v) for v in x]
    return copy.deepcopy(x)


def _ensure_paths(robotwin_root: str, project_root: str) -> None:
    candidates = [
        pathlib.Path(project_root),
        pathlib.Path(robotwin_root) / "XPolicyLab" / "policy" / "DP",
        pathlib.Path(robotwin_root) / "XPolicyLab" / "policy" / "DP" / "diffusion_policy",
    ]
    for p in candidates:
        sp = str(p.resolve())
        if p.is_dir() and sp not in sys.path:
            sys.path.insert(0, sp)


class _ObsSlicedDataset(Dataset):
    """在 DataLoader worker 侧仅保留 obs_as_global_cond 实际使用的前 n_obs_steps 帧观测。

    必须对切片调用 .clone() 以释放未使用的 14 帧底层 storage，避免多进程 IPC 拷贝无效内存。
    数学上与全 16 帧传入 compute_loss 完全比特级等价。
    """

    def __init__(self, base_dataset: Any, n_obs_steps: int) -> None:
        self.base_dataset = base_dataset
        self.n_obs_steps = int(n_obs_steps)

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        sample = self.base_dataset[idx]
        n = self.n_obs_steps
        return {
            "head_camera": sample["head_camera"][:n].clone(),
            "left_camera": sample["left_camera"][:n].clone(),
            "right_camera": sample["right_camera"][:n].clone(),
            "state": sample["state"][:n].clone(),
            "action": sample["action"],
        }


def _postprocess_batch(
    samples: dict[str, torch.Tensor],
    device: torch.device,
    n_obs_steps: int,
) -> dict[str, Any]:
    """与 RobotImageDataset.postprocess 数学等价，仅传输 obs_as_global_cond 实际使用的前 n_obs_steps 帧图像。"""
    agent_pos = samples["state"][:, :n_obs_steps].to(device, non_blocking=True)
    head_cam = samples["head_camera"][:, :n_obs_steps].to(device, non_blocking=True) / 255.0
    left_cam = samples["left_camera"][:, :n_obs_steps].to(device, non_blocking=True) / 255.0
    right_cam = samples["right_camera"][:, :n_obs_steps].to(device, non_blocking=True) / 255.0
    action = samples["action"].to(device, non_blocking=True)
    return {
        "obs": {
            "head_cam": head_cam,
            "left_cam": left_cam,
            "right_cam": right_cam,
            "agent_pos": agent_pos,
        },
        "action": action,
    }


class _LossDDPWrapper(nn.Module):
    """将 policy.compute_loss 包装到 forward，确保 DDP 触发梯度 all-reduce。"""

    def __init__(self, policy: nn.Module) -> None:
        super().__init__()
        self.policy = policy

    def forward(self, batch: dict[str, Any]) -> torch.Tensor:
        return self.policy.compute_loss(batch)


def _init_distributed() -> tuple[bool, int, int, int, torch.device]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用，拒绝在 CPU 上运行 DP 续训。")

    torch.cuda.set_device(local_rank)
    torch.backends.cudnn.benchmark = True
    device = torch.device(f"cuda:{local_rank}")

    is_distributed = world_size > 1
    if is_distributed:
        dist.init_process_group(
            backend="nccl",
            init_method="env://",
            timeout=datetime.timedelta(minutes=30),
        )
    return is_distributed, rank, local_rank, world_size, device


def _validate_ckpt_and_cfg(payload: dict[str, Any], ckpt_path: pathlib.Path) -> tuple[Any, dict[str, Any]]:
    if not isinstance(payload, dict) or "cfg" not in payload or "state_dicts" not in payload:
        raise RuntimeError(f"Checkpoint 缺少 cfg 或 state_dicts: {ckpt_path}")

    state_dicts = payload["state_dicts"]
    if "model" not in state_dicts or state_dicts["model"] is None:
        raise RuntimeError(f"Checkpoint 缺少 state_dicts['model']: {ckpt_path}")
    if "ema_model" not in state_dicts or state_dicts["ema_model"] is None:
        raise RuntimeError(f"Checkpoint 缺少 state_dicts['ema_model']: {ckpt_path}")

    cfg = copy.deepcopy(payload["cfg"])
    if not bool(cfg.training.use_ema):
        raise RuntimeError(f"Checkpoint cfg.training.use_ema != True: {ckpt_path}")

    horizon = int(cfg.horizon)
    n_obs_steps = int(cfg.n_obs_steps)
    n_action_steps = int(cfg.n_action_steps)
    if (horizon, n_obs_steps, n_action_steps) != (16, 2, 8):
        raise RuntimeError(
            f"配置不匹配: 期望 (horizon=16, n_obs_steps=2, n_action_steps=8), "
            f"实际 ({horizon}, {n_obs_steps}, {n_action_steps})"
        )

    shape_meta = cfg.shape_meta
    obs_meta = shape_meta["obs"]
    rgb_keys = sorted(k for k, m in obs_meta.items() if str(m.get("type", "")) == "rgb")
    low_dim_keys = sorted(k for k, m in obs_meta.items() if str(m.get("type", "")) != "rgb")
    action_dim = int(shape_meta["action"]["shape"][0])

    if rgb_keys != ["head_cam", "left_cam", "right_cam"]:
        raise RuntimeError(f"rgb_keys 不匹配: 期望 ['head_cam', 'left_cam', 'right_cam'], 实际 {rgb_keys}")
    if low_dim_keys != ["agent_pos"]:
        raise RuntimeError(f"low_dim_keys 不匹配: 期望 ['agent_pos'], 实际 {low_dim_keys}")
    if action_dim != 14:
        raise RuntimeError(f"action_dim 不匹配: 期望 14, 实际 {action_dim}")

    return cfg, state_dicts


def _verify_normalizer_match(dataset_norm: nn.Module, ckpt_state_dict: dict[str, torch.Tensor]) -> None:
    ds_sd = dataset_norm.state_dict()
    checked = 0
    for k, ds_val in ds_sd.items():
        ckpt_key = f"normalizer.{k}"
        if ckpt_key not in ckpt_state_dict:
            raise RuntimeError(f"Checkpoint 中缺少 normalizer 键: {ckpt_key}")
        ckpt_val = ckpt_state_dict[ckpt_key].detach().cpu()
        ds_cpu = ds_val.detach().cpu()
        if ckpt_val.shape != ds_cpu.shape:
            raise RuntimeError(f"normalizer 维度不匹配 ({ckpt_key}): ckpt={ckpt_val.shape} vs ds={ds_cpu.shape}")
        if ds_cpu.is_floating_point():
            if not torch.allclose(ckpt_val.float(), ds_cpu.float(), atol=1e-5, rtol=1e-4):
                max_diff = float((ckpt_val.float() - ds_cpu.float()).abs().max().item())
                raise RuntimeError(f"normalizer 数值不匹配 ({ckpt_key}): max_abs_diff={max_diff:.6e}")
        checked += 1
    if checked == 0:
        raise RuntimeError("未检测到任何 normalizer 参数，校验失败。")


def _save_atomic_checkpoint(
    *,
    ckpt_path: pathlib.Path,
    cfg: Any,
    model: nn.Module,
    ema_model: nn.Module,
    optimizer: torch.optim.Optimizer,
    output_dir: pathlib.Path,
    global_step: int,
    epoch: int,
) -> pathlib.Path:
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "cfg": cfg,
        "state_dicts": {
            "model": _copy_to_cpu(model.state_dict()),
            "ema_model": _copy_to_cpu(ema_model.state_dict()),
            "optimizer": _copy_to_cpu(optimizer.state_dict()),
        },
        "pickles": {
            "_output_dir": dill.dumps(str(output_dir)),
            "global_step": dill.dumps(int(global_step)),
            "epoch": dill.dumps(int(epoch)),
        },
    }
    tmp_path = ckpt_path.with_suffix(ckpt_path.suffix + ".tmp")
    with tmp_path.open("wb") as f:
        torch.save(payload, f, pickle_module=dill)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, ckpt_path)
    return ckpt_path


def _verify_with_frozen_dp_runner(ckpt_path: pathlib.Path, robotwin_root: str, device: torch.device) -> None:
    from recovery_mvp.system1.frozen_dp_runner import FrozenDPRunner

    runner = FrozenDPRunner.from_checkpoint(
        ckpt_path,
        robotwin_root=robotwin_root,
        require_ema=True,
        ddim_inference_steps=16,
        use_ddim=True,
        device=str(device),
    )
    runner.assert_frozen()
    dummy_obs = {
        "rgb_head": np.zeros((240, 320, 3), dtype=np.uint8),
        "rgb_left_wrist": np.zeros((240, 320, 3), dtype=np.uint8),
        "rgb_right_wrist": np.zeros((240, 320, 3), dtype=np.uint8),
        "qpos_14d": np.zeros((14,), dtype=np.float32),
    }
    runner.reset_episode(dummy_obs)
    gen = torch.Generator(device=runner.device).manual_seed(0)
    chunk = runner.predict_action_chunk(generator=gen)
    if chunk.shape != (8, 14) or not np.isfinite(chunk).all():
        raise RuntimeError(f"FrozenDPRunner 推理输出异常: shape={chunk.shape}, finite={np.isfinite(chunk).all()}")

    chunks, sigma_dp = runner.sample_action_chunks(n_samples=4, generator=gen)
    if chunks.shape != (4, 8, 14) or not np.isfinite(chunks).all() or not np.isfinite(sigma_dp):
        raise RuntimeError(f"FrozenDPRunner 多采样输出异常: shape={chunks.shape}, sigma_dp={sigma_dp}")

    print(
        f"[DP-Anneal][FrozenDPRunner][OK] ckpt={ckpt_path}, sha256={runner.ckpt_sha256}, "
        f"obs_keys={sorted(runner.obs_shape_meta.keys())}, horizon={runner.horizon}, "
        f"n_obs_steps={runner.n_obs_steps}, n_action_steps={runner.n_action_steps}, "
        f"action_dim={runner.action_dim}, chunk_shape={chunk.shape}, "
        f"chunk_abs_max={float(np.abs(chunk).max()):.4f}, sigma_dp={sigma_dp:.6f}",
        flush=True,
    )
    del runner
    torch.cuda.empty_cache()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="大 Batch DDP 余弦退火续训三路相机 EMA Diffusion Policy")
    parser.add_argument("--resume-ckpt", type=str, required=True, help="热启动 checkpoint 路径（如 200.ckpt）")
    parser.add_argument("--output-dir", type=str, required=True, help="独立输出目录（存放新 .ckpt 与 metrics.jsonl）")
    parser.add_argument(
        "--robotwin-root",
        type=str,
        default=os.environ.get("ROBOTWIN_ROOT", "/mnt/sda/students/yangxi/RoboTwin"),
        help="RoboTwin 根目录",
    )
    parser.add_argument(
        "--project-root",
        type=str,
        default=str(pathlib.Path(__file__).resolve().parents[2]),
        help="bi_tobotwin 仓库根目录",
    )
    parser.add_argument("--zarr-path", type=str, default=None, help="可选覆盖 Zarr 路径，默认与 resume-ckpt cfg 一致")
    parser.add_argument("--epochs", type=int, default=150, help="退火续训总 epoch 数")
    parser.add_argument("--batch-size", type=int, default=96, help="单卡 per-GPU batch size")
    parser.add_argument("--val-batch-size", type=int, default=None, help="验证集 batch size（默认等于 batch-size）")
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader num_workers")
    parser.add_argument("--lr", type=float, default=5e-5, help="AdamW 峰值学习率")
    parser.add_argument("--weight-decay", type=float, default=1e-6, help="AdamW weight_decay")
    parser.add_argument("--betas", type=float, nargs=2, default=[0.95, 0.999], help="AdamW betas")
    parser.add_argument("--warmup-steps", type=int, default=100, help="Cosine LR warmup 步数")
    parser.add_argument("--ema-min-value", type=float, default=0.95, help="EMA 最小衰减系数")
    parser.add_argument("--ema-max-value", type=float, default=0.9999, help="EMA 最大衰减系数")
    parser.add_argument("--ema-power", type=float, default=0.75, help="EMA power")
    parser.add_argument("--ema-inv-gamma", type=float, default=1.0, help="EMA inv_gamma")
    parser.add_argument(
        "--ema-init-step",
        type=int,
        default=100,
        help="EMA 初始 optimization_step（必须 >= 2，确保首次更新 decay >= ema-min-value 不洗掉已有 EMA）",
    )
    parser.add_argument("--save-every", type=int, default=25, help="每隔多少 epoch 保存一次 checkpoint")
    parser.add_argument("--val-every", type=int, default=1, help="每隔多少 epoch 运行一次验证")
    parser.add_argument("--seed", type=int, default=42, help="基础随机种子")
    parser.add_argument("--max-train-steps", type=int, default=None, help="仅用于极速显存探测，限制每 epoch 最大步数")
    parser.add_argument("--verify-runner", action="store_true", help="训练结束后使用 FrozenDPRunner 校验最终 checkpoint")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.epochs <= 0:
        raise ValueError(f"--epochs 必须 > 0，实际 {args.epochs}")
    if args.batch_size <= 0:
        raise ValueError(f"--batch-size 必须 > 0，实际 {args.batch_size}")
    if args.ema_init_step < 2:
        raise ValueError(f"--ema-init-step 必须 >= 2 以防止 EMAModel 首步返回 decay=0.0，实际 {args.ema_init_step}")
    if not (0.9 <= args.ema_min_value < args.ema_max_value < 1.0):
        raise ValueError(
            f"EMA 衰减范围不合理: min={args.ema_min_value}, max={args.ema_max_value}（要求 0.9 <= min < max < 1.0）"
        )

    _ensure_paths(args.robotwin_root, args.project_root)
    OmegaConf.register_new_resolver("eval", eval, replace=True)

    from diffusion_policy.dataset.base_dataset import BaseImageDataset
    from diffusion_policy.model.common.lr_scheduler import get_scheduler
    from diffusion_policy.model.diffusion.ema_model import EMAModel

    is_distributed, rank, local_rank, world_size, device = _init_distributed()
    is_main = rank == 0

    try:
        # 严格校验 resume_ckpt 与配置
        resume_path = pathlib.Path(args.resume_ckpt).resolve()
        if not resume_path.is_file():
            raise FileNotFoundError(f"热启动 checkpoint 不存在: {resume_path}")

        resume_sha256 = sha256_file(resume_path) if is_main else ""
        with resume_path.open("rb") as f:
            payload = torch.load(f, map_location="cpu", pickle_module=dill)

        cfg, state_dicts = _validate_ckpt_and_cfg(payload, resume_path)
        prev_pickles = {k: dill.loads(v) for k, v in payload.get("pickles", {}).items()}
        prev_epoch = int(prev_pickles.get("epoch", -1))
        prev_global_step = int(prev_pickles.get("global_step", 0))

        # 确定数据集路径
        if args.zarr_path is not None:
            cfg.task.dataset.zarr_path = str(pathlib.Path(args.zarr_path).resolve())
        zarr_path = pathlib.Path(str(cfg.task.dataset.zarr_path))
        if not zarr_path.is_dir():
            raise FileNotFoundError(f"数据集 Zarr 目录不存在: {zarr_path}")

        # 防止意外覆盖源 checkpoint 目录
        output_dir = pathlib.Path(args.output_dir).resolve()
        if output_dir == resume_path.parent:
            raise RuntimeError(f"禁止将 output_dir 指向源 checkpoint 目录: {output_dir}")
        if is_main:
            output_dir.mkdir(parents=True, exist_ok=True)

        # 随机种子（数据集 train/val 划分严格固定为 cfg.task.dataset.seed；各 rank 扩散噪声种子互异）
        torch.manual_seed(args.seed + rank)
        torch.cuda.manual_seed(args.seed + rank)
        np.random.seed(args.seed + rank)
        random.seed(args.seed + rank)

        # 实例化官方数据集与验证集（pin_memory 绑定到当前 local_rank GPU）
        dataset: BaseImageDataset = hydra.utils.instantiate(cfg.task.dataset)
        if not isinstance(dataset, BaseImageDataset):
            raise TypeError(f"意外的数据集类型: {type(dataset)}")
        normalizer = dataset.get_normalizer()
        _verify_normalizer_match(normalizer, state_dicts["model"])
        _verify_normalizer_match(normalizer, state_dicts["ema_model"])

        val_dataset = dataset.get_validation_dataset()
        val_bs = args.val_batch_size if args.val_batch_size is not None else args.batch_size
        n_obs_steps_cfg = int(cfg.n_obs_steps)
        train_ds_wrapped = _ObsSlicedDataset(dataset, n_obs_steps=n_obs_steps_cfg)
        val_ds_wrapped = _ObsSlicedDataset(val_dataset, n_obs_steps=n_obs_steps_cfg)

        train_sampler: DistributedSampler | None = None
        if is_distributed:
            train_sampler = DistributedSampler(
                train_ds_wrapped,
                num_replicas=world_size,
                rank=rank,
                shuffle=True,
                seed=args.seed,
                drop_last=True,
            )

        train_loader = DataLoader(
            train_ds_wrapped,
            batch_size=args.batch_size,
            shuffle=(train_sampler is None),
            sampler=train_sampler,
            num_workers=args.num_workers,
            pin_memory=True,
            persistent_workers=(args.num_workers > 0),
            drop_last=True,
        )

        val_loader = None
        if is_main:
            val_loader = DataLoader(
                val_ds_wrapped,
                batch_size=val_bs,
                shuffle=False,
                num_workers=min(args.num_workers, 2),
                pin_memory=True,
                persistent_workers=(min(args.num_workers, 2) > 0),
                drop_last=False,
            )

        # 实例化模型并加载 200.ckpt 权重
        model = hydra.utils.instantiate(cfg.policy)
        model.set_normalizer(normalizer)
        model.load_state_dict(state_dicts["model"], strict=True)

        # 确认无 BatchNorm（保证 DDP 无需 SyncBatchNorm 且不破坏 EMA）
        bn_layers = [name for name, mod in model.named_modules() if isinstance(mod, _BatchNorm)]
        if bn_layers:
            raise RuntimeError(f"检测到 BatchNorm 层，与官方 GroupNorm + EMA 规范冲突: {bn_layers[:5]}")
        if not bool(getattr(model, "obs_as_global_cond", False)):
            raise RuntimeError("当前高效切片仅支持 obs_as_global_cond=True，但模型该字段不为 True。")

        # Diffusion Policy 的 ModuleAttrMixin 使用 0 元素 nn.Parameter("_dummy_variable") 追踪 device/dtype，
        # 必须关闭其 requires_grad 以避免 DDP(find_unused_parameters=False) 将其误判为未归约梯度参数。
        frozen_dummy_params: list[str] = []
        for pname, param in model.named_parameters():
            if pname.endswith("_dummy_variable") and param.numel() == 0:
                param.requires_grad_(False)
                frozen_dummy_params.append(pname)

        model.to(device)
        wrapper: nn.Module = _LossDDPWrapper(model)
        if is_distributed:
            wrapper = DDP(
                wrapper,
                device_ids=[local_rank],
                output_device=local_rank,
                find_unused_parameters=False,
            )

        # Rank 0 维护 EMA 模型（热启动自 200.ckpt 的 ema_model）
        ema_model: nn.Module | None = None
        ema: EMAModel | None = None
        if is_main:
            ema_model = hydra.utils.instantiate(cfg.policy)
            ema_model.set_normalizer(normalizer)
            ema_model.load_state_dict(state_dicts["ema_model"], strict=True)
            ema_model.to(device)
            ema = EMAModel(
                model=ema_model,
                update_after_step=0,
                inv_gamma=args.ema_inv_gamma,
                power=args.ema_power,
                min_value=args.ema_min_value,
                max_value=args.ema_max_value,
            )
            ema.optimization_step = int(args.ema_init_step)
            init_decay = float(ema.get_decay(ema.optimization_step))
            if init_decay < args.ema_min_value:
                raise RuntimeError(
                    f"EMA 初始衰减异常: init_decay={init_decay:.6f} < min_value={args.ema_min_value}"
                )
        else:
            init_decay = 0.0

        # 全新 AdamW + Cosine LR 退火（仅优化 requires_grad=True 参数，排除 0 元素 _dummy_variable）
        trainable_params = [p for p in wrapper.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            trainable_params,
            lr=args.lr,
            betas=(float(args.betas[0]), float(args.betas[1])),
            eps=1e-8,
            weight_decay=args.weight_decay,
        )

        steps_per_epoch = len(train_loader)
        if args.max_train_steps is not None:
            steps_per_epoch = min(steps_per_epoch, args.max_train_steps)
        if steps_per_epoch <= 0:
            raise RuntimeError(
                f"steps_per_epoch=0（len(dataset)={len(dataset)}, world_size={world_size}, batch_size={args.batch_size}）"
            )
        total_steps = steps_per_epoch * args.epochs
        eff_warmup_steps = min(int(args.warmup_steps), max(1, total_steps // 4)) if total_steps <= args.warmup_steps else int(args.warmup_steps)

        lr_scheduler = get_scheduler(
            "cosine",
            optimizer=optimizer,
            num_warmup_steps=eff_warmup_steps,
            num_training_steps=total_steps,
            last_epoch=-1,
        )

        # 同步更新待保存 cfg 中的训练元信息（保持 policy / shape_meta / horizon 等结构 100% 不变）
        save_cfg = copy.deepcopy(cfg)
        save_cfg.dataloader.batch_size = int(args.batch_size * world_size)
        save_cfg.val_dataloader.batch_size = int(val_bs)
        save_cfg.optimizer.lr = float(args.lr)
        save_cfg.optimizer.betas = [float(args.betas[0]), float(args.betas[1])]
        save_cfg.optimizer.weight_decay = float(args.weight_decay)
        save_cfg.ema.update_after_step = 0
        save_cfg.ema.inv_gamma = float(args.ema_inv_gamma)
        save_cfg.ema.power = float(args.ema_power)
        save_cfg.ema.min_value = float(args.ema_min_value)
        save_cfg.ema.max_value = float(args.ema_max_value)
        save_cfg.training.lr_scheduler = "cosine"
        save_cfg.training.lr_warmup_steps = int(eff_warmup_steps)
        save_cfg.training.num_epochs = int(args.epochs)
        save_cfg.training.use_ema = True
        save_cfg.training.seed = int(args.seed)

        # 释放大对象 payload 引用
        del payload, state_dicts

        if is_main:
            gpu_names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
            obs_enc = model.obs_encoder
            print(
                f"[DP-Anneal][init] world_size={world_size}, gpus={gpu_names}, "
                f"per_gpu_bs={args.batch_size}, global_bs={args.batch_size * world_size}, "
                f"num_workers={args.num_workers}, epochs={args.epochs}, "
                f"steps_per_epoch={steps_per_epoch}, total_steps={total_steps}, "
                f"lr={args.lr:.2e}, warmup_steps={eff_warmup_steps} (req={args.warmup_steps}), "
                f"ema_init_step={args.ema_init_step}, ema_init_decay={init_decay:.6f}",
                flush=True,
            )
            print(
                f"[DP-Anneal][resume] ckpt={resume_path}, sha256={resume_sha256}, "
                f"prev_epoch={prev_epoch}, prev_global_step={prev_global_step}, "
                f"zarr={zarr_path}, train_samples={len(dataset)}, val_samples={len(val_dataset)}",
                flush=True,
            )
            print(
                f"[DP-Anneal][arch] rgb_keys={obs_enc.rgb_keys}, low_dim_keys={obs_enc.low_dim_keys}, "
                f"obs_feature_dim={model.obs_feature_dim}, action_dim={model.action_dim}, "
                f"horizon={model.horizon}, n_obs_steps={model.n_obs_steps}, "
                f"n_action_steps={model.n_action_steps}, bn_layers={len(bn_layers)}, "
                f"frozen_dummy_params={frozen_dummy_params}",
                flush=True,
            )

        metrics_path = output_dir / "metrics.jsonl"
        global_step = 0
        last_saved_ckpt: pathlib.Path | None = None

        for epoch_idx in range(args.epochs):
            epoch_num = epoch_idx + 1
            if train_sampler is not None:
                train_sampler.set_epoch(epoch_idx)

            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            t0 = time.perf_counter()

            wrapper.train()
            train_loss_sum = 0.0
            train_step_cnt = 0

            for batch_idx, raw_batch in enumerate(train_loader):
                batch = _postprocess_batch(raw_batch, device, n_obs_steps=int(model.n_obs_steps))
                if is_main and epoch_idx == 0 and batch_idx == 0:
                    obs_shapes = {k: tuple(v.shape) for k, v in batch["obs"].items()}
                    print(
                        f"[DP-Anneal][first_batch] obs={obs_shapes}, action={tuple(batch['action'].shape)}",
                        flush=True,
                    )

                optimizer.zero_grad(set_to_none=True)
                raw_loss = wrapper(batch)
                if not torch.isfinite(raw_loss):
                    raise RuntimeError(
                        f"Non-finite train loss detected at rank={rank}, epoch={epoch_num}, "
                        f"batch={batch_idx}, global_step={global_step}: {raw_loss.item()}"
                    )

                raw_loss.backward()
                optimizer.step()
                lr_scheduler.step()

                if is_main:
                    assert ema is not None
                    raw_model = wrapper.module.policy if is_distributed else wrapper.policy
                    ema.step(raw_model)

                train_loss_sum += float(raw_loss.item())
                train_step_cnt += 1
                global_step += 1

                if args.max_train_steps is not None and (batch_idx + 1) >= args.max_train_steps:
                    break

            # 跨 rank 聚合 train_loss
            loss_stats = torch.tensor([train_loss_sum, float(train_step_cnt)], device=device, dtype=torch.float64)
            if is_distributed:
                dist.all_reduce(loss_stats, op=dist.ReduceOp.SUM)
            mean_train_loss = float((loss_stats[0] / loss_stats[1]).item())
            if not np.isfinite(mean_train_loss):
                raise RuntimeError(f"Non-finite aggregated train_loss at epoch={epoch_num}: {mean_train_loss}")

            # Rank 0 验证集评估（使用 ema_model，按样本数精确加权平均）
            val_loss = float("nan")
            if is_main and (epoch_idx % args.val_every == 0):
                assert ema_model is not None and val_loader is not None
                ema_model.eval()
                val_loss_sum = 0.0
                val_sample_cnt = 0
                with torch.no_grad():
                    for raw_val_batch in val_loader:
                        val_batch = _postprocess_batch(raw_val_batch, device, n_obs_steps=int(model.n_obs_steps))
                        vloss = ema_model.compute_loss(val_batch)
                        if not torch.isfinite(vloss):
                            raise RuntimeError(f"Non-finite val loss detected at epoch={epoch_num}: {vloss.item()}")
                        bs_v = int(val_batch["action"].shape[0])
                        val_loss_sum += float(vloss.item()) * bs_v
                        val_sample_cnt += bs_v
                if val_sample_cnt <= 0:
                    raise RuntimeError(f"验证集为空，无法计算 val_loss（epoch={epoch_num}）")
                val_loss = val_loss_sum / val_sample_cnt

            if is_distributed:
                dist.barrier()

            torch.cuda.synchronize(device)
            epoch_sec = time.perf_counter() - t0
            free_b, total_b = torch.cuda.mem_get_info(device)
            local_mem = {
                "rank": rank,
                "local_rank": local_rank,
                "peak_alloc_gb": float(torch.cuda.max_memory_allocated(device) / (1024 ** 3)),
                "peak_reserved_gb": float(torch.cuda.max_memory_reserved(device) / (1024 ** 3)),
                "device_used_gb": float((total_b - free_b) / (1024 ** 3)),
            }

            if is_distributed:
                all_mem: list[dict[str, Any]] = [None] * world_size  # type: ignore[list-item]
                dist.all_gather_object(all_mem, local_mem)
            else:
                all_mem = [local_mem]

            if is_main:
                cur_lr = float(lr_scheduler.get_last_lr()[0])
                cur_ema_decay = float(ema.decay) if ema is not None else float("nan")
                samples_seen = train_step_cnt * args.batch_size * world_size
                throughput = samples_seen / max(epoch_sec, 1e-6)
                mem_str = " ".join(
                    f"rank{m['rank']}(alloc={m['peak_alloc_gb']:.2f}GB,res={m['peak_reserved_gb']:.2f}GB,dev_used={m['device_used_gb']:.2f}GB)"
                    for m in all_mem
                )
                max_alloc = max(m["peak_alloc_gb"] for m in all_mem)
                max_res = max(m["peak_reserved_gb"] for m in all_mem)
                print(
                    f"[DP-Anneal][epoch {epoch_num}/{args.epochs}] "
                    f"train_loss={mean_train_loss:.6f}, val_loss={val_loss:.6f}, "
                    f"lr={cur_lr:.6e}, ema_decay={cur_ema_decay:.6f}, "
                    f"epoch_sec={epoch_sec:.2f}, throughput={throughput:.1f} samp/s, "
                    f"peak_alloc_gb={max_alloc:.3f}, peak_reserved_gb={max_res:.3f} | {mem_str}",
                    flush=True,
                )

                record = {
                    "epoch": epoch_num,
                    "global_step": global_step,
                    "train_loss": mean_train_loss,
                    "val_loss": val_loss,
                    "lr": cur_lr,
                    "ema_decay": cur_ema_decay,
                    "epoch_sec": epoch_sec,
                    "throughput_samples_per_sec": throughput,
                    "peak_alloc_gb": max_alloc,
                    "peak_reserved_gb": max_res,
                    "per_rank_mem": all_mem,
                }
                with metrics_path.open("a", encoding="utf-8") as mf:
                    mf.write(json.dumps(record, ensure_ascii=False) + "\n")

            # 按周期或最后一个 epoch 同步原子保存 checkpoint
            should_save = (epoch_num % args.save_every == 0) or (epoch_num == args.epochs)
            if should_save and is_main:
                assert ema_model is not None
                raw_model = wrapper.module.policy if is_distributed else wrapper.policy
                ckpt_out = output_dir / f"{epoch_num}.ckpt"
                saved = _save_atomic_checkpoint(
                    ckpt_path=ckpt_out,
                    cfg=save_cfg,
                    model=raw_model,
                    ema_model=ema_model,
                    optimizer=optimizer,
                    output_dir=output_dir,
                    global_step=global_step,
                    epoch=epoch_idx,
                )
                last_saved_ckpt = saved
                size_mb = saved.stat().st_size / (1024 ** 2)
                print(f"[DP-Anneal][ckpt] saved -> {saved} ({size_mb:.1f} MB)", flush=True)

            if is_distributed:
                dist.barrier()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()

    # 在 DDP 进程组干净销毁后，由 rank 0 独立加载新 ckpt 验证 FrozenDPRunner 兼容性
    if args.verify_runner and is_main:
        if last_saved_ckpt is None:
            raise RuntimeError("未找到已保存的 checkpoint，无法执行 FrozenDPRunner 验证。")
        del optimizer, wrapper, model, ema_model, ema
        torch.cuda.empty_cache()
        _verify_with_frozen_dp_runner(last_saved_ckpt, args.robotwin_root, device)


if __name__ == "__main__":
    main()
