"""System 1 底座：100% 冻结三路相机 EMA Diffusion Policy 执行器（frozen_dp_runner.py）。

严格对齐 mvp_spec_for_ai.md：
1. 强制加载 EMA 权重（state_dicts["ema_model"]），运行时断言 eval() 且所有参数 requires_grad == False；
2. 仅接收 CleanObsWrapper 合法白名单观测（rgb_head / rgb_left_wrist / rgb_right_wrist / qpos_14d）；
3. 支持 horizon=16, n_action_steps=8, n_obs_steps=2 持续不断流 obs_buffer；
4. 支持 DDIM 快速推理（16 步）与批量 N_var=4 并行多采样方差计算 sigma_dp（供免训 OOD 预警）；
5. 向 inpainting_handoff.py 暴露归一化、编码条件特征与 DDIM 反向去噪底层接口（全程零梯度更新）。
"""
from __future__ import annotations

import hashlib
import sys
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _ensure_dp_importable(robotwin_root: str | Path | None) -> None:
    if robotwin_root is None:
        return
    root = Path(robotwin_root).resolve()
    for rel in (
        "XPolicyLab/policy/DP",
        "XPolicyLab/policy/DP/diffusion_policy",
        "policy/DP",
        "policy/DP/diffusion_policy",
    ):
        p = root / rel
        if p.is_dir() and str(p) not in sys.path:
            sys.path.insert(0, str(p))


def _resize_hwc_uint8(img: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    arr = np.asarray(img, dtype=np.uint8)
    if arr.shape[0] == target_h and arr.shape[1] == target_w:
        return arr
    from PIL import Image

    return np.asarray(
        Image.fromarray(arr, mode="RGB").resize((target_w, target_h), resample=Image.Resampling.BILINEAR),
        dtype=np.uint8,
    )


def extract_dp_obs_frame(
    clean_obs: dict[str, Any],
    *,
    obs_shape_meta: dict[str, Any],
    image_channel_order: str = "RGB",
    image_value_range: str = "0_1",
) -> dict[str, np.ndarray]:
    """仅从 CleanObsWrapper 白名单字段提取单帧 DP 观测（三路 RGB CHW + 14D qpos）。"""
    out: dict[str, np.ndarray] = {}
    for key, meta in obs_shape_meta.items():
        obs_type = str(meta.get("type", "low_dim"))
        shape = tuple(int(x) for x in meta.get("shape", ()))
        if obs_type == "rgb" or len(shape) == 3:
            _, h, w = shape
            k = key.lower()
            if "left" in k:
                img = clean_obs["rgb_left_wrist"]
            elif "right" in k:
                img = clean_obs["rgb_right_wrist"]
            else:
                img = clean_obs["rgb_head"]
            img = _resize_hwc_uint8(img, h, w)
            if image_channel_order.upper() == "BGR":
                img = img[:, :, ::-1].copy()
            img_f = img.astype(np.float32)
            if image_value_range == "0_1":
                img_f = img_f / 255.0
            out[key] = np.transpose(img_f, (2, 0, 1))
        else:
            vec = np.asarray(clean_obs["qpos_14d"], dtype=np.float32).reshape(-1)
            if shape and vec.shape[0] != shape[0]:
                raise ValueError(f"DP low_dim 观测键 '{key}' 期望维度 {shape}，实际 {vec.shape}")
            out[key] = vec.copy()
    return out


class FrozenDPRunner:
    """100% 冻结三路相机 EMA Diffusion Policy 运行器。"""

    def __init__(
        self,
        *,
        policy: torch.nn.Module | Any,
        ckpt_sha256: str,
        obs_shape_meta: dict[str, Any],
        horizon: int = 16,
        n_obs_steps: int = 2,
        n_action_steps: int = 8,
        action_dim: int = 14,
        ddim_inference_steps: int = 16,
        use_ddim: bool = True,
        image_channel_order: str = "RGB",
        image_value_range: str = "0_1",
        device: str = "cuda",
    ) -> None:
        self.policy = policy
        self.ckpt_sha256 = str(ckpt_sha256)
        self.obs_shape_meta = dict(obs_shape_meta)
        self.horizon = int(horizon)
        self.n_obs_steps = int(n_obs_steps)
        self.n_action_steps = int(n_action_steps)
        self.action_dim = int(action_dim)
        self.ddim_inference_steps = int(ddim_inference_steps)
        self.use_ddim = bool(use_ddim)
        self.image_channel_order = image_channel_order
        self.image_value_range = image_value_range
        self.device = torch.device(device if (device != "cpu" and torch.cuda.is_available()) else "cpu")

        if isinstance(self.policy, torch.nn.Module):
            self.policy.to(self.device)
            self.policy.eval()
            self.policy.requires_grad_(False)
            self.assert_frozen()

        self.obs_buffer: deque[dict[str, np.ndarray]] = deque(maxlen=self.n_obs_steps)
        self.action_queue: deque[np.ndarray] = deque()
        self.dp_infer_calls: int = 0
        self.chunk_cycle_idx: int = 0
        self._ddim_scheduler: Any | None = None

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: str | Path,
        *,
        robotwin_root: str | Path | None = None,
        require_ema: bool = True,
        ddim_inference_steps: int = 16,
        use_ddim: bool = True,
        device: str = "cuda",
    ) -> "FrozenDPRunner":
        import dill
        import hydra

        p = Path(ckpt_path).resolve()
        if not p.is_file():
            raise FileNotFoundError(f"冻结 DP checkpoint 不存在: {p}")
        ckpt_hash = sha256_file(p)
        _ensure_dp_importable(robotwin_root)

        payload = torch.load(str(p), map_location="cpu", pickle_module=dill)
        if not isinstance(payload, dict) or "cfg" not in payload or "state_dicts" not in payload:
            raise ValueError(f"Checkpoint 缺少 cfg 或 state_dicts: {p}")

        cfg = payload["cfg"]
        state_dicts = payload["state_dicts"]
        policy = hydra.utils.instantiate(cfg.policy)
        if "ema_model" in state_dicts and state_dicts["ema_model"] is not None:
            policy.load_state_dict(state_dicts["ema_model"])
        elif not require_ema and "model" in state_dicts:
            policy.load_state_dict(state_dicts["model"])
        else:
            raise RuntimeError(f"规范强制要求加载 EMA 权重，但 {p} 中缺少 ema_model")

        shape_meta = cfg.shape_meta if hasattr(cfg, "shape_meta") else cfg["shape_meta"]
        obs_meta = dict(shape_meta["obs"])
        horizon = int(getattr(cfg, "horizon", getattr(policy, "horizon", 16)))
        n_obs = int(getattr(cfg, "n_obs_steps", getattr(policy, "n_obs_steps", 2)))
        n_act = int(getattr(cfg, "n_action_steps", getattr(policy, "n_action_steps", 8)))
        act_dim = int(shape_meta["action"]["shape"][0])

        return cls(
            policy=policy,
            ckpt_sha256=ckpt_hash,
            obs_shape_meta=obs_meta,
            horizon=horizon,
            n_obs_steps=n_obs,
            n_action_steps=n_act,
            action_dim=act_dim,
            ddim_inference_steps=ddim_inference_steps,
            use_ddim=use_ddim,
            device=device,
        )

    def assert_frozen(self) -> None:
        if not isinstance(self.policy, torch.nn.Module):
            return
        if self.policy.training:
            raise RuntimeError("DP_NOT_FROZEN: Diffusion Policy 未处于 eval() 模式")
        trainable = [n for n, p in self.policy.named_parameters() if p.requires_grad]
        if trainable:
            raise RuntimeError(f"DP_NOT_FROZEN: 检测到 {len(trainable)} 个未冻结参数，样本: {trainable[:3]}")

    def reset_episode(self, init_obs: dict[str, Any]) -> None:
        self.action_queue.clear()
        self.obs_buffer.clear()
        self.dp_infer_calls = 0
        self.chunk_cycle_idx = 0
        frame = extract_dp_obs_frame(
            init_obs,
            obs_shape_meta=self.obs_shape_meta,
            image_channel_order=self.image_channel_order,
            image_value_range=self.image_value_range,
        )
        for _ in range(self.n_obs_steps):
            self.obs_buffer.append(frame)

    def push_obs(self, clean_obs: dict[str, Any]) -> None:
        """持续压入真实观测帧（恢复原语执行期间也必须每步调用以保持不断流）。"""
        frame = extract_dp_obs_frame(
            clean_obs,
            obs_shape_meta=self.obs_shape_meta,
            image_channel_order=self.image_channel_order,
            image_value_range=self.image_value_range,
        )
        self.obs_buffer.append(frame)

    def reseed_static_obs(self, obs: dict[str, Any]) -> None:
        """仅用于 hard_cut（G2 / G3）对照：清空队列并用单帧静态复制覆盖 obs_buffer。"""
        self.action_queue.clear()
        self.obs_buffer.clear()
        frame = extract_dp_obs_frame(
            obs,
            obs_shape_meta=self.obs_shape_meta,
            image_channel_order=self.image_channel_order,
            image_value_range=self.image_value_range,
        )
        for _ in range(self.n_obs_steps):
            self.obs_buffer.append(frame)

    def replace_action_queue(self, actions_k_x_14: np.ndarray) -> None:
        self.action_queue.clear()
        arr = np.asarray(actions_k_x_14, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != self.action_dim:
            raise ValueError(f"动作队列形状非法: {arr.shape}")
        for row in arr:
            self.action_queue.append(row.copy())

    def build_obs_tensor_dict(self, *, batch_size: int = 1) -> dict[str, torch.Tensor]:
        if len(self.obs_buffer) < self.n_obs_steps:
            raise RuntimeError(f"obs_buffer 长度不足: {len(self.obs_buffer)} < {self.n_obs_steps}")
        obs_dict: dict[str, torch.Tensor] = {}
        for key in self.obs_shape_meta:
            stacked = np.stack([f[key] for f in self.obs_buffer], axis=0)  # (To, ...)
            t = torch.from_numpy(stacked).unsqueeze(0).to(self.device, dtype=torch.float32)
            if batch_size > 1:
                repeat_dims = [batch_size] + [1] * (t.ndim - 1)
                t = t.repeat(*repeat_dims)
            obs_dict[key] = t
        return obs_dict

    def get_ddim_scheduler(self) -> Any | None:
        """基于冻结策略原噪声调度器配置构建兼容的 DDIMScheduler（零权重修改）。"""
        if not self.use_ddim or not hasattr(self.policy, "noise_scheduler"):
            return None
        if self._ddim_scheduler is None:
            try:
                from diffusers.schedulers.scheduling_ddim import DDIMScheduler

                cfg = dict(self.policy.noise_scheduler.config)
                cfg.pop("variance_type", None)
                self._ddim_scheduler = DDIMScheduler.from_config(cfg)
            except Exception:
                self._ddim_scheduler = self.policy.noise_scheduler
        return self._ddim_scheduler

    def supports_internal_diffusion(self) -> bool:
        return all(
            hasattr(self.policy, attr)
            for attr in ("model", "obs_encoder", "normalizer", "noise_scheduler")
        )

    def encode_global_cond(self, obs_dict: dict[str, torch.Tensor]) -> torch.Tensor:
        """编码当前 obs_buffer 为全局条件向量 global_cond [B, Do*To]。"""
        nobs = self.policy.normalizer.normalize(obs_dict)
        any_v = next(iter(nobs.values()))
        B = int(any_v.shape[0])
        To = self.n_obs_steps
        this_nobs = {k: v[:, :To, ...].reshape(-1, *v.shape[2:]) for k, v in nobs.items()}
        feat = self.policy.obs_encoder(this_nobs)
        return feat.reshape(B, -1)

    def _has_action_normalizer(self) -> bool:
        norm = getattr(self.policy, "normalizer", None)
        if norm is None:
            return False
        params_dict = getattr(norm, "params_dict", None)
        if params_dict is not None:
            return "action" in params_dict
        return "action" in norm

    def normalize_actions(self, actions_14d: np.ndarray) -> torch.Tensor:
        t = torch.as_tensor(np.asarray(actions_14d, dtype=np.float32), device=self.device)
        if self._has_action_normalizer():
            return self.policy.normalizer["action"].normalize(t)
        return t

    def unnormalize_actions(self, nactions: torch.Tensor) -> np.ndarray:
        if self._has_action_normalizer():
            out = self.policy.normalizer["action"].unnormalize(nactions)
        else:
            out = nactions
        return out.detach().cpu().numpy().astype(np.float64)

    def _run_ddim_batch(
        self,
        *,
        batch_size: int,
        generator: torch.Generator | None = None,
    ) -> np.ndarray:
        """运行批量冻结 DDIM 去噪，返回 [B, horizon, action_dim] 反归一化动作轨迹。"""
        obs_dict = self.build_obs_tensor_dict(batch_size=batch_size)
        with torch.no_grad():
            if self.supports_internal_diffusion() and getattr(self.policy, "obs_as_global_cond", True):
                global_cond = self.encode_global_cond(obs_dict)
                scheduler = self.get_ddim_scheduler() or self.policy.noise_scheduler
                num_steps = self.ddim_inference_steps if self.use_ddim else int(getattr(self.policy, "num_inference_steps", 100))
                scheduler.set_timesteps(num_steps, device=self.device)

                traj = torch.randn(
                    (batch_size, self.horizon, self.action_dim),
                    device=self.device,
                    dtype=global_cond.dtype,
                    generator=generator,
                )
                for t in scheduler.timesteps:
                    model_out = self.policy.model(traj, t, local_cond=None, global_cond=global_cond)
                    traj = scheduler.step(model_out, t, traj).prev_sample
                return self.unnormalize_actions(traj)

            # 兼容自定义或轻量 Mock Policy（直接走 predict_action）
            res = self.policy.predict_action(obs_dict)
            if isinstance(res, dict):
                act_t = res.get("action_pred", res["action"])
            else:
                act_t = res
            arr = act_t.detach().cpu().numpy().astype(np.float64)
            if arr.ndim == 2:
                arr = arr[None, ...]
            return arr

    def predict_action_chunk(self, *, generator: torch.Generator | None = None) -> np.ndarray:
        """推理一条动作块，返回未来 n_action_steps 步 [n_action_steps, 14]。"""
        self.assert_frozen()
        full = self._run_ddim_batch(batch_size=1, generator=generator)[0]  # (H, 14)
        self.dp_infer_calls += 1
        self.chunk_cycle_idx += 1
        start = min(max(0, self.n_obs_steps - 1), max(0, full.shape[0] - self.n_action_steps))
        end = min(full.shape[0], start + self.n_action_steps)
        return full[start:end].copy()

    def sample_action_chunks(
        self,
        *,
        n_samples: int = 4,
        generator: torch.Generator | None = None,
    ) -> tuple[np.ndarray, float]:
        """批量并行采样 N_var 条未来动作块并计算 RMS 标准差 sigma_dp（零训练、零全局 RNG 副作用 OOD 预警）。"""
        self.assert_frozen()
        n = max(2, int(n_samples))
        # 使用独立局部 Generator 进行只读 OOD 方差探测，严禁污染主策略全局 torch/CUDA RNG 流
        if generator is None:
            local_gen = torch.Generator(device=self.device)
            local_gen.manual_seed(100003 + int(self.chunk_cycle_idx) * 97 + int(self.dp_infer_calls))
            use_gen = local_gen
        else:
            use_gen = generator
        full_batch = self._run_ddim_batch(batch_size=n, generator=use_gen)  # (N, H, 14)
        self.dp_infer_calls += 1
        start = min(max(0, self.n_obs_steps - 1), max(0, full_batch.shape[1] - self.n_action_steps))
        end = min(full_batch.shape[1], start + self.n_action_steps)
        chunks = full_batch[:, start:end, :].copy()  # (N, n_action_steps, 14)
        # 计算 N 条动作块在前 n_action_steps 步上的均方根标准差 sigma_dp
        var_per_elem = np.var(chunks, axis=0)
        sigma_dp = float(np.sqrt(np.mean(var_per_elem)))
        return chunks, sigma_dp

    def get_next_action(
        self,
        clean_obs: dict[str, Any],
        *,
        already_pushed: bool = False,
    ) -> tuple[np.ndarray, bool]:
        """单步弹栈接口。

        Returns:
            (action_14d, started_new_chunk)
        """
        if not already_pushed:
            self.push_obs(clean_obs)

        started_new_chunk = False
        if not self.action_queue:
            chunk = self.predict_action_chunk()
            for row in chunk:
                self.action_queue.append(row)
            started_new_chunk = True

        return self.action_queue.popleft().copy(), started_new_chunk
