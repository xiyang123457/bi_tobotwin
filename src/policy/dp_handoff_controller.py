"""冻结 Diffusion Policy 控制器与交还控制权协议（FrozenDPController）。

双模式加载兼容：
1. 原生 Hydra/dill `.ckpt` 直接加载（兼容 mingchens/EnsembleVLA、thu-ml/PACT 及标准 diffusion_policy 权重）；
2. 若 RoboTwin 根目录下存在 `policy/DP`，自动把其加入 sys.path 供 unpickle 解析自定义模块。

硬性红线：
- 运行时强制计算 checkpoint SHA-256，校验 eval() 与 requires_grad == False；
- 单步弹栈队列（action_queue），每步严格只压入 1 次最新观测（严禁双重 push）；
- handoff_after_recovery 同时执行 Flush Chunk（清空残留动作块）与 Re-seed Obs（用最新静止帧复制 n_obs_steps 份重填队列）。
"""
from __future__ import annotations

import sys
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..config_loader import HaltConditionError, sha256_file


def _ensure_dp_paths(robotwin_root: Path | None) -> None:
    if robotwin_root is None:
        return
    for rel in (
        "policy/DP",
        "policy/DP/diffusion_policy",
        "policy/DP3/3D-Diffusion-Policy",
    ):
        p = robotwin_root / rel
        if p.is_dir() and str(p) not in sys.path:
            sys.path.insert(0, str(p))


def _resize_hwc_uint8(img: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    if img.shape[0] == target_h and img.shape[1] == target_w:
        return img
    from PIL import Image

    return np.asarray(
        Image.fromarray(img, mode="RGB").resize((target_w, target_h), resample=Image.Resampling.BILINEAR),
        dtype=np.uint8,
    )


def extract_dp_obs_frame(
    obs: dict[str, Any],
    *,
    obs_shape_meta: dict[str, Any],
    image_channel_order: str = "RGB",
    image_value_range: str = "0_1",
) -> dict[str, np.ndarray]:
    """按 checkpoint shape_meta 与标定 I/O 契约提取单帧观测（图像 CHW + 低维 agent_pos）。"""
    raw_obs = obs.get("raw_obs", {})
    cam_dict = raw_obs.get("observation", {})
    out: dict[str, np.ndarray] = {}

    for key, meta in obs_shape_meta.items():
        obs_type = str(meta.get("type", "low_dim"))
        shape = tuple(int(x) for x in meta.get("shape", ()))

        if obs_type == "rgb" or len(shape) == 3:
            c, h, w = shape
            img_rgb = _select_camera_rgb(key, obs, cam_dict)
            img_rgb = _resize_hwc_uint8(img_rgb, h, w)
            if image_channel_order.upper() == "BGR":
                img_rgb = img_rgb[:, :, ::-1].copy()
            img_f = img_rgb.astype(np.float32)
            if image_value_range == "0_1":
                img_f = img_f / 255.0
            out[key] = np.transpose(img_f, (2, 0, 1))  # (C, H, W)
        else:
            vec = np.asarray(obs["qpos_14"], dtype=np.float32).reshape(-1)
            if shape and len(vec) != shape[0]:
                raise HaltConditionError(
                    "INTERFACE_CONTRACT_CONFLICT",
                    f"DP low_dim 观测键 '{key}' 期望维度 {shape}，但环境提供 {vec.shape}",
                    {"key": key, "expected_shape": shape, "actual_shape": vec.shape},
                )
            out[key] = vec
    return out


def _select_camera_rgb(obs_key: str, obs: dict[str, Any], cam_dict: dict[str, Any]) -> np.ndarray:
    k = obs_key.lower()
    if "left" in k and "left_camera" in cam_dict and "rgb" in cam_dict["left_camera"]:
        return np.asarray(cam_dict["left_camera"]["rgb"], dtype=np.uint8)
    if "right" in k and "right_camera" in cam_dict and "rgb" in cam_dict["right_camera"]:
        return np.asarray(cam_dict["right_camera"]["rgb"], dtype=np.uint8)
    if "head_camera" in cam_dict and "rgb" in cam_dict["head_camera"]:
        return np.asarray(cam_dict["head_camera"]["rgb"], dtype=np.uint8)
    return np.asarray(obs["head_rgb"], dtype=np.uint8)


class FrozenDPController:
    """冻结 Diffusion Policy 执行与交还控制权控制器。"""

    def __init__(
        self,
        *,
        policy: torch.nn.Module | None,
        ckpt_sha256: str,
        obs_shape_meta: dict[str, Any],
        n_obs_steps: int,
        n_action_exec_steps: int,
        action_mode: str = "absolute_qpos",
        image_channel_order: str = "RGB",
        image_value_range: str = "0_1",
        device: str = "cuda",
    ) -> None:
        self.policy = policy
        self.ckpt_sha256 = ckpt_sha256
        self.obs_shape_meta = obs_shape_meta
        self.n_obs_steps = int(n_obs_steps)
        self.n_action_exec_steps = int(n_action_exec_steps)
        self.action_mode = action_mode
        self.image_channel_order = image_channel_order
        self.image_value_range = image_value_range
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        if self.policy is not None:
            self.policy.to(self.device)
            self.policy.eval()
            self.policy.requires_grad_(False)
            self.assert_frozen()

        self.obs_history: deque[dict[str, np.ndarray]] = deque(maxlen=self.n_obs_steps)
        self.action_queue: deque[np.ndarray] = deque()
        self.dp_infer_calls: int = 0
        self.handoff_count: int = 0

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: str | Path,
        *,
        calibration: dict[str, Any],
        robotwin_root: str | Path | None = None,
        device: str = "cuda",
    ) -> "FrozenDPController":
        """从社区或官方 `.ckpt` 加载并冻结 Diffusion Policy，校验真实 SHA-256。"""
        import dill
        import hydra

        p = Path(ckpt_path).resolve()
        if not p.is_file():
            raise FileNotFoundError(f"DP checkpoint 不存在: {p}")
        ckpt_hash = sha256_file(p)
        _ensure_dp_paths(Path(robotwin_root).resolve() if robotwin_root else None)

        payload = torch.load(str(p), map_location="cpu", pickle_module=dill)
        if not isinstance(payload, dict) or "cfg" not in payload or "state_dicts" not in payload:
            raise HaltConditionError(
                "DP_CKPT_UNSUPPORTED",
                f"Checkpoint 缺少 cfg 或 state_dicts 顶层键: {list(payload.keys()) if isinstance(payload, dict) else type(payload)}",
                {"ckpt_path": str(p), "sha256": ckpt_hash},
            )

        cfg = payload["cfg"]
        policy = hydra.utils.instantiate(cfg.policy)
        state_dicts = payload["state_dicts"]
        if "ema_model" in state_dicts and state_dicts["ema_model"] is not None:
            policy.load_state_dict(state_dicts["ema_model"])
        elif "model" in state_dicts:
            policy.load_state_dict(state_dicts["model"])
        else:
            raise HaltConditionError(
                "DP_CKPT_UNSUPPORTED",
                f"state_dicts 中未找到 ema_model 或 model: {list(state_dicts.keys())}",
            )

        io_cfg = calibration.get("dp_io_contract_verified", {})
        shape_meta = cfg.shape_meta if hasattr(cfg, "shape_meta") else cfg["shape_meta"]
        obs_meta = dict(shape_meta["obs"])
        n_obs = int(io_cfg.get("n_obs_steps") or getattr(cfg, "n_obs_steps", 2))
        n_act = int(io_cfg.get("n_action_exec_steps") or getattr(cfg, "n_action_steps", 8))

        return cls(
            policy=policy,
            ckpt_sha256=ckpt_hash,
            obs_shape_meta=obs_meta,
            n_obs_steps=n_obs,
            n_action_exec_steps=n_act,
            action_mode=str(io_cfg.get("action_mode") or "absolute_qpos"),
            image_channel_order=str(io_cfg.get("image_channel_order") or "RGB"),
            image_value_range=str(io_cfg.get("image_value_range") or "0_1"),
            device=device,
        )

    def assert_frozen(self) -> None:
        """运行时强断言：DP 必须处于 eval() 且所有参数 requires_grad=False。"""
        if self.policy is None:
            return
        if self.policy.training:
            raise HaltConditionError("DP_NOT_FROZEN", "Diffusion Policy 未处于 eval() 模式")
        trainable = [n for n, p in self.policy.named_parameters() if p.requires_grad]
        if trainable:
            raise HaltConditionError(
                "DP_NOT_FROZEN",
                f"Diffusion Policy 存在未冻结参数（共 {len(trainable)} 个）",
                {"sample_trainable": trainable[:5]},
            )

    def reset_episode(self, init_obs: dict[str, Any]) -> None:
        """回合初始化：清空动作队列，用初始静止帧填满 n_obs_steps 历史队列。"""
        self.action_queue.clear()
        self.obs_history.clear()
        self.dp_infer_calls = 0
        self.handoff_count = 0
        frame = extract_dp_obs_frame(
            init_obs,
            obs_shape_meta=self.obs_shape_meta,
            image_channel_order=self.image_channel_order,
            image_value_range=self.image_value_range,
        )
        for _ in range(self.n_obs_steps):
            self.obs_history.append(frame)

    def push_obs(self, obs: dict[str, Any]) -> None:
        """每步严格只压入 1 次最新观测帧（严禁双重 push）。"""
        frame = extract_dp_obs_frame(
            obs,
            obs_shape_meta=self.obs_shape_meta,
            image_channel_order=self.image_channel_order,
            image_value_range=self.image_value_range,
        )
        self.obs_history.append(frame)

    def handoff_after_recovery(self, post_recovery_obs: dict[str, Any]) -> None:
        """交还控制权协议：Flush Chunk（清空残留动作块）+ Re-seed Obs（静止帧填满历史队列）。"""
        self.action_queue.clear()
        self.obs_history.clear()
        frame = extract_dp_obs_frame(
            post_recovery_obs,
            obs_shape_meta=self.obs_shape_meta,
            image_channel_order=self.image_channel_order,
            image_value_range=self.image_value_range,
        )
        for _ in range(self.n_obs_steps):
            self.obs_history.append(frame)
        self.handoff_count += 1

    def _predict_chunk(self) -> np.ndarray:
        self.assert_frozen()
        if len(self.obs_history) < self.n_obs_steps:
            raise RuntimeError(f"obs_history 长度不足: {len(self.obs_history)} < {self.n_obs_steps}")

        obs_dict: dict[str, torch.Tensor] = {}
        for key in self.obs_shape_meta:
            stacked = np.stack([f[key] for f in self.obs_history], axis=0)  # (T, ...)
            obs_dict[key] = torch.from_numpy(stacked).unsqueeze(0).to(self.device, dtype=torch.float32)

        with torch.no_grad():
            result = self.policy.predict_action(obs_dict)
        self.dp_infer_calls += 1

        action_tensor = result["action"] if isinstance(result, dict) else result
        chunk = action_tensor[0].detach().cpu().numpy().astype(np.float64)  # (H, 14)
        if chunk.ndim != 2 or chunk.shape[1] != 14:
            raise HaltConditionError(
                "INTERFACE_CONTRACT_CONFLICT",
                f"DP 输出动作形状异常: {chunk.shape}，期望 (H, 14)",
            )
        return chunk[: self.n_action_exec_steps]

    def get_next_action(self, obs: dict[str, Any], *, already_pushed: bool = False) -> np.ndarray:
        """单步弹栈接口：若队列空则执行 1 次冻结 DP 推理并入队，随后弹出 1 步 14D 动作。"""
        if not already_pushed:
            self.push_obs(obs)

        if not self.action_queue:
            chunk = self._predict_chunk()
            for step_act in chunk:
                self.action_queue.append(step_act)

        raw_act = self.action_queue.popleft()
        if self.action_mode == "delta_qpos":
            return obs["qpos_14"] + raw_act
        return raw_act


# 兼容原有骨架类名别名
DPHandoffController = FrozenDPController
