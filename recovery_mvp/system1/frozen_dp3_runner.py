"""System 1 底座：100% 冻结 3D Diffusion Policy (DP3) 执行器（frozen_dp3_runner.py）。

严格对齐 docs/mvp_spec_for_ai_v1_2.md 与 Guard 1B（零特权点云）：
1. 点云 100% 仅从 CleanObsWrapper 白名单观测中的 head RGB-D、相机内参 intrinsic_cv、
   外参 extrinsic_cv（OpenCV 世界到相机）反投影 + 固定工作空间包围盒裁剪 + 纯 PyTorch
   确定性 FPS 下采样构建（零仿真器 GT mask、零 actor pose、零 table_z_bias）；
2. 与 FrozenDPRunner 保持 100% 同构接口协议，供 run_eval.py 与 inpainting_handoff.py
   零侵入切换（--policy_type dp3）；
3. 强制加载 EMA 权重（若 require_ema=True），运行时断言 eval() 与所有参数 requires_grad == False；
4. 超参（horizon / n_obs_steps / n_action_steps / ddim_steps / use_pc_color）优先从
   checkpoint cfg 动态读取，避免与 yaml 默认值漂移；
5. sample_action_chunks() 强制使用独立局部 torch.Generator，严禁污染全局 CUDA RNG 流。
"""
from __future__ import annotations

import hashlib
import sys
from collections import deque
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

DEFAULT_PCD_BBOX: tuple[tuple[float, float, float], tuple[float, float, float]] = (
    (-0.6, -0.35, 0.7401),
    (0.6, 0.35, 2.0),
)
DEFAULT_PIXEL_OFFSET: float = 0.5
DEFAULT_NUM_POINTS: int = 1024


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _ensure_dp3_importable(robotwin_root: str | Path | None) -> None:
    if robotwin_root is None:
        return
    root = Path(robotwin_root).resolve()
    for rel in (
        "policy/DP3",
        "policy/DP3/3D-Diffusion-Policy",
        "XPolicyLab/policy/DP3",
        "XPolicyLab/policy/DP3/3D-Diffusion-Policy",
    ):
        p = root / rel
        if p.is_dir() and str(p) not in sys.path:
            sys.path.insert(0, str(p))


def _to_4x4(mat: np.ndarray) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float32)
    if arr.shape == (4, 4):
        return arr
    if arr.shape == (3, 4):
        out = np.eye(4, dtype=np.float32)
        out[:3, :] = arr
        return out
    raise ValueError(f"相机外参矩阵形状必须为 (3, 4) 或 (4, 4)，实际得到 {arr.shape}")


@torch.jit.script
def _fps_pytorch_kernel(pts: torch.Tensor, k: int) -> torch.Tensor:
    n_pts = pts.shape[0]
    device = pts.device
    indices = torch.empty(k, dtype=torch.long, device=device)
    distances = torch.full((n_pts,), float("inf"), dtype=torch.float32, device=device)
    farthest = torch.zeros((), dtype=torch.long, device=device)
    for i in range(k):
        indices[i] = farthest
        diff = pts - pts[farthest]
        dist = (diff * diff).sum(dim=-1)
        distances = torch.minimum(distances, dist)
        farthest = torch.argmax(distances)
    return indices


def fps_xyz(points_xyz: np.ndarray, num_points: int = DEFAULT_NUM_POINTS, *, use_cuda: bool = True) -> np.ndarray:
    """确定性纯 PyTorch 最远点采样（不依赖 pytorch3d，返回 int64 索引）。"""
    device = torch.device("cuda") if (use_cuda and torch.cuda.is_available()) else torch.device("cpu")
    pts_t = torch.from_numpy(np.ascontiguousarray(points_xyz, dtype=np.float32)).to(device=device)
    n_pts = int(pts_t.shape[0])
    k = int(num_points)
    if k <= 0:
        return np.zeros((0,), dtype=np.int64)
    if n_pts == 0:
        return np.zeros((k,), dtype=np.int64)
    if n_pts <= k:
        return np.arange(k, dtype=np.int64) % n_pts
    with torch.no_grad():
        idx = _fps_pytorch_kernel(pts_t, k)
    return idx.detach().cpu().numpy().astype(np.int64)


def build_point_cloud_rgbd(
    rgb_head: np.ndarray,
    depth_head: np.ndarray,
    cam_intrinsics_head: np.ndarray,
    cam_extrinsics_head: np.ndarray,
    *,
    bbox: Sequence[Sequence[float]] = DEFAULT_PCD_BBOX,
    num_points: int = DEFAULT_NUM_POINTS,
    pixel_offset: float = DEFAULT_PIXEL_OFFSET,
    use_rgb: bool = False,
    device: torch.device | str | None = None,
) -> np.ndarray:
    """[Guard 1B] 纯合法 RGB-D + OpenCV 内外参反投影 + 固定框裁剪 + FPS 下采样。

    注意：
    - depth_head 支持米制或毫米制输入（若有限最大值 > 20.0 自动按毫米 /1000 转为米）；
    - cam_extrinsics_head 为 OpenCV 世界->相机外参 T_cw（3x4 或 4x4），内部求逆得 T_wc；
    - 与离线建 zarr 使用相同的 pixel_offset=0.5、固定工作空间包围盒与确定性 FPS。
    """
    depth_arr = np.asarray(depth_head, dtype=np.float32)
    if depth_arr.ndim == 3 and depth_arr.shape[-1] == 1:
        depth_arr = depth_arr[..., 0]
    if depth_arr.ndim != 2:
        raise ValueError(f"depth_head 维度必须为 2D，实际得到 {depth_arr.shape}")

    finite_mask = np.isfinite(depth_arr)
    if np.any(finite_mask) and float(np.max(depth_arr[finite_mask])) > 20.0:
        depth_m = depth_arr / 1000.0
    else:
        depth_m = depth_arr

    h, w = depth_m.shape
    rgb_arr = np.asarray(rgb_head)
    if rgb_arr.ndim != 3 or rgb_arr.shape[:2] != (h, w) or rgb_arr.shape[2] < 3:
        raise ValueError(f"rgb_head 形状非法: {rgb_arr.shape}，与深度 {(h, w)} 不匹配")
    rgb_3 = rgb_arr[..., :3]
    if rgb_3.dtype == np.uint8:
        rgb_f = rgb_3.astype(np.float32) / 255.0
    else:
        rgb_f = rgb_3.astype(np.float32)
        if rgb_f.size > 0 and float(np.nanmax(rgb_f)) > 1.5:
            rgb_f = rgb_f / 255.0
    rgb_f = np.clip(rgb_f, 0.0, 1.0)

    k_mat = np.asarray(cam_intrinsics_head, dtype=np.float32).reshape(3, 3)
    fx, fy = float(k_mat[0, 0]), float(k_mat[1, 1])
    cx, cy = float(k_mat[0, 2]), float(k_mat[1, 2])
    if abs(fx) < 1e-6 or abs(fy) < 1e-6:
        raise ValueError(f"非法相机内参焦距: fx={fx}, fy={fy}")

    t_cw = _to_4x4(cam_extrinsics_head)
    t_wc = np.linalg.inv(t_cw).astype(np.float32)

    b_lo = np.asarray(bbox[0], dtype=np.float32).reshape(3)
    b_hi = np.asarray(bbox[1], dtype=np.float32).reshape(3)

    if device is None:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device)

    out_dim = 6 if use_rgb else 3
    with torch.no_grad():
        depth_t = torch.from_numpy(np.ascontiguousarray(depth_m)).to(device=dev, dtype=torch.float32)
        valid = torch.isfinite(depth_t) & (depth_t > 0.0) & (depth_t < 10.0)
        if not bool(torch.any(valid)):
            return np.zeros((int(num_points), out_dim), dtype=np.float32)

        vs = torch.arange(h, device=dev, dtype=torch.float32) + float(pixel_offset)
        us = torch.arange(w, device=dev, dtype=torch.float32) + float(pixel_offset)
        grid_v, grid_u = torch.meshgrid(vs, us, indexing="ij")

        z = depth_t[valid]
        x_c = (grid_u[valid] - cx) * z / fx
        y_c = (grid_v[valid] - cy) * z / fy
        pts_c = torch.stack((x_c, y_c, z), dim=-1)

        rot = torch.from_numpy(t_wc[:3, :3]).to(device=dev, dtype=torch.float32)
        trans = torch.from_numpy(t_wc[:3, 3]).to(device=dev, dtype=torch.float32)
        pts_w = pts_c @ rot.T + trans

        lo_t = torch.from_numpy(b_lo).to(device=dev, dtype=torch.float32)
        hi_t = torch.from_numpy(b_hi).to(device=dev, dtype=torch.float32)
        in_box = (
            (pts_w[:, 0] >= lo_t[0])
            & (pts_w[:, 0] <= hi_t[0])
            & (pts_w[:, 1] >= lo_t[1])
            & (pts_w[:, 1] <= hi_t[1])
            & (pts_w[:, 2] >= lo_t[2])
            & (pts_w[:, 2] <= hi_t[2])
        )
        pts_w = pts_w[in_box]
        n_pts = int(pts_w.shape[0])
        k = int(num_points)
        if n_pts == 0:
            return np.zeros((k, out_dim), dtype=np.float32)

        if use_rgb:
            rgb_t = torch.from_numpy(np.ascontiguousarray(rgb_f)).to(device=dev, dtype=torch.float32)
            cols = rgb_t[valid][in_box]
            feats = torch.cat((pts_w, cols), dim=-1)
        else:
            feats = pts_w

        if n_pts <= k:
            idx = torch.arange(k, device=dev, dtype=torch.long) % n_pts
        else:
            idx = _fps_pytorch_kernel(pts_w, k)
        sampled = feats[idx]
        return sampled.detach().cpu().numpy().astype(np.float32)


class FrozenDP3Runner:
    """100% 冻结 3D Diffusion Policy (DP3) 运行器（与 FrozenDPRunner 同构协议）。"""

    def __init__(
        self,
        *,
        policy: torch.nn.Module | Any,
        ckpt_sha256: str,
        obs_shape_meta: dict[str, Any] | None = None,
        horizon: int = 8,
        n_obs_steps: int = 3,
        n_action_steps: int = 6,
        action_dim: int = 14,
        ddim_inference_steps: int = 10,
        use_ddim: bool = True,
        use_pc_color: bool = False,
        num_points: int = DEFAULT_NUM_POINTS,
        pcd_crop_bbox: Sequence[Sequence[float]] = DEFAULT_PCD_BBOX,
        pixel_offset: float = DEFAULT_PIXEL_OFFSET,
        device: str = "cuda",
    ) -> None:
        self.policy = policy
        self.ckpt_sha256 = str(ckpt_sha256)
        self.obs_shape_meta = dict(obs_shape_meta) if obs_shape_meta is not None else {
            "point_cloud": {"shape": [int(num_points), 6 if use_pc_color else 3], "type": "point_cloud"},
            "agent_pos": {"shape": [int(action_dim)], "type": "low_dim"},
        }
        self.horizon = int(horizon)
        self.n_obs_steps = int(n_obs_steps)
        self.n_action_steps = int(n_action_steps)
        self.action_dim = int(action_dim)
        self.ddim_inference_steps = int(ddim_inference_steps)
        self.use_ddim = bool(use_ddim)
        self.use_pc_color = bool(use_pc_color)
        self.num_points = int(num_points)
        self.pcd_crop_bbox = tuple(tuple(float(v) for v in row) for row in pcd_crop_bbox)
        self.pixel_offset = float(pixel_offset)
        self.device = torch.device(device if (device != "cpu" and torch.cuda.is_available()) else "cpu")

        if isinstance(self.policy, torch.nn.Module):
            self.policy.to(self.device)
            self.policy.eval()
            self.policy.requires_grad_(False)
            self.assert_frozen()

        # 确定点云键期望的特征通道数（支持模型期望 6 通道但仅用 XYZ 切片，或直接 3 通道）
        pc_shape = self.obs_shape_meta.get("point_cloud", {}).get("shape", ())
        self.pc_expected_dim = int(pc_shape[-1]) if len(pc_shape) >= 2 else (6 if self.use_pc_color else 3)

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
        dp3_cfg: dict[str, Any] | None = None,
        device: str = "cuda",
    ) -> "FrozenDP3Runner":
        import dill
        import hydra

        p = Path(ckpt_path).resolve()
        if not p.is_file():
            raise FileNotFoundError(f"冻结 DP3 checkpoint 不存在: {p}")
        ckpt_hash = sha256_file(p)
        _ensure_dp3_importable(robotwin_root)

        payload = torch.load(str(p), map_location="cpu", pickle_module=dill)
        if not isinstance(payload, dict) or "cfg" not in payload or "state_dicts" not in payload:
            raise ValueError(f"DP3 Checkpoint 缺少 cfg 或 state_dicts: {p}")

        cfg = payload["cfg"]
        state_dicts = payload["state_dicts"]
        policy = hydra.utils.instantiate(cfg.policy)
        if "ema_model" in state_dicts and state_dicts["ema_model"] is not None:
            policy.load_state_dict(state_dicts["ema_model"])
        elif not require_ema and "model" in state_dicts:
            policy.load_state_dict(state_dicts["model"])
        else:
            raise RuntimeError(f"规范强制要求加载 EMA 权重，但 {p} 中缺少 ema_model")

        # 优先从 checkpoint cfg 动态读取核心架构超参，防止与 yaml 预设漂移
        shape_meta = cfg.shape_meta if hasattr(cfg, "shape_meta") else cfg["shape_meta"]
        obs_meta = dict(shape_meta["obs"])
        horizon = int(getattr(cfg, "horizon", getattr(policy, "horizon", 8)))
        n_obs = int(getattr(cfg, "n_obs_steps", getattr(policy, "n_obs_steps", 3)))
        n_act = int(getattr(cfg, "n_action_steps", getattr(policy, "n_action_steps", 6)))
        act_dim = int(shape_meta["action"]["shape"][0])
        policy_cfg = cfg.policy if hasattr(cfg, "policy") else cfg["policy"]
        use_pc_color = bool(getattr(policy_cfg, "use_pc_color", getattr(policy, "use_pc_color", False)))
        num_inf_steps = int(
            getattr(
                policy_cfg,
                "num_inference_steps",
                getattr(policy, "num_inference_steps", 10),
            )
        )

        extra = dict(dp3_cfg) if dp3_cfg is not None else {}
        num_points = int(extra.get("num_points", obs_meta.get("point_cloud", {}).get("shape", [DEFAULT_NUM_POINTS])[0]))
        bbox = extra.get("pcd_crop_bbox", DEFAULT_PCD_BBOX)
        pixel_offset = float(extra.get("pixel_offset", DEFAULT_PIXEL_OFFSET))

        return cls(
            policy=policy,
            ckpt_sha256=ckpt_hash,
            obs_shape_meta=obs_meta,
            horizon=horizon,
            n_obs_steps=n_obs,
            n_action_steps=n_act,
            action_dim=act_dim,
            ddim_inference_steps=num_inf_steps,
            use_ddim=True,
            use_pc_color=use_pc_color,
            num_points=num_points,
            pcd_crop_bbox=bbox,
            pixel_offset=pixel_offset,
            device=device,
        )

    def assert_frozen(self) -> None:
        if not isinstance(self.policy, torch.nn.Module):
            return
        if self.policy.training:
            raise RuntimeError("DP3_NOT_FROZEN: DP3 策略未处于 eval() 模式")
        trainable = [n for n, p in self.policy.named_parameters() if p.requires_grad]
        if trainable:
            raise RuntimeError(f"DP3_NOT_FROZEN: 检测到 {len(trainable)} 个未冻结参数，样本: {trainable[:3]}")

    def build_point_cloud_from_clean_obs(self, clean_obs: dict[str, Any]) -> np.ndarray:
        """[Guard 1B] 仅从合法白名单 RGB-D + 相机内外参构建点云（零特权掩码/位姿）。"""
        for key in ("rgb_head", "depth_head", "cam_intrinsics_head", "cam_extrinsics_head"):
            if key not in clean_obs or clean_obs[key] is None:
                raise KeyError(f"DP3 点云构建缺少合法非特权观测键: {key}")
        need_rgb = self.use_pc_color or (self.pc_expected_dim == 6)
        pc = build_point_cloud_rgbd(
            clean_obs["rgb_head"],
            clean_obs["depth_head"],
            clean_obs["cam_intrinsics_head"],
            clean_obs["cam_extrinsics_head"],
            bbox=self.pcd_crop_bbox,
            num_points=self.num_points,
            pixel_offset=self.pixel_offset,
            use_rgb=need_rgb,
            device=self.device,
        )
        return pc

    def _extract_obs_frame(self, clean_obs: dict[str, Any]) -> dict[str, np.ndarray]:
        pc = self.build_point_cloud_from_clean_obs(clean_obs)
        vec = np.asarray(clean_obs["qpos_14d"], dtype=np.float32).reshape(-1)
        if vec.shape[0] != self.action_dim:
            raise ValueError(f"DP3 agent_pos 期望维度 {self.action_dim}，实际 {vec.shape}")
        return {
            "point_cloud": pc,
            "agent_pos": vec.copy(),
        }

    def reset_episode(self, init_obs: dict[str, Any]) -> None:
        self.action_queue.clear()
        self.obs_buffer.clear()
        self.dp_infer_calls = 0
        self.chunk_cycle_idx = 0
        frame = self._extract_obs_frame(init_obs)
        for _ in range(self.n_obs_steps):
            self.obs_buffer.append(frame)

    def push_obs(self, clean_obs: dict[str, Any]) -> None:
        """持续压入真实观测帧（恢复原语执行期间每步调用以保持不断流）。"""
        frame = self._extract_obs_frame(clean_obs)
        self.obs_buffer.append(frame)

    def reseed_static_obs(self, obs: dict[str, Any]) -> None:
        """仅用于 hard_cut（G2 / G3）对照：清空队列并用单帧静态复制覆盖 obs_buffer。"""
        self.action_queue.clear()
        self.obs_buffer.clear()
        frame = self._extract_obs_frame(obs)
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
        for key in ("point_cloud", "agent_pos"):
            stacked = np.stack([f[key] for f in self.obs_buffer], axis=0)  # (To, ...)
            t = torch.from_numpy(stacked).unsqueeze(0).to(self.device, dtype=torch.float32)
            if batch_size > 1:
                repeat_dims = [batch_size] + [1] * (t.ndim - 1)
                t = t.repeat(*repeat_dims)
            obs_dict[key] = t
        return obs_dict

    def get_ddim_scheduler(self) -> Any | None:
        if not self.use_ddim or not hasattr(self.policy, "noise_scheduler"):
            return None
        if self._ddim_scheduler is None:
            orig_sched = self.policy.noise_scheduler
            if orig_sched.__class__.__name__ == "DDIMScheduler":
                self._ddim_scheduler = orig_sched
            else:
                try:
                    from diffusers.schedulers.scheduling_ddim import DDIMScheduler
                except ImportError:
                    if all(hasattr(orig_sched, m) for m in ("set_timesteps", "step", "add_noise")):
                        self._ddim_scheduler = orig_sched
                    else:
                        raise
                else:
                    cfg = dict(orig_sched.config)
                    cfg.pop("variance_type", None)
                    self._ddim_scheduler = DDIMScheduler.from_config(cfg)
        return self._ddim_scheduler

    def supports_internal_diffusion(self) -> bool:
        return all(
            hasattr(self.policy, attr)
            for attr in ("model", "obs_encoder", "normalizer", "noise_scheduler")
        )

    def encode_global_cond(self, obs_dict: dict[str, torch.Tensor]) -> torch.Tensor:
        """编码当前 obs_buffer（点云 + 本体）为全局条件向量，严格对齐官方 DP3.predict_action。"""
        nobs = self.policy.normalizer.normalize(obs_dict)
        if not self.use_pc_color and "point_cloud" in nobs:
            nobs["point_cloud"] = nobs["point_cloud"][..., :3]
        any_v = next(iter(nobs.values()))
        bsz = int(any_v.shape[0])
        to = self.n_obs_steps
        this_nobs = {k: v[:, :to, ...].reshape(-1, *v.shape[2:]) for k, v in nobs.items()}
        feat = self.policy.obs_encoder(this_nobs)
        cond_type = str(getattr(self.policy, "condition_type", ""))
        if "cross_attention" in cond_type:
            return feat.reshape(bsz, to, -1)
        return feat.reshape(bsz, -1)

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
        obs_dict = self.build_obs_tensor_dict(batch_size=batch_size)
        with torch.no_grad():
            if self.supports_internal_diffusion() and getattr(self.policy, "obs_as_global_cond", True):
                global_cond = self.encode_global_cond(obs_dict)
                scheduler = self.get_ddim_scheduler() or self.policy.noise_scheduler
                num_steps = (
                    self.ddim_inference_steps
                    if self.use_ddim
                    else int(getattr(self.policy, "num_inference_steps", 10))
                )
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
        full = self._run_ddim_batch(batch_size=1, generator=generator)[0]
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
        """批量并行采样 N_var 条动作块并计算 sigma_dp（强制独立局部 RNG，零全局 RNG 副作用）。"""
        self.assert_frozen()
        n = max(2, int(n_samples))
        if generator is None:
            local_gen = torch.Generator(device=self.device)
            local_gen.manual_seed(200003 + int(self.chunk_cycle_idx) * 97 + int(self.dp_infer_calls))
            use_gen = local_gen
        else:
            use_gen = generator
        full_batch = self._run_ddim_batch(batch_size=n, generator=use_gen)
        self.dp_infer_calls += 1
        start = min(max(0, self.n_obs_steps - 1), max(0, full_batch.shape[1] - self.n_action_steps))
        end = min(full_batch.shape[1], start + self.n_action_steps)
        chunks = full_batch[:, start:end, :].copy()
        sigma_dp = float(np.sqrt(np.mean(np.var(chunks, axis=0))))
        return chunks, sigma_dp

    def get_next_action(
        self,
        clean_obs: dict[str, Any],
        *,
        already_pushed: bool = False,
    ) -> tuple[np.ndarray, bool]:
        if not already_pushed:
            self.push_obs(clean_obs)

        started_new_chunk = False
        if not self.action_queue:
            chunk = self.predict_action_chunk()
            for row in chunk:
                self.action_queue.append(row)
            started_new_chunk = True

        return self.action_queue.popleft().copy(), started_new_chunk
