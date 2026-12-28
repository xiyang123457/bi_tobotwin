"""v1.2 Gate 0B 单元测试：FrozenDP3Runner 零特权点云、RNG 隔离与交接兼容。"""
from __future__ import annotations

import numpy as np
import torch

from recovery_mvp.system1.frozen_dp3_runner import (
    FrozenDP3Runner,
    build_point_cloud_rgbd,
    fps_xyz,
)
from recovery_mvp.system1.inpainting_handoff import HandoffController


class _IdentityNorm:
    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return x

    def unnormalize(self, x: torch.Tensor) -> torch.Tensor:
        return x


class _FakeNormalizer:
    def __init__(self) -> None:
        self.params_dict = {"action": True}

    def normalize(self, obs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return dict(obs)

    def __getitem__(self, key: str) -> _IdentityNorm:
        return _IdentityNorm()


class _FakeObsEncoder(torch.nn.Module):
    def __init__(self, expect_pc_dim: int = 3) -> None:
        super().__init__()
        self.expect_pc_dim = expect_pc_dim
        self.dummy = torch.nn.Parameter(torch.zeros(1))

    def forward(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        pc = obs["point_cloud"]
        assert pc.shape[-1] == self.expect_pc_dim, f"期望点云维度 {self.expect_pc_dim}，实际 {pc.shape[-1]}"
        return torch.cat([pc.mean(dim=1), obs["agent_pos"]], dim=-1)


class _FakeModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = torch.nn.Linear(14, 14)

    def forward(self, sample, timestep, local_cond=None, global_cond=None):
        return 0.05 * self.proj(sample)


class _FakeStepOut:
    def __init__(self, prev_sample: torch.Tensor) -> None:
        self.prev_sample = prev_sample


class _FakeScheduler:
    def __init__(self) -> None:
        self.config = {}
        self.timesteps = torch.tensor([3, 2, 1, 0], dtype=torch.long)

    def set_timesteps(self, num_steps: int, device=None) -> None:
        self.timesteps = torch.arange(num_steps - 1, -1, -1, dtype=torch.long, device=device)

    def add_noise(self, x0: torch.Tensor, noise: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        alpha = 1.0 - (t.float().view(-1, 1, 1) + 1.0) / 20.0
        return alpha * x0 + (1.0 - alpha) * noise

    def step(self, model_out: torch.Tensor, t, sample: torch.Tensor) -> _FakeStepOut:
        return _FakeStepOut(sample - 0.1 * model_out)


class _FakeDP3Policy(torch.nn.Module):
    def __init__(self, *, use_pc_color: bool = False) -> None:
        super().__init__()
        self.horizon = 8
        self.n_obs_steps = 3
        self.n_action_steps = 6
        self.use_pc_color = use_pc_color
        self.obs_as_global_cond = True
        self.condition_type = "film"
        self.num_inference_steps = 4
        self.normalizer = _FakeNormalizer()
        self.obs_encoder = _FakeObsEncoder(expect_pc_dim=6 if use_pc_color else 3)
        self.model = _FakeModel()
        self.noise_scheduler = _FakeScheduler()


def _make_clean_obs(seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    h, w = 48, 64
    rgb = rng.integers(0, 255, size=(h, w, 3), dtype=np.uint8)
    # 桌面深度设为 1.0 m，相机正对工作空间中央 (z_world=0.90)
    depth_m = np.full((h, w), 1.0, dtype=np.float32)
    intr = np.array([[50.0, 0.0, 32.0], [0.0, 50.0, 24.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    # T_cw: 世界点 (x, y, z) -> 相机 (x, y, 1.9 - z)
    extr_cv = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 1.9],
        ],
        dtype=np.float32,
    )
    return {
        "rgb_head": rgb,
        "depth_head": depth_m,
        "cam_intrinsics_head": intr,
        "cam_extrinsics_head": extr_cv,
        "qpos_14d": np.linspace(-0.2, 0.2, 14, dtype=np.float32),
    }


def test_build_point_cloud_zero_privileged_and_fps():
    obs = _make_clean_obs(7)
    pc_xyz = build_point_cloud_rgbd(
        obs["rgb_head"],
        obs["depth_head"],
        obs["cam_intrinsics_head"],
        obs["cam_extrinsics_head"],
        num_points=128,
        use_rgb=False,
        device="cpu",
    )
    assert pc_xyz.shape == (128, 3)
    assert np.all(np.isfinite(pc_xyz))
    assert np.allclose(pc_xyz[:, 2], 0.90, atol=1e-4)

    # 毫米单位深度也必须自动识别并输出完全相同的米制点云
    pc_mm = build_point_cloud_rgbd(
        obs["rgb_head"],
        obs["depth_head"] * 1000.0,
        obs["cam_intrinsics_head"],
        obs["cam_extrinsics_head"],
        num_points=128,
        use_rgb=False,
        device="cpu",
    )
    assert np.allclose(pc_xyz, pc_mm, atol=1e-4)

    # RGB 模式输出 6D 且颜色归一化在 [0, 1]
    pc_rgb = build_point_cloud_rgbd(
        obs["rgb_head"],
        obs["depth_head"],
        obs["cam_intrinsics_head"],
        obs["cam_extrinsics_head"],
        num_points=64,
        use_rgb=True,
        device="cpu",
    )
    assert pc_rgb.shape == (64, 6)
    assert 0.0 <= float(pc_rgb[:, 3:].min()) and float(pc_rgb[:, 3:].max()) <= 1.0

    # FPS 边界：空点云/少于 k
    assert fps_xyz(np.zeros((0, 3), dtype=np.float32), 16, use_cuda=False).shape == (16,)
    assert fps_xyz(np.ones((5, 3), dtype=np.float32), 16, use_cuda=False).shape == (16,)


def test_frozen_dp3_runner_slices_xyz_and_isolates_rng():
    policy = _FakeDP3Policy(use_pc_color=False)
    runner = FrozenDP3Runner(
        policy=policy,
        ckpt_sha256="deadbeef",
        obs_shape_meta={
            "point_cloud": {"shape": [128, 6], "type": "point_cloud"},
            "agent_pos": {"shape": [14], "type": "low_dim"},
        },
        horizon=8,
        n_obs_steps=3,
        n_action_steps=6,
        action_dim=14,
        ddim_inference_steps=4,
        use_ddim=True,
        use_pc_color=False,
        num_points=128,
        device="cpu",
    )
    runner.assert_frozen()
    obs = _make_clean_obs(11)
    runner.reset_episode(obs)

    # sample_action_chunks 严禁污染全局 torch RNG 状态
    torch.manual_seed(12345)
    rng_before = torch.get_rng_state().clone()
    chunks, sigma = runner.sample_action_chunks(n_samples=4)
    rng_after = torch.get_rng_state()
    assert torch.equal(rng_before, rng_after)
    assert chunks.shape == (4, 6, 14)
    assert sigma >= 0.0

    # 单步取动作与不断流 push_obs
    act, started = runner.get_next_action(obs)
    assert started is True and act.shape == (14,)

    # 兼容 HandoffController（hard_cut 与 inpainting）
    prim_tail = [np.zeros(14, dtype=np.float64) for _ in range(4)]
    ctrl_inp = HandoffController(handoff_mode="inpainting", k_prefix=4, soft_mask_weights=(1.0, 0.75, 0.50, 0.25))
    res = ctrl_inp.handoff_to_dp(runner, post_recovery_obs=obs, primitive_tail_actions=prim_tail)
    assert res.obs_buffer_preserved is True
    assert res.enqueued_chunk.shape == (6, 14)
    assert np.all(np.isfinite(res.enqueued_chunk))
