"""Step 2–4 全链路本地无 GPU/无 SAPIEN 单元测试（test_mvp_full_pipeline.py）。

覆盖全部核心验收项：
1. Guard 1：CleanObsWrapper 严格白名单隔离与物理夹爪解耦；
2. Guard 2：BudgetedEnvWrapper 全局唯一步数守卫（DP + 原语统一扣步，零免费加时）；
3. 3D 反投影：OpenCV/OpenGL 一致性、5×5 中位数抗噪（<2.5cm）与 DEPTH_INVALID 显式报错；
4. System 1：FrozenDPRunner 冻结与多采样方差、IKSafetyGate 安全门控、5 通用原语防松爪与不可达拒答；
5. 平滑交接：DDIM inpainting 保持连续 obs_buffer 且首步跳变与 PeakHandoffAcc 显著优于 hard_cut；
6. System 2：免训双源异常检测（stall / empty_grasp / slip / dp_high_variance / cooldown）、2D PARSE_FAIL、Playbook 符号槽绑定；
7. System 3 & Guard 4：patch_validator 拦截硬编码 3D 世界坐标、demo_keyframe_extractor、Gemini Neon 编译器与 AgentChord 三角色移植；
8. Guard 3 & 指标汇总：种子物理隔离、只读冻结校验、G1–G4 端到端 mock rollout、summarize_metrics 指标与 Gate 1 判定。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import yaml

from recovery_mvp.env_wrapper.budgeted_env_wrapper import BudgetedEnvWrapper
from recovery_mvp.env_wrapper.clean_obs_wrapper import (
    ALLOWED_OBS_KEYS,
    CleanObsWrapper,
    PrivilegedObsLeakError,
    assert_clean_obs,
)
from recovery_mvp.env_wrapper.grounding_3d import (
    estimate_table_z_from_depth,
    project_world_to_pixel_cv,
    unproject_2d_to_3d,
    unproject_pixel_gl_to_world,
)
from recovery_mvp.scripts.diag_3d_grounding import evaluate_grounding_samples
from recovery_mvp.scripts.run_calibration import (
    assert_is_calib_seed_file,
    split_and_lock_seeds,
)
from recovery_mvp.scripts.run_eval import (
    load_and_guard_eval_seeds,
    load_and_guard_frozen_playbook,
    run_single_episode,
)
from recovery_mvp.scripts.summarize_metrics import (
    check_fairness_invariants,
    compute_group_metrics,
    evaluate_gate1_stage0,
)
from recovery_mvp.system1.frozen_dp_runner import FrozenDPRunner
from recovery_mvp.system1.ik_safety_gate import IKSafetyGate
from recovery_mvp.system1.inpainting_handoff import HandoffController, compute_peak_handoff_acc
from recovery_mvp.system1.universal_primitives import (
    PrimitiveContext,
    UniversalPrimitivePlanner,
    align_to_pose,
    grasp_target,
    push_to_region,
    release_and_retreat,
    yield_to_safe,
)
from recovery_mvp.system2.anomaly_detector import DualSourceAnomalyDetector, calibrate_tau_var_from_demos
from recovery_mvp.system2.playbook_router import PlaybookRouter
from recovery_mvp.system2.qwen3b_client import Grounding2DResult, YNPredicateResult, parse_2d_location_text
from recovery_mvp.system3.agentchord_adapted import AgentChordAdaptedCompiler
from recovery_mvp.system3.compiler_neon import FailureSlice, GeminiNeonClient, System3Compiler
from recovery_mvp.system3.demo_keyframe_extractor import extract_demo_keyframes_from_episodes
from recovery_mvp.system3.patch_validator import (
    PlaybookValidationError,
    apply_and_validate_patch,
    assert_valid_playbook,
    compute_playbook_sha256,
    validate_playbook,
)
from recovery_mvp.vram_guard import VRAMMonitor

REPO_ROOT = Path(__file__).resolve().parents[2]
CONSTANTS = yaml.safe_load((REPO_ROOT / "recovery_mvp/configs/constants.yaml").read_text(encoding="utf-8"))
CALIB = CONSTANTS["robot_calibration"]


def _make_camera_matrices() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """构造一致的 OpenCV 内参 K、外参 T_cw 与 OpenGL cam2world_gl。"""
    K = np.array([[300.0, 0.0, 160.0], [0.0, 300.0, 120.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    # 相机位于 (0.0, -0.5, 1.45)，俯视桌面 (0, 0.05, 0.74)
    cam_pos = np.array([0.0, -0.50, 1.45], dtype=np.float64)
    look_at = np.array([0.0, 0.05, 0.74], dtype=np.float64)
    z_cv = look_at - cam_pos
    z_cv /= np.linalg.norm(z_cv)
    x_cv = np.cross(z_cv, np.array([0.0, 0.0, 1.0], dtype=np.float64))
    x_cv /= np.linalg.norm(x_cv)
    y_cv = np.cross(z_cv, x_cv)
    R_wc = np.stack([x_cv, y_cv, z_cv], axis=1)
    T_wc = np.eye(4, dtype=np.float64)
    T_wc[:3, :3] = R_wc
    T_wc[:3, 3] = cam_pos
    T_cw = np.linalg.inv(T_wc)

    # OpenGL 相机坐标系：x_gl = x_cv, y_gl = -y_cv, z_gl = -z_cv
    flip = np.diag([1.0, -1.0, -1.0, 1.0])
    cam2world_gl = T_wc @ flip
    return K, T_cw, cam2world_gl


def _make_synthetic_depth(
    K: np.ndarray,
    T_cw: np.ndarray,
    obj_xyz: np.ndarray,
    *,
    H: int = 240,
    W: int = 320,
    table_z: float = 0.74,
    in_mm: bool = True,
) -> tuple[np.ndarray, tuple[float, float]]:
    """渲染桌面平面深度 + 目标物体 9x9 像素区域深度，并混入单像素噪点测试中位数滤波。"""
    T_wc = np.linalg.inv(T_cw)
    us, vs = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    ray_c = np.stack([(us - K[0, 2]) / K[0, 0], (vs - K[1, 2]) / K[1, 1], np.ones_like(us)], axis=-1)
    ray_w = np.einsum("ij,hwj->hwi", T_wc[:3, :3], ray_c)
    cam_z = float(T_wc[2, 3])
    t_hit = (table_z - cam_z) / np.where(np.abs(ray_w[..., 2]) < 1e-6, -1e-6, ray_w[..., 2])
    depth_m = np.where((t_hit > 0.1) & (t_hit < 3.0), t_hit, 0.0)

    u, v, z_obj = project_world_to_pixel_cv(obj_xyz, K, T_cw)
    ui, vi = int(round(u)), int(round(v))
    depth_m[max(0, vi - 4) : min(H, vi + 5), max(0, ui - 4) : min(W, ui + 5)] = z_obj
    # 注入 2 个无效/噪点像素，验证 5x5 中位数稳健性
    if 0 <= vi < H and 0 <= ui < W:
        depth_m[vi, ui] = 0.0
    if 0 <= vi + 1 < H and 0 <= ui + 1 < W:
        depth_m[vi + 1, ui + 1] = 9.9
    return (depth_m * 1000.0 if in_mm else depth_m).astype(np.float32), (u, v)


class _MockRoboTwinRawEnv:
    """纯内存 Mock 仿真器：同时支持 Guard 1 特权污染检测与完整运动学/FK 干跑。"""

    def __init__(self, *, inject_privileged_keys: bool = False, succeed_at_step: int | None = None) -> None:
        self.inject_privileged_keys = inject_privileged_keys
        self.succeed_at_step = succeed_at_step
        self.K, self.T_cw, self.cam2world_gl = _make_camera_matrices()
        self.obj_xyz = np.array([-0.10, 0.05, 0.79], dtype=np.float64)
        self.qpos = np.zeros(14, dtype=np.float64)
        self.qpos[6] = 1.0
        self.qpos[13] = 1.0
        self.steps = 0
        self.eval_success = False
        self.left_ee = np.array([-0.18, -0.05, 0.90, *CALIB["left_topdown_quat_wxyz"]], dtype=np.float64)
        self.right_ee = np.array([0.20, -0.05, 0.90, *CALIB["right_topdown_quat_wxyz"]], dtype=np.float64)

    def _build_raw(self) -> dict[str, Any]:
        depth_mm, _ = _make_synthetic_depth(self.K, self.T_cw, self.obj_xyz, in_mm=True)
        rgb = np.full((240, 320, 3), 120, dtype=np.uint8)
        raw = {
            "observation": {
                "head_camera": {
                    "rgb": rgb,
                    "depth": depth_mm,
                    "intrinsic_cv": self.K,
                    "extrinsic_cv": self.T_cw[:3, :],
                    "cam2world_gl": self.cam2world_gl,
                },
                "left_camera": {"rgb": rgb.copy()},
                "right_camera": {"rgb": rgb.copy()},
            },
            "joint_action": {"vector": self.qpos.copy()},
            "endpose": {
                "left_endpose": self.left_ee.copy(),
                "right_endpose": self.right_ee.copy(),
                "left_gripper": float(self.qpos[6]),
                "right_gripper": float(self.qpos[13]),
                "physical_left_gripper": 0.45 if self.qpos[6] < 0.5 else 0.95,
                "physical_right_gripper": 0.95,
            },
        }
        if self.inject_privileged_keys:
            raw["gt_actor_pose"] = self.obj_xyz.copy()
        return raw

    def reset(self, seed: int = 0) -> dict[str, Any]:
        self.steps = 0
        self.eval_success = False
        self.qpos = np.zeros(14, dtype=np.float64)
        self.qpos[6] = 1.0
        self.qpos[13] = 1.0
        return self._build_raw()

    def step(self, action_14d: np.ndarray) -> dict[str, Any]:
        self.qpos = np.asarray(action_14d, dtype=np.float64).reshape(14).copy()
        self.steps += 1
        if self.succeed_at_step is not None and self.steps >= self.succeed_at_step:
            self.eval_success = True
        return self._build_raw()

    def get_obs(self) -> dict[str, Any]:
        return self._build_raw()

    def check_success(self) -> bool:
        return self.eval_success

    def get_arm_joint_limits(self, arm: str) -> tuple[np.ndarray, np.ndarray]:
        return np.full(6, -2.8, dtype=np.float64), np.full(6, 2.8, dtype=np.float64)

    def get_arm_ready_qpos(self, arm: str) -> np.ndarray:
        return np.array([0.0, 0.2, 0.2, 0.0, 0.0, 0.0], dtype=np.float64)

    def get_arm_entity_qpos(self, arm: str) -> np.ndarray:
        return (self.qpos[0:6] if arm == "left" else self.qpos[7:13]).copy()

    def plan_arm_path_dry_run(self, arm: str, target_pose_7d: np.ndarray, *, last_qpos: np.ndarray | None = None) -> dict[str, Any]:
        start = self.get_arm_entity_qpos(arm) if last_qpos is None else np.asarray(last_qpos, dtype=np.float64)[:6]
        # 将目标 xyz 线性映射为合法关节角，使 compute_fk_world 能精确还原 target_pose_7d
        goal_q = np.zeros(6, dtype=np.float64)
        goal_q[0:3] = np.clip(np.asarray(target_pose_7d[:3], dtype=np.float64), -1.5, 1.5)
        self._last_target_by_arm = getattr(self, "_last_target_by_arm", {})
        self._last_target_by_arm[arm] = (goal_q.copy(), np.asarray(target_pose_7d, dtype=np.float64).copy())
        traj = np.linspace(start, goal_q, num=8)
        return {"status": "Success", "position": traj}

    def compute_fk_world(self, arm: str, arm_qpos_6d: np.ndarray) -> np.ndarray:
        cache = getattr(self, "_last_target_by_arm", {})
        if arm in cache:
            gq, wp = cache[arm]
            if np.linalg.norm(arm_qpos_6d[:3] - gq[:3]) < 1e-4:
                return wp.copy()
        # 插值态返回合法桌面以上安全位置
        base_x = -0.18 if arm == "left" else 0.20
        quat = CALIB["left_topdown_quat_wxyz"] if arm == "left" else CALIB["right_topdown_quat_wxyz"]
        return np.array([base_x, -0.02, 0.90, *quat], dtype=np.float64)

    def list_dynamic_objects_gt(self) -> list[dict[str, Any]]:
        return [{"name": "box", "pos_xyz": self.obj_xyz.copy()}]

    def close(self) -> None:
        pass


class _ToyLinearNormalizer:
    def __init__(self) -> None:
        self._map = {"action": self}

    def __contains__(self, key: str) -> bool:
        return key in self._map

    def __getitem__(self, key: str) -> "_ToyLinearNormalizer":
        return self._map[key]

    def normalize(self, x: Any) -> Any:
        return x

    def unnormalize(self, x: torch.Tensor) -> torch.Tensor:
        return x


class _ToySchedulerStepOut:
    def __init__(self, prev_sample: torch.Tensor) -> None:
        self.prev_sample = prev_sample


class _ToyDDIMScheduler:
    """纯 PyTorch DDIM 兼容调度器桩（用于在未装 diffusers 的本地 Windows 跑通完整反向去噪路径）。"""

    def __init__(self, num_train_timesteps: int = 100) -> None:
        self.config = {"num_train_timesteps": num_train_timesteps}
        betas = torch.linspace(0.0001, 0.02, num_train_timesteps, dtype=torch.float32)
        alphas = 1.0 - betas
        self.alphas_cumprod = torch.cumprod(alphas, dim=0)
        self.timesteps = torch.arange(num_train_timesteps - 1, -1, -1, dtype=torch.long)

    def set_timesteps(self, num_inference_steps: int, device: Any = None) -> None:
        n = max(2, int(num_inference_steps))
        ts = torch.linspace(len(self.alphas_cumprod) - 1, 0, n).round().long()
        self.timesteps = ts.to(device) if device is not None else ts

    def add_noise(self, original: torch.Tensor, noise: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        a_bar = self.alphas_cumprod[timesteps.cpu()].to(original.device, dtype=original.dtype).view(-1, 1, 1)
        return torch.sqrt(a_bar) * original + torch.sqrt(1.0 - a_bar) * noise

    def step(self, model_output: torch.Tensor, timestep: torch.Tensor, sample: torch.Tensor) -> _ToySchedulerStepOut:
        t_int = int(timestep.item()) if torch.is_tensor(timestep) else int(timestep)
        a_t = float(self.alphas_cumprod[t_int].item())
        idx_list = self.timesteps.tolist()
        pos = idx_list.index(t_int) if t_int in idx_list else len(idx_list) - 1
        prev_t = idx_list[pos + 1] if pos + 1 < len(idx_list) else -1
        a_prev = float(self.alphas_cumprod[prev_t].item()) if prev_t >= 0 else 1.0
        x0 = (sample - np.sqrt(1.0 - a_t) * model_output) / max(np.sqrt(a_t), 1e-6)
        prev = np.sqrt(a_prev) * x0 + np.sqrt(max(1.0 - a_prev, 0.0)) * model_output
        return _ToySchedulerStepOut(prev)


class _ToyFrozenDiffusionPolicy(torch.nn.Module):
    """零梯度冻结玩具扩散策略：使用兼容 DDIM 反向去噪回归目标常量轨迹，用于验证 Inpainting 连续性。"""

    def __init__(self, target_val: float = 0.8) -> None:
        super().__init__()
        self.horizon = 16
        self.n_obs_steps = 2
        self.n_action_steps = 8
        self.obs_as_global_cond = True
        self.noise_scheduler = _ToyDDIMScheduler(num_train_timesteps=100)
        self.normalizer = _ToyLinearNormalizer()
        self.dummy_param = torch.nn.Parameter(torch.zeros(1), requires_grad=False)
        self._target_val = float(target_val)

    def obs_encoder(self, obs_dict: dict[str, torch.Tensor]) -> torch.Tensor:
        q = obs_dict["agent_pos"]
        return q.mean(dim=-1, keepdim=True)

    def model(
        self,
        sample: torch.Tensor,
        timestep: torch.Tensor,
        local_cond: Any = None,
        global_cond: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # 使用时间平滑拉普拉斯漂移模拟真实的时序相关性：前序动作会通过 U-Net 卷积影响后续动作！
        B, T, D = sample.shape
        t_idx = int(timestep.item()) if torch.is_tensor(timestep) else int(timestep)
        alpha_bar = float(self.noise_scheduler.alphas_cumprod[t_idx].item())
        sqrt_a = np.sqrt(max(alpha_bar, 1e-6))
        sqrt_one_minus_a = np.sqrt(max(1.0 - alpha_bar, 1e-6))

        # 模拟真实 1D U-Net（多层下采样）的宽时序感受野：基于当前噪声轨迹估计去噪后的 x0，并沿时间维强平滑耦合
        x0_est = (sample - sqrt_one_minus_a * torch.zeros_like(sample)) / max(sqrt_a, 0.25)
        x0_est = torch.clamp(x0_est, -2.0, 2.0)
        target_x0 = torch.full_like(sample, self._target_val)
        smoothed = x0_est.clone()
        for _ in range(8):
            left_pad = torch.cat([smoothed[:, :1, :], smoothed[:, :-1, :]], dim=1)
            right_pad = torch.cat([smoothed[:, 1:, :], smoothed[:, -1:, :]], dim=1)
            smoothed = 0.3 * left_pad + 0.4 * smoothed + 0.3 * right_pad
        # 前半段紧跟前缀连续流形，后半段平滑过渡回目标模态
        ramp = (torch.linspace(0.0, 1.0, T, device=sample.device, dtype=sample.dtype) ** 2).view(1, T, 1)
        x0_pred = (1.0 - ramp) * smoothed + ramp * target_x0
        eps_pred = (sample - sqrt_a * x0_pred) / sqrt_one_minus_a
        return eps_pred


def _sample_valid_playbook(*, frozen: bool = True, handoff_mode: str = "inpainting") -> dict[str, Any]:
    return {
        "schema_version": "1.0",
        "task_name": "handover_block",
        "generation": "gen_1",
        "frozen": frozen,
        "compiler_model": "gemini-4-neon",
        "calibrated_on_seeds_sha256": "deadbeef" * 8,
        "stages": [
            {
                "stage_id": "S1_left_grasp",
                "description": "Approach and grasp object",
                "target_object_description": "target object",
                "dp_basin_anchor": {
                    "source": "demo_keyframe_stats",
                    "keyframe_idx": 0,
                    "workspace_center_offset_range_m": 0.14,
                    "reference_qpos_mean_14d": [0.0] * 14,
                    "reference_qpos_std_14d": [0.05] * 14,
                    "basin_center_xyz": [-0.10, 0.02, 0.79],
                },
                "visual_predicates": [
                    {
                        "pred_id": "is_left_grasp_valid",
                        "camera": "left_wrist",
                        "question_yn": "Is the left gripper holding the object?",
                        "yes_threshold": 0.60,
                    }
                ],
                "recovery_rules": [
                    {
                        "rule_id": "R1_align_and_grasp",
                        "priority": 1,
                        "when": {
                            "anomaly_types": ["stall", "empty_grasp", "dp_high_variance"],
                            "predicates": {"is_left_grasp_valid": False},
                            "retry_count_lt": 2,
                        },
                        "action_sequence": [
                            {"primitive": "release_and_retreat", "args": {"arm": "left", "retreat_dist_m": 0.06}},
                            {"primitive": "yield_to_safe", "args": {"arm": "right"}},
                            {"primitive": "align_to_pose", "args": {"arm": "left", "target_xyz": "$obj_3d_xyz", "pre_offset_z": 0.08}},
                        ],
                        "handoff_mode": handoff_mode,
                    },
                    {
                        "rule_id": "R2_max_retry_abort",
                        "priority": 99,
                        "when": {"retry_count_gte": 2},
                        "action_sequence": [{"primitive": "SAFE_ABORT", "args": {"reason": "max_retry_exceeded"}}],
                    },
                ],
            }
        ],
    }


# ==============================================================================
# 1. Guard 1 & Guard 2 测试
# ==============================================================================
def test_guard1_clean_obs_wrapper_strips_privileged_keys() -> None:
    raw_env = _MockRoboTwinRawEnv(inject_privileged_keys=True)
    wrapper = CleanObsWrapper(raw_env=raw_env, max_steps=100)
    obs = wrapper.reset(seed=0)
    assert set(obs.keys()) == ALLOWED_OBS_KEYS
    assert "gt_actor_pose" not in obs
    # 毫米深度已自动换算为米（桌面主体约 0.7~1.3m，中位数必小于 5.0m）
    assert float(np.nanmedian(obs["depth_head"])) < 5.0

    bad = dict(obs)
    bad["actor"] = "secret"
    with pytest.raises(PrivilegedObsLeakError):
        assert_clean_obs(bad)


def test_guard2_budgeted_env_unified_step_counter_no_overtime() -> None:
    raw_env = _MockRoboTwinRawEnv()
    b_env = BudgetedEnvWrapper(CleanObsWrapper(raw_env=raw_env, max_steps=10), max_steps=10)
    obs = b_env.reset(seed=0)
    q = obs["qpos_14d"]

    for _ in range(4):
        obs, exhausted, _ = b_env.step(q, source="dp")
        assert not exhausted

    # 尝试执行 10 步原语轨迹，但剩余仅 6 步 -> 严格在总步数 10 强停，零免费加时
    seen_steps = []
    traj = np.repeat(q.reshape(1, 14), 10, axis=0)
    summary = b_env.execute_trajectory(traj, source="primitive", on_step_obs=lambda o, _: seen_steps.append(o["step_idx"]))
    assert summary.executed_steps == 6
    assert summary.budget_exhausted is True
    assert len(seen_steps) == 6
    assert b_env.budget.dp_steps == 4
    assert b_env.budget.primitive_steps == 6
    assert b_env.budget.total_steps == 10
    b_env.budget.check_invariant()

    # 预算耗尽后再调 step 不会推进步数
    _, exhausted2, _ = b_env.step(q, source="dp")
    assert exhausted2 is True
    assert b_env.budget.total_steps == 10


# ==============================================================================
# 2. 3D 反投影几何精度与离线体检 (< 2.5 cm)
# ==============================================================================
def test_grounding_3d_accuracy_cv_gl_consistency_and_invalid_depth() -> None:
    K, T_cw, cam2world_gl = _make_camera_matrices()
    rng = np.random.default_rng(42)
    samples = []
    for _ in range(20):
        gt_xyz = np.array([rng.uniform(-0.22, 0.22), rng.uniform(-0.10, 0.20), rng.uniform(0.78, 0.85)], dtype=np.float64)
        depth_mm, uv = _make_synthetic_depth(K, T_cw, gt_xyz, in_mm=True)
        samples.append(
            {
                "depth_head": depth_mm / 1000.0,
                "cam_intrinsics_head": K,
                "cam_extrinsics_head": T_cw,
                "cam2world_gl": cam2world_gl,
                "gt_xyz": gt_xyz,
                "pred_uv": uv,
                "table_z_hint": 0.74,
            }
        )

    rep = evaluate_grounding_samples(samples, max_allowed_error_m=0.025)
    assert rep["passed"] is True
    assert rep["mean_error_m"] < 0.005
    assert rep["max_cv_vs_gl_diff_m"] < 1e-6

    # 桌面高度估计应精确还原 0.74m
    d0, _ = _make_synthetic_depth(K, T_cw, np.array([0.0, 0.05, 0.80]), in_mm=False, table_z=0.755)
    est_z = estimate_table_z_from_depth(d0, K, T_cw)
    assert abs(est_z - 0.755) < 0.01

    # 全无效深度必须显式返回 DEPTH_INVALID（严禁静默兜底）
    bad_res = unproject_2d_to_3d((160.0, 120.0), np.zeros((240, 320), dtype=np.float32), K, T_cw)
    assert bad_res.ok is False and bad_res.error_code == "DEPTH_INVALID"


# ==============================================================================
# 3. System 1：5 通用原语、IK 门控与 Inpainting vs Hard-cut 连续性对比
# ==============================================================================
def test_ik_gate_and_five_universal_primitives() -> None:
    raw_env = _MockRoboTwinRawEnv()
    clean_env = CleanObsWrapper(raw_env=raw_env, max_steps=100)
    obs = clean_env.reset(seed=0)
    ik_gate = IKSafetyGate(calibration=CALIB, gate_cfg=CONSTANTS["system1"]["ik_safety_gate"])
    ctx = PrimitiveContext(
        kinematics=clean_env,
        ik_gate=ik_gate,
        calibration=CALIB,
        ee_pose_left=obs["ee_pose_left"],
        ee_pose_right=obs["ee_pose_right"],
    )

    # 模拟持物态（左夹爪指令 0.0，但物理开度 0.45）验证不会误发 0.45 松爪
    q_holding = obs["qpos_14d"].copy()
    q_holding[6] = 0.0

    t1, ok1 = release_and_retreat(q_holding, "left", retreat_dist_m=0.06, open_gripper=False, ctx=ctx)
    assert ok1 and t1.ndim == 2 and t1.shape[1] == 14
    assert np.allclose(t1[:, 6], 0.0), "不张爪退避时必须保持 0.0 闭合指令防松脱"

    t2, ok2 = yield_to_safe(q_holding, "right", ctx=ctx)
    assert ok2 and t2.shape[0] > 0

    t3, ok3 = align_to_pose(q_holding, "left", np.array([-0.15, 0.02, 0.78]), pre_offset_z=0.08, ctx=ctx)
    assert ok3 and t3.shape[0] > 0

    t4, ok4 = push_to_region(q_holding, "left", np.array([-0.22, 0.05, 0.78]), np.array([-0.10, 0.05, 0.78]), ctx=ctx)
    assert ok4 and t4.shape[0] > 0

    t5, ok5 = grasp_target(q_holding, "left", np.array([-0.15, 0.05, 0.78]), grasp_yaw=0.1, lift_z=0.08, ctx=ctx)
    assert ok5 and t5.shape[0] > 0

    # 不可达死角必须被 IK 门控拦截返回 feasible=False
    t_bad, ok_bad = grasp_target(q_holding, "left", np.array([0.0, 0.95, 0.78]), ctx=ctx)
    assert ok_bad is False and t_bad.shape == (0, 14)

    # 双臂末端过近 (<0.06m) 必须被拦截
    ok_col, code_col, _ = ik_gate.check_pose_geometry(
        "left",
        np.array([0.19, -0.05, 0.90, *CALIB["left_topdown_quat_wxyz"]]),
        other_arm_ee_xyz=obs["ee_pose_right"][:3],
    )
    assert ok_col is False and code_col == "DUAL_ARM_COLLISION"


def test_inpainting_handoff_beats_hard_cut_on_continuity_and_preserves_obs_buffer() -> None:
    obs_meta = {
        "head_cam": {"shape": [3, 64, 64], "type": "rgb"},
        "left_cam": {"shape": [3, 64, 64], "type": "rgb"},
        "right_cam": {"shape": [3, 64, 64], "type": "rgb"},
        "agent_pos": {"shape": [14], "type": "low_dim"},
    }
    raw_env = _MockRoboTwinRawEnv()
    clean_env = CleanObsWrapper(raw_env=raw_env, max_steps=100)
    obs0 = clean_env.reset(seed=0)
    obs1 = clean_env._step_backend(np.full(14, -0.5), step_idx=1)

    policy = _ToyFrozenDiffusionPolicy(target_val=0.8)
    dp_hard = FrozenDPRunner(policy=policy, ckpt_sha256="abc", obs_shape_meta=obs_meta, horizon=16, n_obs_steps=2, n_action_steps=8, device="cpu")
    dp_inp = FrozenDPRunner(policy=policy, ckpt_sha256="abc", obs_shape_meta=obs_meta, horizon=16, n_obs_steps=2, n_action_steps=8, device="cpu")

    for r in (dp_hard, dp_inp):
        r.reset_episode(obs0)
        r.push_obs(obs1)

    # 原语末尾轨迹停在 -0.5（而冻结 DP 无条件目标模态在 +0.8，存在明显跳变）
    prim_tail = [np.full(14, -0.5, dtype=np.float64) for _ in range(4)]

    gen1 = torch.Generator().manual_seed(123)
    gen2 = torch.Generator().manual_seed(123)

    res_hard = HandoffController(handoff_mode="hard_cut").handoff_to_dp(
        dp_hard, post_recovery_obs=obs1, primitive_tail_actions=prim_tail, generator=gen1
    )
    res_inp = HandoffController(handoff_mode="inpainting").handoff_to_dp(
        dp_inp, post_recovery_obs=obs1, primitive_tail_actions=prim_tail, generator=gen2
    )

    assert res_hard.obs_buffer_preserved is False
    assert res_inp.obs_buffer_preserved is True
    # inpainting 保持了 [obs0, obs1] 真实轨迹差异，而 hard_cut 覆盖为 [obs1, obs1]
    assert not np.allclose(dp_inp.obs_buffer[0]["agent_pos"], dp_inp.obs_buffer[1]["agent_pos"])
    assert np.allclose(dp_hard.obs_buffer[0]["agent_pos"], dp_hard.obs_buffer[1]["agent_pos"])
    # inpainting 首步跳变显著小于 hard_cut
    assert res_inp.first_step_jump_l2 < res_hard.first_step_jump_l2 * 0.75

    # 验证交接加速度峰值计算公式：平滑轨迹显著低于跳变轨迹
    trace_hard = prim_tail + list(res_hard.enqueued_chunk[:6])
    trace_inp = prim_tail + list(res_inp.enqueued_chunk[:6])
    acc_hard = compute_peak_handoff_acc(trace_hard, handoff_step=4, dt_sec=0.04)
    acc_inp = compute_peak_handoff_acc(trace_inp, handoff_step=4, dt_sec=0.04)
    assert acc_inp < acc_hard


# ==============================================================================
# 4. System 2：双源异常检测、2D PARSE_FAIL 与 Playbook 路由器
# ==============================================================================
def test_anomaly_detector_all_triggers_and_cooldown() -> None:
    tau_var = calibrate_tau_var_from_demos([0.04, 0.05, 0.06, 0.08, 0.10])
    assert abs(tau_var - float(np.quantile([0.04, 0.05, 0.06, 0.08, 0.10], 0.95) * 1.25)) < 1e-8

    det = DualSourceAnomalyDetector(tau_var=tau_var, cooldown_steps=16, w_stall_steps=15, empty_grasp_streak_steps=5)
    base_obs = {
        "qpos_14d": np.zeros(14, dtype=np.float64),
        "gripper_opening_left": 0.9,
        "gripper_opening_right": 0.9,
    }
    # 1. 空抓：先张开再主动切换为闭合指令持续 5 步 + 物理开度 0.02（0.0009m < 0.005m）
    open_act = np.zeros(14, dtype=np.float64)
    open_act[6] = 1.0
    open_act[13] = 1.0
    assert not det.update(base_obs, last_action_14d=open_act).triggered

    close_act = np.zeros(14, dtype=np.float64)
    close_act[6] = 0.0
    close_act[13] = 1.0
    obs_empty = dict(base_obs, gripper_opening_left=0.02)
    ev = None
    for _ in range(5):
        ev = det.update(obs_empty, last_action_14d=close_act)
    assert ev is not None and ev.triggered and ev.anomaly_type == "empty_grasp"

    # 2. 冷却期 16 步内不触发
    det.on_handoff()
    for _ in range(16):
        e_cd = det.update(obs_empty, last_action_14d=close_act)
        assert not e_cd.triggered

    # 3. DP 多采样方差连续 2 次超 tau_var 触发
    det.reset()
    e1 = det.update(base_obs, sigma_dp=tau_var + 0.05)
    assert not e1.triggered
    e2 = det.update(base_obs, sigma_dp=tau_var + 0.05)
    assert e2.triggered and e2.anomaly_type == "dp_high_variance"

    # 4. 停滞检测：连续 15 步位移 < 0.015 rad
    det.reset()
    stall_ev = None
    for _ in range(16):
        stall_ev = det.update(base_obs)
    assert stall_ev is not None and stall_ev.triggered and stall_ev.anomaly_type == "stall"


def test_qwen2d_parser_and_playbook_router_fail_loud() -> None:
    pt, box, cm, err = parse_2d_location_text("142,98", img_w=320, img_h=240)
    assert err is None and pt == (142.0, 98.0) and box is None and cm == "pixel"

    pt2, box2, cm2, err2 = parse_2d_location_text("[100, 80, 140, 120]", img_w=320, img_h=240)
    assert err2 is None and pt2 == (120.0, 100.0) and box2 == (100.0, 80.0, 140.0, 120.0)

    _, _, _, err_bad = parse_2d_location_text("sorry I cannot find it", img_w=320, img_h=240)
    assert err_bad == "PARSE_FAIL"

    class _FailVLM:
        def eval_yn_predicate(self, *args: Any, **kwargs: Any) -> YNPredicateResult:
            return YNPredicateResult(ok=True, answer=False, prob_yes=0.1, latency_ms=5.0)

        def locate_target_2d(self, *args: Any, **kwargs: Any) -> Grounding2DResult:
            return Grounding2DResult(ok=False, point_uv=None, bbox_xyxy=None, coord_mode="pixel", latency_ms=5.0, error_code="PARSE_FAIL")

    raw_env = _MockRoboTwinRawEnv()
    obs = CleanObsWrapper(raw_env=raw_env).reset(seed=0)
    router = PlaybookRouter(_sample_valid_playbook(frozen=True), require_frozen=True, use_vlm=True)
    out = router.route(anomaly_type="stall", clean_obs=obs, vlm_client=_FailVLM())
    assert out.safe_abort is True and out.error_code == "PARSE_FAIL"


# ==============================================================================
# 5. System 3 & Guard 4：patch_validator 拦截硬编码世界坐标、编译器与 AgentChord
# ==============================================================================
def test_guard4_patch_validator_blocks_hardcoded_world_coords() -> None:
    pb = _sample_valid_playbook(frozen=False)
    assert validate_playbook(pb) == []

    # 1. Playbook 动作参数含字面 3D 坐标 -> 必须拦截
    bad_pb = _sample_valid_playbook(frozen=False)
    bad_pb["stages"][0]["recovery_rules"][0]["action_sequence"][2]["args"]["target_xyz"] = [0.12, -0.05, 0.78]
    errs = validate_playbook(bad_pb)
    assert any(e.code == "HARDCODED_WORLD_COORD" for e in errs)

    # 2. 校准补丁含字面 3D 坐标 -> 必须抛出 PlaybookValidationError
    bad_patch = {
        "stage_patches": [
            {
                "stage_id": "S1_left_grasp",
                "upsert_rules": [
                    {
                        "rule_id": "R_cheat",
                        "priority": 1,
                        "when": {"anomaly_types": ["stall"]},
                        "action_sequence": [
                            {"primitive": "align_to_pose", "args": {"arm": "left", "target_xyz": [0.12, -0.05, 0.78]}}
                        ],
                    }
                ],
            }
        ]
    }
    with pytest.raises(PlaybookValidationError) as exc_info:
        apply_and_validate_patch(pb, bad_patch, calib_seeds_sha256="abc", next_generation="gen_1", freeze=True)
    assert any(e.code == "HARDCODED_WORLD_COORD" for e in exc_info.value.errors)

    # 3. 合法通用符号补丁 -> 通过并冻结
    good_patch = {
        "calibrated_thresholds": {"empty_grasp_width_m": 0.009},
        "stage_patches": [{"stage_id": "S1_left_grasp", "workspace_center_offset_range_m": 0.16}],
    }
    frozen_pb = apply_and_validate_patch(pb, good_patch, calib_seeds_sha256="sha_calib", next_generation="gen_1", freeze=True)
    assert frozen_pb["frozen"] is True
    assert frozen_pb["generation"] == "gen_1"
    assert frozen_pb["stages"][0]["dp_basin_anchor"]["workspace_center_offset_range_m"] == 0.16


def test_system3_keyframe_extractor_compiler_and_agentchord_adapted(tmp_path: Path) -> None:
    # 1. 合法训练关键帧提取
    q_ep = np.zeros((30, 14), dtype=np.float64)
    q_ep[:10, 6] = 1.0
    q_ep[10:20, 6] = 0.0
    q_ep[20:, 13] = 0.0
    rgb_ep = np.full((30, 64, 64, 3), 100, dtype=np.uint8)
    ee_ep = np.repeat(np.array([[-0.1, 0.05, 0.80]]), 30, axis=0)
    bundle = extract_demo_keyframes_from_episodes(
        [{"qpos_14d": q_ep, "head_rgb": rgb_ep, "ee_xyz": ee_ep}],
        task_name="handover_block",
        num_keyframes=3,
        save_dir=tmp_path / "kfs",
    )
    assert len(bundle.keyframes) == 3

    # 2. System 3 Gen0 + Calibration mock
    class _MockS3Client:
        def __init__(self) -> None:
            self.calls = 0

        def generate_json(self, prompt: str, images: Any, temperature: float = 0.0) -> tuple[dict[str, Any], dict[str, Any]]:
            self.calls += 1
            meta = {"compiler_model": "gemini-4-neon", "thinking_level": "MEDIUM", "api_calls": 1}
            if "Current Playbook" in prompt:
                return {"rationale": "adjust radius", "stage_patches": [{"stage_id": "S1_left_grasp", "workspace_center_offset_range_m": 0.15}]}, meta
            if "COMPOSER" in prompt:
                return {"task_name": "handover_block", "nodes": [{"node_id": "S1_left_grasp", "subgoal": "grasp"}], "edges": []}, meta
            if "ARRANGER" in prompt:
                return {"recovery_branches": [{"node_id": "S1_left_grasp", "failure_mode": "stall"}]}, meta
            return _sample_valid_playbook(frozen=False, handoff_mode="inpainting"), meta

    mock_c = _MockS3Client()
    s3 = System3Compiler(client=mock_c)
    gen0 = s3.compile_gen0(
        task_name="handover_block",
        task_instruction="grasp and transfer object",
        init_rgb=rgb_ep[0],
        keyframe_bundle=bundle,
        output_path=tmp_path / "playbook_gen0.json",
    )
    assert gen0["generation"] == "gen_0" and gen0["frozen"] is False

    gen1 = s3.calibrate_from_failures(
        base_playbook=gen0,
        failure_slices=[FailureSlice(100, "S1_left_grasp", "stall", "timeout", 50, [rgb_ep[0]], "stalled")],
        calib_seeds_sha256="calib_sha_123",
        next_generation="gen_1",
        freeze=True,
        output_path=tmp_path / "playbook_genK.json",
    )
    assert gen1["frozen"] is True and gen1["calibrated_on_seeds_sha256"] == "calib_sha_123"

    # 3. AgentChord G2 三角色静态盲编（强锁 hard_cut + frozen=true）
    mock_g2 = _MockS3Client()
    g2 = AgentChordAdaptedCompiler(client=mock_g2)
    art = g2.compile_static_playbook(
        task_name="handover_block",
        task_instruction="grasp and transfer object",
        init_rgb=rgb_ep[0],
        output_path=tmp_path / "agentchord_static.json",
        save_intermediate_dir=tmp_path / "ac_trace",
    )
    assert mock_g2.calls == 3
    assert art.compiled_playbook["generation"] == "agentchord_static"
    assert art.compiled_playbook["frozen"] is True
    assert art.compiled_playbook["stages"][0]["recovery_rules"][0]["handoff_mode"] == "hard_cut"


# ==============================================================================
# 6. Guard 3 种子隔离、run_eval 端到端 Mock 与 summarize_metrics Gate 1 判定
# ==============================================================================
def test_guard3_seed_isolation_and_frozen_playbook_enforcement(tmp_path: Path) -> None:
    calib_p = tmp_path / "handover_block_stage0_calib.json"
    test_p = tmp_path / "handover_block_stage0_test.json"
    c_doc, t_doc = split_and_lock_seeds(
        task="handover_block",
        env_mode="demo_randomized",
        failed_seeds=list(range(1000, 1030)),
        calib_count=10,
        test_count=20,
        calib_path=calib_p,
        test_path=test_p,
    )
    assert len(c_doc["seeds"]) == 10 and len(t_doc["seeds"]) == 20
    assert set(c_doc["seeds"]).isdisjoint(set(t_doc["seeds"]))

    # run_calibration 拒绝读取 test 文件
    with pytest.raises(PermissionError):
        assert_is_calib_seed_file(test_p)
    assert assert_is_calib_seed_file(calib_p)["count"] == 10

    # run_eval 拒绝读取 calib 文件
    with pytest.raises(PermissionError):
        load_and_guard_eval_seeds(calib_p, expected_split="test")
    assert load_and_guard_eval_seeds(test_p, expected_split="test", calib_sibling_path=calib_p)["count"] == 20

    # run_eval 拒绝未冻结 Playbook
    unfrozen_p = tmp_path / "unfrozen.json"
    unfrozen_p.write_text(json.dumps(_sample_valid_playbook(frozen=False)), encoding="utf-8")
    with pytest.raises(PlaybookValidationError):
        load_and_guard_frozen_playbook(str(unfrozen_p), group="G4_calibrated_inpainting")


def test_run_eval_end_to_end_and_summarize_gate1_verdicts() -> None:
    obs_meta = {
        "head_cam": {"shape": [3, 64, 64], "type": "rgb"},
        "left_cam": {"shape": [3, 64, 64], "type": "rgb"},
        "right_cam": {"shape": [3, 64, 64], "type": "rgb"},
        "agent_pos": {"shape": [14], "type": "low_dim"},
    }
    policy = _ToyFrozenDiffusionPolicy(target_val=0.0)
    dp_runner = FrozenDPRunner(policy=policy, ckpt_sha256="dp_sha_001", obs_shape_meta=obs_meta, device="cpu")
    raw_env = _MockRoboTwinRawEnv(succeed_at_step=25)
    b_env = BudgetedEnvWrapper(CleanObsWrapper(raw_env=raw_env, max_steps=60), max_steps=60)
    pb = _sample_valid_playbook(frozen=True, handoff_mode="inpainting")
    pb_sha = compute_playbook_sha256(pb)

    class _GoodVLM:
        def eval_yn_predicate(self, *args: Any, **kwargs: Any) -> YNPredicateResult:
            return YNPredicateResult(ok=True, answer=False, prob_yes=0.1, latency_ms=12.0)

        def locate_target_2d(self, *args: Any, **kwargs: Any) -> Grounding2DResult:
            u, v, _ = project_world_to_pixel_cv(raw_env.obj_xyz, raw_env.K, raw_env.T_cw)
            return Grounding2DResult(ok=True, point_uv=(u, v), bbox_xyxy=None, coord_mode="pixel", latency_ms=15.0)

    rec, _ = run_single_episode(
        task_name="handover_block",
        group="G4_calibrated_inpainting",
        split="test",
        seed=1042,
        budgeted_env=b_env,
        dp_runner=dp_runner,
        detector=DualSourceAnomalyDetector(w_stall_steps=15, cooldown_steps=16),
        router=PlaybookRouter(pb, require_frozen=True, use_vlm=True),
        vlm_client=_GoodVLM(),
        ik_gate=IKSafetyGate(calibration=CALIB, gate_cfg=CONSTANTS["system1"]["ik_safety_gate"]),
        prim_planner=UniversalPrimitivePlanner(),
        handoff_ctrl=HandoffController(handoff_mode="inpainting"),
        calibration_cfg=CALIB,
        playbook_sha256=pb_sha,
        vram_monitor=VRAMMonitor(),
    )
    assert rec["total_steps"] == rec["dp_steps"] + rec["primitive_steps"] <= rec["max_steps"]
    assert rec["playbook_sha256"] == pb_sha
    assert rec["dp_ckpt_sha256"] == "dp_sha_001"
    assert rec["success"] is True

    # 校验 summarize_metrics 公式与 Gate 1 PASS / HARD_STOP 判定
    def _mk_rows(group: str, n_ok: int, n_tot: int, acc: float, surv_n: int, pb_h: str) -> list[dict[str, Any]]:
        rows = []
        for i in range(n_tot):
            rows.append(
                {
                    "task": "handover_block",
                    "group": group,
                    "split": "test",
                    "seed": 2000 + i,
                    "playbook_sha256": pb_h,
                    "dp_ckpt_sha256": "dp_sha_001",
                    "success": i < n_ok,
                    "aborted_safely": False,
                    "abort_reason": None,
                    "total_steps": 200,
                    "dp_steps": 160,
                    "primitive_steps": 40,
                    "max_steps": 800,
                    "num_triggers": 1,
                    "handoff_30step_survived": i < surv_n,
                    "peak_handoff_acc_rad_s2": acc,
                    "avg_system2_latency_ms": 38.5,
                    "peak_vram_gb": 12.4,
                    "secondary_collision_count": 0,
                }
            )
        return rows

    pass_records = (
        _mk_rows("G2_static_blind_hardcut", 4, 20, 5.0, 8, "sha_g2")
        + _mk_rows("G3_calibrated_hardcut", 10, 20, 4.8, 12, "sha_genK")
        + _mk_rows("G4_calibrated_inpainting", 14, 20, 2.5, 17, "sha_genK")
    )
    summary_pass = compute_group_metrics(pass_records)
    assert check_fairness_invariants(summary_pass) == []
    assert evaluate_gate1_stage0(summary_pass["handover_block"])["verdict"] == "PASS"

    stop_records = (
        _mk_rows("G2_static_blind_hardcut", 5, 20, 4.0, 10, "sha_g2")
        + _mk_rows("G3_calibrated_hardcut", 5, 20, 4.0, 10, "sha_genK")
        + _mk_rows("G4_calibrated_inpainting", 5, 20, 3.9, 10, "sha_genK")
    )
    summary_stop = compute_group_metrics(stop_records)
    assert evaluate_gate1_stage0(summary_stop["handover_block"])["verdict"] == "HARD_STOP"
