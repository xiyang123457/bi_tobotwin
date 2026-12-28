"""Recovery MVP v1.1 专项单元测试：覆盖 4 项通用架构修复与防作弊边界。"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import yaml

from recovery_mvp.env_wrapper.clean_obs_wrapper import CleanObsWrapper
from recovery_mvp.system1.frozen_dp_runner import FrozenDPRunner
from recovery_mvp.system1.ik_safety_gate import IKSafetyGate
from recovery_mvp.system1.inpainting_handoff import HandoffController, compute_peak_handoff_acc
from recovery_mvp.system1.universal_primitives import (
    PrimitiveContext,
    UniversalPrimitivePlanner,
    align_to_pose,
    push_to_region,
)
from recovery_mvp.system2.anomaly_detector import DualSourceAnomalyDetector
from recovery_mvp.system2.playbook_router import PlaybookRouter
from recovery_mvp.system2.qwen3b_client import Grounding2DResult, YNPredicateResult
from recovery_mvp.system3.patch_validator import (
    PlaybookValidationError,
    apply_and_validate_patch,
    validate_patch_payload,
    validate_playbook,
)
from recovery_mvp.tests.test_mvp_full_pipeline import (
    _MockRoboTwinRawEnv,
    _ToyDDIMScheduler,
    _ToyFrozenDiffusionPolicy,
    _ToyLinearNormalizer,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CONSTANTS = yaml.safe_load((REPO_ROOT / "recovery_mvp/configs/constants.yaml").read_text(encoding="utf-8"))
CALIB = CONSTANTS["robot_calibration"]


def _obs_from_q(
    q14: np.ndarray,
    *,
    open_l: float = 0.9,
    open_r: float = 0.9,
    ee_l: tuple[float, float, float] = (-0.18, 0.0, 0.80),
    ee_r: tuple[float, float, float] = (0.18, 0.0, 0.80),
    step_idx: int = 0,
) -> dict[str, Any]:
    return {
        "rgb_head": np.zeros((64, 64, 3), dtype=np.uint8),
        "depth_head": np.full((64, 64), 0.9, dtype=np.float32),
        "cam_intrinsics_head": np.eye(3, dtype=np.float64),
        "cam_extrinsics_head": np.eye(4, dtype=np.float64),
        "rgb_left_wrist": np.zeros((64, 64, 3), dtype=np.uint8),
        "rgb_right_wrist": np.zeros((64, 64, 3), dtype=np.uint8),
        "qpos_14d": np.asarray(q14, dtype=np.float64).reshape(14),
        "ee_pose_left": np.array([*ee_l, 1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        "ee_pose_right": np.array([*ee_r, 1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        "gripper_opening_left": float(open_l),
        "gripper_opening_right": float(open_r),
        "step_idx": int(step_idx),
        "max_steps": 800,
    }


# ==============================================================================
# 修复 1：异常检测器物理状态机防误报 + 真实异常 100% 触发
# ==============================================================================
def test_v1_1_fix1_anomaly_detector_zero_false_positives_and_true_triggers() -> None:
    assert CONSTANTS["mvp_version"] in ("v1.1", "v1.2", "v1.3")
    det = DualSourceAnomalyDetector.from_constants(CONSTANTS, tau_var=0.12)
    assert det.w_stall_steps >= 30
    assert 8 <= det.empty_grasp_streak_steps <= 10

    # 1. 正常合爪抓握（从 0.95 连续收缩到 0.54 并稳态保持）+ 轻微机械臂运动 -> 0 误触发，且进入稳态持物
    q = np.zeros(14, dtype=np.float64)
    open_act = np.zeros(14, dtype=np.float64)
    open_act[6] = 1.0
    open_act[13] = 1.0
    close_left_act = np.zeros(14, dtype=np.float64)
    close_left_act[6] = 0.0
    close_left_act[13] = 1.0

    # 先张开接近
    for i in range(5):
        q[0] = 0.02 * i
        ev = det.update(_obs_from_q(q, open_l=0.95, open_r=0.95, step_idx=i), last_action_14d=open_act)
        assert not ev.triggered

    # 正常合拢过程：物理开度从 0.95 骤降到 0.55（降幅 0.018m >> 0.008m），绝不能误报 slip
    closing_openings = [0.90, 0.80, 0.70, 0.60, 0.55, 0.54, 0.54, 0.54, 0.54, 0.54, 0.54, 0.54]
    for k, op in enumerate(closing_openings):
        q[1] = 0.01 * k
        ev = det.update(_obs_from_q(q, open_l=op, open_r=0.95, step_idx=5 + k), last_action_14d=close_left_act)
        assert not ev.triggered, f"正常合爪第 {k} 步误报: {ev}"
    assert det.is_steady_holding("left") is True
    assert det.is_steady_holding("right") is False

    # 2. 真实滑脱：已稳态持物后开度突降 > 0.008m -> 100% 触发 slip
    ev_slip = det.update(_obs_from_q(q, open_l=0.25, open_r=0.95, step_idx=20), last_action_14d=close_left_act)
    assert ev_slip.triggered and ev_slip.anomaly_type == "slip"
    assert det.is_steady_holding("left") is False

    # 3. 稳态持物后直接跌破 d_empty_m -> 同样 100% 触发 slip
    det.reset()
    for k in range(8):
        q[1] = 0.01 * k
        assert not det.update(_obs_from_q(q, open_l=0.40, open_r=0.95, step_idx=k), last_action_14d=close_left_act).triggered
    assert det.is_steady_holding("left") is True
    ev_drop = det.update(_obs_from_q(q, open_l=0.04, open_r=0.95, step_idx=10), last_action_14d=close_left_act)
    assert ev_drop.triggered and ev_drop.anomaly_type == "slip"

    # 4. 空闲闭爪待命臂（全程未动、未张开、闭爪待命）+ 另一臂正常微调 -> 0 误触发 empty_grasp / stall
    det.reset()
    q_idle = np.zeros(14, dtype=np.float64)
    idle_right_closed_act = np.zeros(14, dtype=np.float64)
    idle_right_closed_act[6] = 1.0  # 左臂张开工作
    idle_right_closed_act[13] = 0.0  # 右臂全程闭爪待命
    for step_i in range(30):
        q_idle[0] = 0.004 * step_i  # 左臂慢速微调（30 步共 0.12 rad），右臂完全不动
        ev = det.update(_obs_from_q(q_idle, open_l=0.95, open_r=0.02, step_idx=step_i), last_action_14d=idle_right_closed_act)
        assert not ev.triggered, f"空闲闭爪待命臂或慢速微调误触发: {ev}"

    # 5. 短暂交接停顿（20 步 < w_stall_steps=35）-> 0 误触发 stall
    det.reset()
    q_pause = np.zeros(14, dtype=np.float64)
    for step_i in range(20):
        ev = det.update(_obs_from_q(q_pause, open_l=0.95, open_r=0.95, step_idx=step_i), last_action_14d=open_act)
        assert not ev.triggered

    # 6. 真实主动空抓（张开 -> 慢速平滑合拢至空抓，每步降幅 0.0018m < 0.002m）：
    #    绝不可在中途误判稳态持物或误报 slip，必须在合拢到底后准确触发 empty_grasp！
    det.reset()
    assert not det.update(_obs_from_q(q_pause, open_l=0.95, open_r=0.95, step_idx=0), last_action_14d=open_act).triggered
    slow_empty_openings = [max(0.01, 0.90 - 0.04 * k) for k in range(30)]
    ev_eg = None
    for step_i, op in enumerate(slow_empty_openings):
        ev = det.update(_obs_from_q(q_pause, open_l=op, open_r=0.95, step_idx=1 + step_i), last_action_14d=close_left_act)
        if ev.triggered:
            ev_eg = ev
            break
    assert ev_eg is not None and ev_eg.anomaly_type == "empty_grasp", f"慢速空抓被误报为 {ev_eg}"
    assert det.is_steady_holding("left") is False

    # 7. 真实长时间双臂停滞（连续 w_stall_steps 步全静止）-> 100% 触发 stall
    det.reset()
    ev_stall = None
    for step_i in range(det.w_stall_steps + 1):
        ev_stall = det.update(_obs_from_q(q_pause, open_l=0.95, open_r=0.95, step_idx=step_i), last_action_14d=open_act)
    assert ev_stall is not None and ev_stall.triggered and ev_stall.anomaly_type == "stall"


# ==============================================================================
# 修复 2：多阶段 Playbook 自动推进（S1 -> S2 -> S3）+ 稳态持物防误松爪锁
# ==============================================================================
def _three_stage_playbook(*, include_anchors: bool = True) -> dict[str, Any]:
    s1_anchor: dict[str, Any] = {"source": "demo_keyframe_stats", "workspace_center_offset_range_m": 0.14}
    s2_anchor: dict[str, Any] = {"source": "demo_keyframe_stats", "workspace_center_offset_range_m": 0.10}
    s3_anchor: dict[str, Any] = {"source": "demo_keyframe_stats", "workspace_center_offset_range_m": 0.10}
    if include_anchors:
        s1_anchor["reference_qpos_mean_14d"] = [-0.1, 2.2, 1.4, 0.8, 1.0, 0.0, 0.7, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
        s2_anchor["reference_qpos_mean_14d"] = [-0.45, 1.8, 1.25, 0.5, 0.7, 0.0, 0.0, 0.7, 1.7, 0.6, 1.1, 0.4, 0.0, 1.0]
        s3_anchor["reference_qpos_mean_14d"] = [-0.25, 1.4, 0.95, 0.45, 0.8, 0.0, 1.0, 0.65, 2.0, 0.95, 1.05, 0.35, 0.0, 0.0]

    return {
        "schema_version": "1.0",
        "task_name": "generic_bimanual_task",
        "generation": "gen_1",
        "frozen": True,
        "compiler_model": "gemini-4-neon",
        "stages": [
            {
                "stage_id": "S1_stage",
                "description": "stage 1",
                "dp_basin_anchor": s1_anchor,
                "visual_predicates": [
                    {"pred_id": "p_s1_done", "camera": "head_camera", "question_yn": "Is stage 1 done?", "yes_threshold": 0.6}
                ],
                "recovery_rules": [
                    {
                        "rule_id": "r_s1_reset",
                        "priority": 10,
                        "when": {"anomaly_types": ["stall", "empty_grasp"], "predicates": {"p_s1_done": False}, "retry_count_lt": 2},
                        "action_sequence": [
                            {"primitive": "release_and_retreat", "args": {"arm": "left", "retreat_dist_m": 0.06, "open_gripper": True}},
                            {"primitive": "align_to_pose", "args": {"arm": "left", "target_qpos": "$stage_anchor_qpos"}},
                        ],
                        "handoff_mode": "inpainting",
                    },
                    {
                        "rule_id": "r_s1_abort",
                        "priority": 99,
                        "when": {"retry_count_gte": 2},
                        "action_sequence": [{"primitive": "SAFE_ABORT", "args": {"reason": "max_retry_exceeded"}}],
                        "handoff_mode": "inpainting",
                    },
                ],
            },
            {
                "stage_id": "S2_stage",
                "description": "stage 2",
                "dp_basin_anchor": s2_anchor,
                "visual_predicates": [
                    {"pred_id": "p_s2_held_left", "camera": "left_wrist", "question_yn": "Held left?", "yes_threshold": 0.6},
                    {"pred_id": "p_s2_done", "camera": "right_wrist", "question_yn": "Is stage 2 done?", "yes_threshold": 0.6},
                ],
                "recovery_rules": [
                    {
                        "rule_id": "r_s2_dropped_open_left",
                        "priority": 10,
                        "when": {
                            "anomaly_types": ["stall", "slip"],
                            "predicates": {"p_s2_held_left": False, "p_s2_done": False},
                            "retry_count_lt": 2,
                        },
                        "action_sequence": [
                            {"primitive": "release_and_retreat", "args": {"arm": "left", "retreat_dist_m": 0.06, "open_gripper": True}},
                            {"primitive": "align_to_pose", "args": {"arm": "left", "target_qpos": "$stage_anchor_qpos"}},
                        ],
                        "handoff_mode": "inpainting",
                    },
                    {
                        "rule_id": "r_s2_realign_keep_hold",
                        "priority": 20,
                        "when": {"anomaly_types": ["stall", "dp_high_variance"], "predicates": {"p_s2_done": False}, "retry_count_lt": 2},
                        "action_sequence": [
                            {"primitive": "release_and_retreat", "args": {"arm": "right", "retreat_dist_m": 0.06, "open_gripper": True}},
                            {"primitive": "align_to_pose", "args": {"arm": "left", "target_qpos": "$stage_anchor_qpos"}},
                        ],
                        "handoff_mode": "inpainting",
                    },
                    {
                        "rule_id": "r_s2_abort",
                        "priority": 99,
                        "when": {"retry_count_gte": 2},
                        "action_sequence": [{"primitive": "SAFE_ABORT", "args": {"reason": "max_retry_exceeded"}}],
                        "handoff_mode": "inpainting",
                    },
                ],
            },
            {
                "stage_id": "S3_stage",
                "description": "stage 3",
                "dp_basin_anchor": s3_anchor,
                "visual_predicates": [
                    {"pred_id": "p_s3_done", "camera": "head_camera", "question_yn": "Is stage 3 done?", "yes_threshold": 0.6}
                ],
                "recovery_rules": [
                    {
                        "rule_id": "r_s3_realign",
                        "priority": 10,
                        "when": {"anomaly_types": ["stall"], "predicates": {"p_s3_done": False}, "retry_count_lt": 2},
                        "action_sequence": [
                            {"primitive": "yield_to_safe", "args": {"arm": "left"}},
                            {"primitive": "align_to_pose", "args": {"arm": "right", "target_qpos": "$stage_anchor_qpos"}},
                        ],
                        "handoff_mode": "inpainting",
                    },
                    {
                        "rule_id": "r_s3_abort",
                        "priority": 99,
                        "when": {"retry_count_gte": 2},
                        "action_sequence": [{"primitive": "SAFE_ABORT", "args": {"reason": "max_retry_exceeded"}}],
                        "handoff_mode": "inpainting",
                    },
                ],
            },
        ],
    }


def test_v1_1_fix2_multistage_sync_and_steady_hold_safety_lock() -> None:
    pb = _three_stage_playbook(include_anchors=True)
    router = PlaybookRouter(pb, require_frozen=True, use_vlm=True, table_z=0.74)
    assert router.current_stage["stage_id"] == "S1_stage"

    class _MockStageVLM:
        def __init__(self, answers: dict[str, bool]) -> None:
            self.answers = answers

        def eval_yn_predicate(self, image: Any, question_yn: str, **kwargs: Any) -> YNPredicateResult:
            for k, v in self.answers.items():
                if k in question_yn:
                    return YNPredicateResult(ok=True, answer=v, prob_yes=0.9 if v else 0.1, latency_ms=2.0)
            return YNPredicateResult(ok=True, answer=False, prob_yes=0.1, latency_ms=2.0)

        def locate_target_2d(self, *args: Any, **kwargs: Any) -> Grounding2DResult:
            return Grounding2DResult(ok=True, point_uv=(32.0, 32.0), bbox_xyxy=None, coord_mode="pixel", latency_ms=2.0)

    # 1. 左臂稳态持物并抬离桌面 -> 自动从 S1 推进到 S2，且即使 VLM 误判 p_s2_held_left=False，
    #    持物安全锁也必须跳过 r_s2_dropped_open_left，严禁张开左爪扔物！
    q_s2 = np.array(pb["stages"][1]["dp_basin_anchor"]["reference_qpos_mean_14d"], dtype=np.float64)
    obs_s2 = _obs_from_q(q_s2, open_l=0.50, open_r=0.95, ee_l=(-0.10, -0.05, 0.95), ee_r=(0.15, -0.05, 0.90), step_idx=80)
    vlm_s2_noisy = _MockStageVLM({"stage 1": True, "Held left": False, "stage 2": False})
    out_s2 = router.route(
        anomaly_type="stall",
        clean_obs=obs_s2,
        vlm_client=vlm_s2_noisy,
        steady_hold_state={"left": True, "right": False},
    )
    assert out_s2.stage_id == "S2_stage"
    assert not out_s2.safe_abort
    assert out_s2.rule_id == "r_s2_realign_keep_hold"
    for act in out_s2.bound_actions:
        if act.primitive == "release_and_retreat" and act.args.get("arm") == "left":
            assert act.args.get("open_gripper", True) is False

    # 2. 右臂接手稳态持物 -> 自动推进到 S3
    q_s3 = np.array(pb["stages"][2]["dp_basin_anchor"]["reference_qpos_mean_14d"], dtype=np.float64)
    obs_s3 = _obs_from_q(q_s3, open_l=0.95, open_r=0.50, ee_l=(-0.20, -0.10, 0.95), ee_r=(0.15, 0.0, 0.95), step_idx=160)
    vlm_s3 = _MockStageVLM({"stage 2": True, "stage 3": False})
    sid_s3 = router.sync_stage(obs_s3, vlm_client=vlm_s3, steady_hold_state={"left": False, "right": True})
    assert sid_s3 == "S3_stage"

    # 3. 静态盲编手册（无 reference_qpos_mean_14d）同样靠 Playbook 谓词自动推进 S1 -> S2 -> S3
    pb_static = _three_stage_playbook(include_anchors=False)
    router_static = PlaybookRouter(pb_static, require_frozen=True, use_vlm=True, table_z=0.74)
    assert router_static.sync_stage(obs_s2, vlm_client=_MockStageVLM({"stage 1": True, "stage 2": False}), steady_hold_state={"left": True, "right": False}) == "S2_stage"
    assert router_static.sync_stage(obs_s3, vlm_client=_MockStageVLM({"stage 2": True, "stage 3": False}), steady_hold_state={"left": False, "right": True}) == "S3_stage"


# ==============================================================================
# 修复 3：前缀续写时间轴精确对齐 + 夹爪零非法插值 + PeakHandoffAcc 显著下降 >= 30%
# ==============================================================================
class _TimeIndexedToyPolicy(torch.nn.Module):
    """输出轨迹第 t 步值为 t * 0.1 的玩具冻结策略，用于验证时间原点零错位。"""

    def __init__(self) -> None:
        super().__init__()
        self.horizon = 16
        self.n_obs_steps = 2
        self.n_action_steps = 8
        self.obs_as_global_cond = True
        self.noise_scheduler = _ToyDDIMScheduler(num_train_timesteps=100)
        self.normalizer = _ToyLinearNormalizer()
        self.dummy_param = torch.nn.Parameter(torch.zeros(1), requires_grad=False)

    def obs_encoder(self, obs_dict: dict[str, torch.Tensor]) -> torch.Tensor:
        return obs_dict["agent_pos"].mean(dim=-1, keepdim=True)

    def model(self, sample: torch.Tensor, timestep: torch.Tensor, local_cond: Any = None, global_cond: Any = None) -> torch.Tensor:
        B, T, D = sample.shape
        t_idx = int(timestep.item()) if torch.is_tensor(timestep) else int(timestep)
        a_bar = float(self.noise_scheduler.alphas_cumprod[t_idx].item())
        sqrt_a = np.sqrt(max(a_bar, 1e-6))
        sqrt_1ma = np.sqrt(max(1.0 - a_bar, 1e-6))
        # 每步目标值为 0.1 * step_idx，但夹爪通道 [6, 13] 锁定为 1.0（验证不会被非夹爪软掩码错误插值）
        t_ramp = (torch.arange(T, device=sample.device, dtype=sample.dtype) * 0.1).view(1, T, 1).expand(B, T, D).clone()
        t_ramp[:, :, 6] = 1.0
        t_ramp[:, :, 13] = 1.0
        return (sample - sqrt_a * t_ramp) / sqrt_1ma


def test_v1_1_fix3_inpainting_time_alignment_gripper_safety_and_acc_drop() -> None:
    obs_meta = {
        "head_cam": {"shape": [3, 64, 64], "type": "rgb"},
        "left_cam": {"shape": [3, 64, 64], "type": "rgb"},
        "right_cam": {"shape": [3, 64, 64], "type": "rgb"},
        "agent_pos": {"shape": [14], "type": "low_dim"},
    }
    raw_env = _MockRoboTwinRawEnv()
    clean_env = CleanObsWrapper(raw_env=raw_env, max_steps=100)
    obs0 = clean_env.reset(seed=0)
    obs1 = clean_env._step_backend(np.full(14, 0.0), step_idx=1)

    # 1. 验证时间原点与 FrozenDPRunner.predict_action_chunk() 精确对齐（start = n_obs_steps - 1 = 1，不跳过未来 3-4 步）
    time_pol = _TimeIndexedToyPolicy()
    dp_ref = FrozenDPRunner(policy=time_pol, ckpt_sha256="t1", obs_shape_meta=obs_meta, horizon=16, n_obs_steps=2, n_action_steps=8, device="cpu")
    dp_inp = FrozenDPRunner(policy=time_pol, ckpt_sha256="t1", obs_shape_meta=obs_meta, horizon=16, n_obs_steps=2, n_action_steps=8, device="cpu")
    for r in (dp_ref, dp_inp):
        r.reset_episode(obs0)
        r.push_obs(obs1)

    ref_chunk = dp_ref.predict_action_chunk(generator=torch.Generator().manual_seed(7))
    prim_tail_zero = [np.zeros(14, dtype=np.float64) for _ in range(4)]
    res_time = HandoffController(
        handoff_mode="inpainting",
        k_prefix=int(CONSTANTS["system1"]["inpainting"]["k_prefix"]),
        soft_mask_weights=CONSTANTS["system1"]["inpainting"]["soft_mask_weights"],
    ).handoff_to_dp(dp_inp, post_recovery_obs=obs1, primitive_tail_actions=prim_tail_zero, generator=torch.Generator().manual_seed(7))

    # 后续自由段（index 4..7 对应 horizon 5..8）必须精确落在 0.5..0.8（而非旧 bug 的 0.8..1.1 跳过 3 步！）
    assert np.allclose(ref_chunk[4:8, 0], np.array([0.5, 0.6, 0.7, 0.8]), atol=0.05)
    assert np.allclose(res_time.enqueued_chunk[4:8, 0], ref_chunk[4:8, 0], atol=0.05)
    # 夹爪通道在 start=1 处绝不被非法插值到中间值（应贴近 DP 原生输出 1.0，而非被 0.75 软掩码拉成 0.25）
    assert abs(float(res_time.enqueued_chunk[0, 6]) - 1.0) < 0.08
    assert abs(float(res_time.enqueued_chunk[0, 13]) - 1.0) < 0.08

    # 2. 验证 PeakHandoffAcc(inpainting) <= 0.70 * PeakHandoffAcc(hard_cut) 且首步跳变更小
    pol = _ToyFrozenDiffusionPolicy(target_val=0.8)
    dp_hard = FrozenDPRunner(policy=pol, ckpt_sha256="t2", obs_shape_meta=obs_meta, horizon=16, n_obs_steps=2, n_action_steps=8, device="cpu")
    dp_smooth = FrozenDPRunner(policy=pol, ckpt_sha256="t2", obs_shape_meta=obs_meta, horizon=16, n_obs_steps=2, n_action_steps=8, device="cpu")
    obs_neg = clean_env._step_backend(np.full(14, -0.5), step_idx=2)
    for r in (dp_hard, dp_smooth):
        r.reset_episode(obs0)
        r.push_obs(obs_neg)

    prim_tail = [np.full(14, -0.5, dtype=np.float64) for _ in range(4)]
    res_hard = HandoffController(handoff_mode="hard_cut").handoff_to_dp(
        dp_hard, post_recovery_obs=obs_neg, primitive_tail_actions=prim_tail, generator=torch.Generator().manual_seed(42)
    )
    res_smooth = HandoffController(
        handoff_mode="inpainting",
        k_prefix=int(CONSTANTS["system1"]["inpainting"]["k_prefix"]),
        soft_mask_weights=CONSTANTS["system1"]["inpainting"]["soft_mask_weights"],
    ).handoff_to_dp(
        dp_smooth, post_recovery_obs=obs_neg, primitive_tail_actions=prim_tail, generator=torch.Generator().manual_seed(42)
    )

    trace_hard = prim_tail + list(res_hard.enqueued_chunk[:6])
    trace_smooth = prim_tail + list(res_smooth.enqueued_chunk[:6])
    acc_hard = compute_peak_handoff_acc(trace_hard, handoff_step=4, dt_sec=0.04)
    acc_smooth = compute_peak_handoff_acc(trace_smooth, handoff_step=4, dt_sec=0.04)
    assert res_smooth.first_step_jump_l2 < res_hard.first_step_jump_l2 * 0.60
    assert acc_smooth <= 0.70 * acc_hard, f"acc_smooth={acc_smooth:.2f} 未达到 <= 0.70 * acc_hard={acc_hard:.2f}"


# ==============================================================================
# 修复 4：Reset-to-Basin（$stage_anchor_qpos 绑定、字面量拦截、关节复位与持物保护）
# ==============================================================================
def test_v1_1_fix4_reset_to_basin_anchor_qpos_and_validator() -> None:
    pb = _three_stage_playbook(include_anchors=True)
    assert validate_playbook(pb, require_frozen=True) == []

    # 1. patch_validator 严禁在动作参数或补丁中写死字面量关节数组
    bad_pb = _three_stage_playbook(include_anchors=True)
    bad_pb["stages"][0]["recovery_rules"][0]["action_sequence"][1]["args"]["target_qpos"] = [0.0] * 14
    errs = validate_playbook(bad_pb, require_frozen=True)
    assert any(e.code == "HARDCODED_JOINT_ARRAY" for e in errs)

    bad_patch = {
        "stage_patches": [
            {
                "stage_id": "S1_stage",
                "upsert_rules": [
                    {
                        "rule_id": "r_bad_literal_qpos",
                        "priority": 5,
                        "when": {"anomaly_types": ["stall"]},
                        "action_sequence": [
                            {"primitive": "align_to_pose", "args": {"arm": "left", "target_qpos": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]}}
                        ],
                        "handoff_mode": "inpainting",
                    }
                ],
            }
        ]
    }
    p_errs = validate_patch_payload(bad_patch)
    assert any(e.code == "HARDCODED_JOINT_ARRAY" for e in p_errs)
    with pytest.raises(PlaybookValidationError):
        apply_and_validate_patch(pb, bad_patch, calib_seeds_sha256="sha", next_generation="gen_2", freeze=True)

    # 非法占位符同样被拦截
    bad_slot_pb = _three_stage_playbook(include_anchors=True)
    bad_slot_pb["stages"][0]["recovery_rules"][0]["action_sequence"][1]["args"]["target_qpos"] = "$unknown_qpos"
    assert any(e.code == "INVALID_PLACEHOLDER" for e in validate_playbook(bad_slot_pb))

    # 2. PlaybookRouter 合法绑定 $stage_anchor_qpos（校准组取 reference_qpos_mean_14d；静态盲编回退 ready_qpos）
    raw_env = _MockRoboTwinRawEnv()
    clean_env = CleanObsWrapper(raw_env=raw_env, max_steps=100)
    obs = clean_env.reset(seed=0)

    class _FalseVLM:
        def eval_yn_predicate(self, *args: Any, **kwargs: Any) -> YNPredicateResult:
            return YNPredicateResult(ok=True, answer=False, prob_yes=0.1, latency_ms=1.0)

    r_grounded = PlaybookRouter(pb, require_frozen=True, use_vlm=True)
    out_g = r_grounded.route(anomaly_type="stall", clean_obs=obs, vlm_client=_FalseVLM(), kinematics=clean_env)
    assert not out_g.safe_abort
    bound_q_g = out_g.bound_actions[1].args["target_qpos"]
    assert np.allclose(bound_q_g, np.array(pb["stages"][0]["dp_basin_anchor"]["reference_qpos_mean_14d"]))

    pb_blind = _three_stage_playbook(include_anchors=False)
    r_blind = PlaybookRouter(pb_blind, require_frozen=True, use_vlm=True)
    out_b = r_blind.route(anomaly_type="stall", clean_obs=obs, vlm_client=_FalseVLM(), kinematics=clean_env)
    assert not out_b.safe_abort
    bound_q_b = out_b.bound_actions[1].args["target_qpos"]
    assert np.allclose(bound_q_b[0:6], clean_env.get_arm_ready_qpos("left"))
    assert np.allclose(bound_q_b[7:13], clean_env.get_arm_ready_qpos("right"))

    # 3. align_to_pose 关节空间复位通过 IKSafetyGate 且保留夹爪闭合保护（绝不误松爪）
    ik_gate = IKSafetyGate(calibration=CALIB, gate_cfg=CONSTANTS["system1"]["ik_safety_gate"])
    ctx = PrimitiveContext(
        kinematics=clean_env,
        ik_gate=ik_gate,
        calibration=CALIB,
        ee_pose_left=obs["ee_pose_left"],
        ee_pose_right=obs["ee_pose_right"],
    )
    q_hold = obs["qpos_14d"].copy()
    q_hold[6] = 0.0  # 左臂正在持物
    target_anchor = np.zeros(14, dtype=np.float64)
    target_anchor[0:6] = np.array([0.1, 0.2, 0.1, 0.0, 0.1, 0.0])
    target_anchor[6] = 1.0  # 即使锚点均值夹爪非 0，也不得破坏当前左臂持物指令！
    target_anchor[7:13] = np.array([-0.1, 0.2, 0.1, 0.0, -0.1, 0.0])

    traj_l, ok_l = align_to_pose(q_hold, "left", target_qpos_14d=target_anchor, ctx=ctx)
    assert ok_l and traj_l.shape[0] > 0
    assert np.allclose(traj_l[-1, 0:6], target_anchor[0:6])
    assert np.allclose(traj_l[:, 6], 0.0), "关节复位期间必须保留正在持物的左夹爪闭合指令"

    traj_both, ok_both = align_to_pose(q_hold, "both", target_qpos_14d=target_anchor, ctx=ctx)
    assert ok_both and traj_both.shape[0] > 0
    assert np.allclose(traj_both[-1, 0:6], target_anchor[0:6])
    assert np.allclose(traj_both[-1, 7:13], target_anchor[7:13])
    assert np.allclose(traj_both[:, 6], 0.0)

    # 通过 UniversalPrimitivePlanner 端到端调度 target_qpos
    planner = UniversalPrimitivePlanner()
    plan_res = planner.plan_single("align_to_pose", {"arm": "left", "target_qpos": target_anchor}, qpos_curr=q_hold, ctx=ctx)
    assert plan_res.feasible and not plan_res.safe_abort

    # push_to_region 对不可达死角依然严格返回 feasible=False（不绕过 IKSafetyGate）
    t_bad, ok_bad = push_to_region(q_hold, "left", np.array([0.0, 0.95, 0.78]), np.array([0.0, 0.05, 0.78]), ctx=ctx)
    assert ok_bad is False and t_bad.shape == (0, 14)


def test_v1_1_dp_variance_probe_does_not_mutate_global_rng() -> None:
    """只读 OOD 方差采样 sample_action_chunks 绝不可污染冻结主策略的全局 torch RNG 流。"""
    obs_meta = {
        "head_cam": {"shape": [3, 64, 64], "type": "rgb"},
        "left_cam": {"shape": [3, 64, 64], "type": "rgb"},
        "right_cam": {"shape": [3, 64, 64], "type": "rgb"},
        "agent_pos": {"shape": [14], "type": "low_dim"},
    }
    raw_env = _MockRoboTwinRawEnv()
    clean_env = CleanObsWrapper(raw_env=raw_env, max_steps=50)
    obs = clean_env.reset(seed=0)
    pol = _ToyFrozenDiffusionPolicy(target_val=0.4)

    torch.manual_seed(2026)
    dp_a = FrozenDPRunner(policy=pol, ckpt_sha256="x", obs_shape_meta=obs_meta, device="cpu")
    dp_a.reset_episode(obs)
    c1_a = dp_a.predict_action_chunk()
    c2_a = dp_a.predict_action_chunk()

    torch.manual_seed(2026)
    dp_b = FrozenDPRunner(policy=pol, ckpt_sha256="x", obs_shape_meta=obs_meta, device="cpu")
    dp_b.reset_episode(obs)
    c1_b = dp_b.predict_action_chunk()
    _, sigma = dp_b.sample_action_chunks(n_samples=4)
    assert np.isfinite(sigma)
    c2_b = dp_b.predict_action_chunk()

    assert np.allclose(c1_a, c1_b, atol=1e-7)
    assert np.allclose(c2_a, c2_b, atol=1e-7)
