"""Recovery MVP v1.2 专项单元测试：覆盖 3 项通用修复、Schema v1.2 模态分流与防作弊守卫。"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import yaml

from recovery_mvp.env_wrapper.clean_obs_wrapper import CleanObsWrapper
from recovery_mvp.env_wrapper.grounding_3d import crop_fk_ee_roi, project_world_point_to_pixel
from recovery_mvp.scripts.audit_anti_cheat import audit_python_source
from recovery_mvp.scripts.run_calibration import calibrate_and_save_tau_var
from recovery_mvp.scripts.run_eval import load_detector_params, reset_episode_rng
from recovery_mvp.scripts.summarize_metrics import compute_group_metrics, evaluate_gate1_stage0
from recovery_mvp.system1.frozen_dp_runner import FrozenDPRunner
from recovery_mvp.system2.anomaly_detector import DualSourceAnomalyDetector
from recovery_mvp.system2.playbook_router import PlaybookRouter
from recovery_mvp.system2.qwen3b_client import Grounding2DResult, YNPredicateResult
from recovery_mvp.system3.demo_keyframe_extractor import extract_demo_keyframes_from_episodes
from recovery_mvp.system3.patch_validator import (
    PlaybookValidationError,
    apply_and_validate_patch,
    validate_patch_payload,
    validate_playbook,
)
from recovery_mvp.tests.test_mvp_full_pipeline import (
    _MockRoboTwinRawEnv,
    _ToyFrozenDiffusionPolicy,
    _make_camera_matrices,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CONSTANTS = yaml.safe_load((REPO_ROOT / "recovery_mvp/configs/constants.yaml").read_text(encoding="utf-8"))


def _make_obs(
    q14: np.ndarray,
    *,
    open_l: float = 0.9,
    open_r: float = 0.9,
    ee_l: tuple[float, float, float] = (-0.18, 0.0, 0.80),
    ee_r: tuple[float, float, float] = (0.18, 0.0, 0.80),
    step_idx: int = 0,
    K: np.ndarray | None = None,
    T_cw: np.ndarray | None = None,
) -> dict[str, Any]:
    if K is None or T_cw is None:
        K, T_cw, _ = _make_camera_matrices()
    return {
        "rgb_head": np.full((240, 320, 3), 100, dtype=np.uint8),
        "depth_head": np.full((240, 320), 0.95, dtype=np.float32),
        "cam_intrinsics_head": K,
        "cam_extrinsics_head": T_cw,
        "rgb_left_wrist": np.full((240, 320, 3), 40, dtype=np.uint8),
        "rgb_right_wrist": np.full((240, 320, 3), 200, dtype=np.uint8),
        "qpos_14d": np.asarray(q14, dtype=np.float64).reshape(14),
        "ee_pose_left": np.array([*ee_l, 1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        "ee_pose_right": np.array([*ee_r, 1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        "gripper_opening_left": float(open_l),
        "gripper_opening_right": float(open_r),
        "step_idx": int(step_idx),
        "max_steps": 800,
    }


# ==============================================================================
# 修复 1：持续低效振荡检测 + 真实 tau_var 标定 + random.seed(seed) 跨回合隔离
# ==============================================================================
def test_v1_2_oscillation_detector_triggers_sustained_and_ignores_transient() -> None:
    assert CONSTANTS["mvp_version"] in ("v1.2", "v1.3")
    assert CONSTANTS["schema_version"] == "1.2"
    det = DualSourceAnomalyDetector.from_constants(CONSTANTS, tau_var=0.05)
    assert det.osc_window_steps == 35
    assert 50 <= det.osc_consecutive_steps <= 60

    open_act = np.zeros(14, dtype=np.float64)
    open_act[6] = 1.0
    open_act[13] = 1.0

    # 1. 短暂 23 步来回微调（正常交接瞬态）-> 0 误报
    q = np.zeros(14, dtype=np.float64)
    for t in range(35 + 23):
        q[0] = 0.04 * np.sin(0.8 * t)
        ev = det.update(_make_obs(q, step_idx=t), last_action_14d=open_act)
        assert not ev.triggered, f"短暂交接瞬态第 {t} 步误报: {ev}"

    # 正常单向大步推进 -> 效率高 (net_disp / path_len ~= 1.0)，绝不触发 oscillation，且清零计数
    for t in range(25):
        q[0] += 0.03
        ev = det.update(_make_obs(q, step_idx=100 + t), last_action_14d=open_act)
        assert not ev.triggered

    # 2. 持续原地微幅高频振荡（逃过 stall 的 0.015 rad 阈值，但 path_len >> 0.15 且 eff << 0.25）-> 触发 oscillation
    det.reset()
    triggered_ev = None
    for t in range(det.osc_window_steps + det.osc_consecutive_steps + 10):
        q_osc = np.zeros(14, dtype=np.float64)
        q_osc[0] = 0.03 * (1.0 if (t % 2 == 0) else -1.0)
        ev = det.update(_make_obs(q_osc, step_idx=t), last_action_14d=open_act)
        if ev.triggered:
            triggered_ev = ev
            break
    assert triggered_ev is not None and triggered_ev.anomaly_type == "oscillation"

    # 3. on_handoff 必须清零振荡计数并遵守冷却期
    det.on_handoff()
    assert det._osc_streak == 0 and len(det._osc_qpos_hist) == 0


def test_v1_2_tau_var_calibration_and_rng_isolation(tmp_path: Path) -> None:
    obs_meta = {
        "head_cam": {"shape": [3, 64, 64], "type": "rgb"},
        "left_cam": {"shape": [3, 64, 64], "type": "rgb"},
        "right_cam": {"shape": [3, 64, 64], "type": "rgb"},
        "agent_pos": {"shape": [14], "type": "low_dim"},
    }
    raw_env = _MockRoboTwinRawEnv()
    clean_env = CleanObsWrapper(raw_env=raw_env, max_steps=50)
    ep_obs = [clean_env.reset(seed=0)]
    for i in range(1, 10):
        ep_obs.append(clean_env._step_backend(np.full(14, 0.02 * i), step_idx=i))

    pol = _ToyFrozenDiffusionPolicy(target_val=0.3)
    runner = FrozenDPRunner(policy=pol, ckpt_sha256="sha_demo_001", obs_shape_meta=obs_meta, device="cpu")
    out_json = tmp_path / "calibrated_detector_params.json"
    doc = calibrate_and_save_tau_var(
        policy_runner=runner,
        demo_clean_obs_sequences=[ep_obs, ep_obs],
        out_path=out_json,
        task_name="stack_blocks_two",
        policy_type="dp",
    )
    assert out_json.is_file()
    assert doc["ckpt_sha256"] == "sha_demo_001"
    assert doc["tau_var"] >= 0.0
    loaded = load_detector_params(out_json, expected_ckpt_sha256="sha_demo_001")
    assert loaded["tau_var"] == doc["tau_var"]
    with pytest.raises(ValueError):
        load_detector_params(out_json, expected_ckpt_sha256="wrong_sha")

    # random.seed(seed) + np.random + torch.manual_seed 跨回合完全一致
    reset_episode_rng(1008)
    seq1 = (random.random(), float(np.random.rand()), float(torch.rand(1).item()))
    reset_episode_rng(1008)
    seq2 = (random.random(), float(np.random.rand()), float(torch.rand(1).item()))
    assert seq1 == seq2


# ==============================================================================
# 修复 2：Schema v1.2 模态分流 + 物理一票否决（含 seed=1008 4.1mm 空爪拦截）+ FK-ROI + 惰性短路
# ==============================================================================
def _v1_2_typed_playbook() -> dict[str, Any]:
    return {
        "schema_version": "1.2",
        "task_name": "generic_bimanual",
        "generation": "gen_1",
        "frozen": True,
        "compiler_model": "gemini-4-neon",
        "stages": [
            {
                "stage_id": "S1_grasp",
                "description": "grasp target",
                "target_object_description": "target block",
                "dp_basin_anchor": {
                    "source": "demo_keyframe_stats",
                    "active_arm": "left",
                    "workspace_center_offset_range_m": 0.14,
                    "reference_qpos_mean_14d": [0.0] * 14,
                    "basin_center_xyz": [-0.10, 0.0, 0.79],
                },
                "visual_predicates": [
                    {
                        "pred_id": "p_left_holding",
                        "check_type": "veto_then_vlm",
                        "physical_veto": {
                            "arm": "left",
                            "require_non_empty_gripper": True,
                            "max_ee_to_obj_dist_m": 0.12,
                        },
                        "camera": "left_wrist",
                        "roi_mode": "full",
                        "question_yn": "Is the target object visible between the left gripper fingers?",
                        "yes_threshold": 0.60,
                    },
                    {
                        "pred_id": "p_local_contact",
                        "check_type": "vlm_only",
                        "camera": "head_camera",
                        "roi_mode": "fk_ee_crop",
                        "arm": "left",
                        "question_yn": "Is the block jammed on the edge?",
                        "yes_threshold": 0.60,
                    },
                    {
                        "pred_id": "p_unused_expensive_pred",
                        "check_type": "vlm_only",
                        "camera": "head_camera",
                        "roi_mode": "full",
                        "question_yn": "Unused predicate that must NOT be evaluated lazily?",
                        "yes_threshold": 0.60,
                    },
                ],
                "recovery_rules": [
                    {
                        "rule_id": "r_reset_empty",
                        "priority": 10,
                        "when": {
                            "anomaly_types": ["empty_grasp", "oscillation", "stall"],
                            "predicates": {"p_left_holding": False},
                            "retry_count_lt": 2,
                        },
                        "action_sequence": [
                            {"primitive": "release_and_retreat", "args": {"arm": "left", "retreat_dist_m": 0.06, "open_gripper": True}},
                            {"primitive": "align_to_pose", "args": {"arm": "left", "target_qpos": "$stage_anchor_qpos"}},
                        ],
                        "handoff_mode": "inpainting",
                    },
                    {
                        "rule_id": "r_local_edge_fix",
                        "priority": 20,
                        "when": {
                            "anomaly_types": ["oscillation"],
                            "predicates": {"p_left_holding": True, "p_local_contact": True},
                            "retry_count_lt": 2,
                        },
                        "action_sequence": [
                            {"primitive": "align_to_pose", "args": {"arm": "left", "target_qpos": "$stage_anchor_qpos"}},
                        ],
                        "handoff_mode": "inpainting",
                    },
                    {
                        "rule_id": "r_abort",
                        "priority": 99,
                        "when": {"retry_count_gte": 2},
                        "action_sequence": [{"primitive": "SAFE_ABORT", "args": {"reason": "max_retry_exceeded"}}],
                        "handoff_mode": "inpainting",
                    },
                ],
            }
        ],
    }


def test_v1_2_schema_validator_blocks_object_size_and_bad_veto() -> None:
    pb = _v1_2_typed_playbook()
    assert validate_playbook(pb, require_frozen=True) == []

    # 1. 严禁在 physical_veto 中硬编码物体尺寸（min_object_width_m）
    bad_pb = _v1_2_typed_playbook()
    bad_pb["stages"][0]["visual_predicates"][0]["physical_veto"]["min_object_width_m"] = 0.025
    errs = validate_playbook(bad_pb, require_frozen=True)
    assert any(e.code == "FORBIDDEN_OBJECT_SIZE_THRESHOLD" for e in errs)

    # 2. max_ee_to_obj_dist_m 超出 [0.10, 0.20] 必须拦截
    bad_dist = _v1_2_typed_playbook()
    bad_dist["stages"][0]["visual_predicates"][0]["physical_veto"]["max_ee_to_obj_dist_m"] = 0.04
    assert any(e.code == "SCALAR_OUT_OF_RANGE" for e in validate_playbook(bad_dist))

    # 3. veto_then_vlm 缺失 physical_veto 必须拦截
    bad_miss = _v1_2_typed_playbook()
    del bad_miss["stages"][0]["visual_predicates"][0]["physical_veto"]
    assert any(e.code == "MISSING_PHYSICAL_VETO" for e in validate_playbook(bad_miss))

    # 4. 补丁中也严禁塞入 min_object_width_m
    bad_patch = {"calibrated_thresholds": {"min_object_width_m": 0.02}}
    assert any(e.code == "FORBIDDEN_OBJECT_SIZE_THRESHOLD" for e in validate_patch_payload(bad_patch))
    with pytest.raises(PlaybookValidationError):
        apply_and_validate_patch(pb, bad_patch, calib_seeds_sha256="abc", next_generation="gen_2", freeze=True)


def test_v1_2_physical_veto_seed1008_blocks_hallucination_in_sub_ms_and_fk_roi() -> None:
    pb = _v1_2_typed_playbook()
    router = PlaybookRouter(pb, require_frozen=True, use_vlm=True, d_empty_default_m=0.005, gripper_max_stroke_m=0.045)

    class _HallucinatingVLM:
        """故意总是回答 Yes 的恶意模拟 3B（复现 seed=1008 俯视持物幻觉），并记录被传入图像尺寸与调用次数。"""

        def __init__(self) -> None:
            self.yn_calls: list[tuple[tuple[int, ...], str, str | None]] = []
            self.locate_calls: int = 0

        def eval_yn_predicate(
            self,
            image: np.ndarray,
            question_yn: str,
            *,
            yes_threshold: float = 0.60,
            wrist_image: Any = None,
            frame_id: int | None = None,
            view_key: str | None = None,
        ) -> YNPredicateResult:
            self.yn_calls.append((tuple(image.shape), question_yn, view_key))
            return YNPredicateResult(ok=True, answer=True, prob_yes=0.98, latency_ms=50.0)

        def locate_target_2d(self, image: np.ndarray, target_description: str = "") -> Grounding2DResult:
            self.locate_calls += 1
            return Grounding2DResult(ok=True, point_uv=(160.0, 120.0), bbox_xyxy=None, coord_mode="pixel", latency_ms=50.0)

    # 场景 A（复现 seed=1008）：左爪开度 4.1mm (4.1/45 = 0.0911) < 5.0mm 且非稳态持物
    # -> 物理一票否决直接短路 p_left_holding=False，0 次 VLM 调用，0 次 2D 定位，延迟极低，零幻觉！
    vlm_a = _HallucinatingVLM()
    obs_1008 = _make_obs(np.zeros(14), open_l=0.0041 / 0.045, open_r=0.95, step_idx=120)
    out_a = router.route(
        anomaly_type="empty_grasp",
        clean_obs=obs_1008,
        vlm_client=vlm_a,
        steady_hold_state={"left": False, "right": False},
    )
    assert not out_a.safe_abort
    assert out_a.rule_id == "r_reset_empty"
    assert out_a.predicate_results["p_left_holding"] is False
    assert out_a.physical_veto_hits == 1
    assert out_a.veto_details["p_left_holding"] == "empty_gripper"
    assert out_a.vlm_calls_count == 0
    assert len(vlm_a.yn_calls) == 0 and vlm_a.locate_calls == 0
    assert out_a.latency_ms < 20.0

    # 场景 B（物理灰区：左爪半开 22mm 且末端靠近目标 -> 唤醒 3B 腕部单图与 FK-ROI 裁剪；绝不评估未使用谓词！）
    K, T_cw, _ = _make_camera_matrices()
    ee_target = np.array([0.0, 0.05, 0.78], dtype=np.float64)
    u, v, z = project_world_point_to_pixel(ee_target, K, T_cw)
    assert z > 0.1
    crop, box = crop_fk_ee_roi(np.zeros((240, 320, 3), dtype=np.uint8), ee_target, K, T_cw, crop_ratio=0.45)
    assert crop is not None and box is not None and crop.shape == (108, 108, 3)

    router.reset()
    vlm_b = _HallucinatingVLM()
    obs_gray = _make_obs(np.zeros(14), open_l=0.50, open_r=0.95, ee_l=tuple(ee_target.tolist()), step_idx=200, K=K, T_cw=T_cw)
    # 令深度图中 (160, 120) 反投影正好落在 ee_target 附近（距离 < 0.12m），确保通过距离否决进入灰区
    obs_gray["depth_head"] = np.full((240, 320), float(z), dtype=np.float32)
    out_b = router.route(
        anomaly_type="oscillation",
        clean_obs=obs_gray,
        vlm_client=vlm_b,
        steady_hold_state={"left": True, "right": False},
    )
    assert not out_b.safe_abort
    assert out_b.rule_id == "r_local_edge_fix"
    # 仅评估了 p_left_holding (left_wrist) 与 p_local_contact (fk_ee_crop 108x108)，绝未评估 p_unused_expensive_pred！
    assert len(vlm_b.yn_calls) == 2
    assert vlm_b.yn_calls[0][2] == "left_wrist:full"
    assert vlm_b.yn_calls[1][0] == (108, 108, 3)
    assert vlm_b.yn_calls[1][2] == "head_camera:fk_ee_crop:left"


# ==============================================================================
# 修复 3：demo_keyframe_extractor 主动臂纠偏（右臂阶段绝不再错用左臂位姿）
# ==============================================================================
def test_v1_2_keyframe_extractor_selects_active_arm_basin_center() -> None:
    T = 40
    q = np.zeros((T, 14), dtype=np.float64)
    q[:, 6] = 1.0
    q[:, 13] = 1.0
    # 前半段左臂活跃并合爪，后半段左臂静止、右臂活跃并合爪
    q[5:15, 0] = np.linspace(0.0, 0.8, 10)
    q[10:, 6] = 0.0
    q[20:35, 7] = np.linspace(0.0, -0.9, 15)
    q[28:, 13] = 0.0

    left_ee = np.repeat(np.array([[-0.22, -0.05, 0.80]]), T, axis=0)
    right_ee = np.repeat(np.array([[0.21, 0.04, 0.82]]), T, axis=0)

    bundle = extract_demo_keyframes_from_episodes(
        [{"qpos_14d": q, "left_ee_xyz": left_ee, "right_ee_xyz": right_ee}],
        task_name="generic_bimanual",
        num_keyframes=2,
    )
    assert len(bundle.keyframes) == 2
    kf0, kf1 = bundle.keyframes[0], bundle.keyframes[1]
    assert kf0.active_arm == "left"
    assert kf0.basin_center_xyz is not None and abs(kf0.basin_center_xyz[0] - (-0.22)) < 1e-4
    assert kf1.active_arm == "right"
    assert kf1.basin_center_xyz is not None and abs(kf1.basin_center_xyz[0] - 0.21) < 1e-4


# ==============================================================================
# Guard 1B & Guard 4 & 指标公式：点云特权掩码拦截 + 非恢复漂移剔除 + ZeroHarmRetention
# ==============================================================================
def test_v1_2_anti_cheat_dp3_guard_and_effective_sr_metrics() -> None:
    bad_dp3 = """
def build_pcd(env, raw_obs):
    seg = raw_obs["actor_segmentation"]
    mask = env.get_segmentation()
    if "stack_blocks_two" == "x":
        pass
    return seg, mask
"""
    issues = audit_python_source(
        bad_dp3,
        rel_path="recovery_mvp/system1/frozen_dp3_runner.py",
        forbid_specific_task_names=True,
    )
    rules = {i.rule for i in issues}
    assert "GUARD1_PRIVILEGED_KEY" in rules
    assert "GUARD1_PRIVILEGED_ATTR" in rules
    assert "GUARD4_SPECIFIC_TASK_HARDCODE" in rules

    # 校验 non_recovery_drift_success 严禁计入 Effective_SR 分子
    drift_rows = [
        {
            "task": "stack_blocks_two",
            "group": "G4_calib_typed_inpainting",
            "split": "stage0_test",
            "seed": 1010,
            "success": True,
            "effective_recovery_success": False,
            "non_recovery_drift_success": True,
            "num_triggers": 0,
            "primitive_steps": 0,
            "total_steps": 260,
            "max_steps": 800,
            "ckpt_sha256": "c1",
            "playbook_sha256": "p1",
            "peak_vram_gb": 9.5,
            "mean_route_latency_ms": 0.0,
            "peak_handoff_acc_rad_s2": 0.0,
            "survival_at_30": None,
        },
        {
            "task": "stack_blocks_two",
            "group": "G4_calib_typed_inpainting",
            "split": "stage0_clean_sanity",
            "seed": 1003,
            "success": True,
            "num_triggers": 0,
            "primitive_steps": 0,
            "total_steps": 297,
            "max_steps": 800,
            "ckpt_sha256": "c1",
            "playbook_sha256": "p1",
            "peak_vram_gb": 9.5,
        },
    ]
    summ = compute_group_metrics(drift_rows)["stack_blocks_two"]["G4_calib_typed_inpainting"]
    assert summ["SR"] == 1.0
    assert summ["Effective_SR"] == 0.0
    assert summ["non_recovery_drift_count"] == 1
    assert summ["ZeroHarmRetention"] == 1.0
