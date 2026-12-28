"""Recovery MVP v1.3 专项单元测试：双口径延迟拆账、配置契约与 Gate 1 汇总判定。"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from recovery_mvp.scripts.summarize_metrics import (
    compute_group_metrics,
    evaluate_gate1_stage0,
    format_markdown_table,
)
from recovery_mvp.system2.playbook_router import PlaybookRouter
from recovery_mvp.system2.qwen3b_client import Grounding2DResult, YNPredicateResult
from recovery_mvp.tests.test_mvp_full_pipeline import _make_camera_matrices

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_clean_obs(step_idx: int = 10, open_l: float = 0.05) -> dict[str, Any]:
    K, T_cw, _ = _make_camera_matrices()
    return {
        "rgb_head": np.full((240, 320, 3), 120, dtype=np.uint8),
        "depth_head": np.full((240, 320), 0.90, dtype=np.float32),
        "cam_intrinsics_head": K,
        "cam_extrinsics_head": T_cw,
        "rgb_left_wrist": np.full((240, 320, 3), 60, dtype=np.uint8),
        "rgb_right_wrist": np.full((240, 320, 3), 180, dtype=np.uint8),
        "qpos_14d": np.zeros(14, dtype=np.float64),
        "ee_pose_left": np.array([-0.15, 0.0, 0.80, 1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        "ee_pose_right": np.array([0.15, 0.0, 0.80, 1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        "gripper_opening_left": float(open_l),
        "gripper_opening_right": 0.95,
        "step_idx": int(step_idx),
        "max_steps": 800,
    }


def _make_v1_3_playbook(*, need_obj_3d: bool) -> dict[str, Any]:
    action_seq: list[dict[str, Any]]
    if need_obj_3d:
        action_seq = [
            {
                "primitive": "push_to_region",
                "args": {
                    "arm": "left",
                    "obj_xyz": "$obj_3d_xyz",
                    "goal_xyz": "$stage_basin_center",
                },
            }
        ]
    else:
        action_seq = [
            {
                "primitive": "release_and_retreat",
                "args": {"arm": "left", "retreat_dist_m": 0.06, "open_gripper": True},
            }
        ]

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
                        "question_yn": "Is the object between the left gripper fingers?",
                        "yes_threshold": 0.60,
                    }
                ],
                "recovery_rules": [
                    {
                        "rule_id": "r_recover",
                        "priority": 10,
                        "when": {
                            "anomaly_types": ["empty_grasp", "stall"],
                            "predicates": {"p_left_holding": False},
                            "retry_count_lt": 3,
                        },
                        "action_sequence": action_seq,
                        "handoff_mode": "inpainting",
                    },
                    {
                        "rule_id": "r_abort",
                        "priority": 99,
                        "when": {"retry_count_gte": 3},
                        "action_sequence": [{"primitive": "SAFE_ABORT", "args": {"reason": "max_retry_exceeded"}}],
                        "handoff_mode": "inpainting",
                    },
                ],
            }
        ],
    }


def test_v1_3_config_contracts() -> None:
    constants = yaml.safe_load((REPO_ROOT / "recovery_mvp/configs/constants.yaml").read_text(encoding="utf-8"))
    tasks = yaml.safe_load((REPO_ROOT / "recovery_mvp/configs/tasks_mvp.yaml").read_text(encoding="utf-8"))

    assert constants["mvp_version"] == "v1.3"
    assert constants["schema_version"] == "1.2"
    dp3_cfg = constants["system1"]["dp3"]
    assert dp3_cfg["use_rgb"] is True
    assert dp3_cfg["rgb_range"] == [0.0, 1.0]
    assert dp3_cfg["action_slice"] == [2, 8]
    assert float(constants["system2"]["latency_target_ms"]) == 100.0
    assert float(constants["system2"]["grounding_2d_latency_obs_max_ms"]) == 1200.0

    sbt = tasks["tasks"]["stack_blocks_two"]
    assert sbt["demo_collection"]["env_mode"] == "demo_clean"
    assert int(sbt["demo_collection"]["num_demos"]) == 100
    assert sbt["gate0_clean_eval"]["env_mode"] == "demo_clean"
    assert int(sbt["gate0_clean_eval"]["num_seeds"]) == 20
    assert float(sbt["gate0_clean_eval"]["min_success_rate"]) == 0.35
    assert float(sbt["gate0_clean_eval"]["max_success_rate"]) == 0.75
    assert sbt["stage0_splits"]["env_mode"] == "demo_clean"
    assert int(sbt["stage0_splits"]["calib_count"]) == 10
    assert int(sbt["stage0_splits"]["test_count"]) == 20
    assert int(sbt["stage0_splits"]["clean_sanity_count"]) == 5


def test_v1_3_route_outcome_latency_split_without_and_with_grounding() -> None:
    class _TimedMockVLM:
        def __init__(self, sleep_sec: float = 0.0) -> None:
            self.sleep_sec = float(sleep_sec)
            self.locate_calls = 0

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
            return YNPredicateResult(ok=True, answer=False, prob_yes=0.05, latency_ms=1.0)

        def locate_target_2d(self, image: np.ndarray, target_description: str = "") -> Grounding2DResult:
            self.locate_calls += 1
            if self.sleep_sec > 0.0:
                time.sleep(self.sleep_sec)
            return Grounding2DResult(ok=True, point_uv=(160.0, 120.0), bbox_xyxy=None, coord_mode="pixel", latency_ms=self.sleep_sec * 1000.0)

    # (a) 未触发 2D 定位：grounding_2d_calls==0, grounding_2d_latency_ms==0.0
    router_no_g2d = PlaybookRouter(_make_v1_3_playbook(need_obj_3d=False), require_frozen=True, use_vlm=True)
    vlm_no_g2d = _TimedMockVLM(sleep_sec=0.05)
    out0 = router_no_g2d.route(
        anomaly_type="empty_grasp",
        clean_obs=_make_clean_obs(step_idx=10, open_l=0.05),
        vlm_client=vlm_no_g2d,
        steady_hold_state={"left": False, "right": False},
    )
    assert not out0.safe_abort
    assert out0.grounding_2d_calls == 0
    assert out0.grounding_2d_latency_ms == 0.0
    assert out0.decision_latency_ms >= 0.0
    assert abs((out0.decision_latency_ms + out0.grounding_2d_latency_ms) - out0.latency_ms) <= 1.0
    assert vlm_no_g2d.locate_calls == 0

    # (b) 触发 2D 定位：模拟 30ms locate_target_2d 耗时，验证精准拆账与恒等式
    router_g2d = PlaybookRouter(_make_v1_3_playbook(need_obj_3d=True), require_frozen=True, use_vlm=True)
    vlm_g2d = _TimedMockVLM(sleep_sec=0.03)
    out1 = router_g2d.route(
        anomaly_type="empty_grasp",
        clean_obs=_make_clean_obs(step_idx=20, open_l=0.05),
        vlm_client=vlm_g2d,
        steady_hold_state={"left": False, "right": False},
    )
    assert not out1.safe_abort
    assert out1.grounding_2d_calls == 1
    assert vlm_g2d.locate_calls == 1
    assert out1.grounding_2d_latency_ms >= 20.0
    assert out1.decision_latency_ms >= 0.0
    assert abs((out1.decision_latency_ms + out1.grounding_2d_latency_ms) - out1.latency_ms) <= 1.0

    # (c) 同帧复用缓存：第二次 route 不应重复调用或重复计入 locate_target_2d
    out2 = router_g2d.route(
        anomaly_type="empty_grasp",
        clean_obs=_make_clean_obs(step_idx=20, open_l=0.05),
        vlm_client=vlm_g2d,
        steady_hold_state={"left": False, "right": False},
    )
    assert out2.grounding_2d_calls == 0
    assert out2.grounding_2d_latency_ms == 0.0
    assert vlm_g2d.locate_calls == 1
    assert abs((out2.decision_latency_ms + out2.grounding_2d_latency_ms) - out2.latency_ms) <= 1.0


def _make_gate1_records(*, g4_dec_lat: float, g4_g2d_lat: float, g4_g2d_calls: int) -> list[dict[str, Any]]:
    base = {
        "task": "stack_blocks_two",
        "split": "stage0_test",
        "ckpt_sha256": "ckpt_clean100",
        "playbook_sha256": "pb_v13",
        "max_steps": 800,
        "peak_vram_gb": 10.5,
        "num_triggers": 1,
        "primitive_steps": 20,
        "total_steps": 300,
    }
    rows: list[dict[str, Any]] = [
        # G2: 0% effective SR
        {
            **base,
            "group": "G2_static_blind_hardcut",
            "playbook_sha256": "pb_g2",
            "seed": 1,
            "success": False,
            "effective_recovery_success": False,
            "peak_handoff_acc_rad_s2": 500.0,
            "survival_at_30": False,
            "mean_route_latency_ms": 80.0,
            "p95_route_latency_ms": 90.0,
            "mean_decision_latency_ms": 80.0,
            "p95_decision_latency_ms": 90.0,
            "mean_grounding_2d_latency_ms": 0.0,
            "p95_grounding_2d_latency_ms": 0.0,
            "grounding_2d_calls_total": 0,
        },
        # G3: 50% effective SR, acc=400, surv=0.0
        {
            **base,
            "group": "G3_calib_typed_hardcut",
            "seed": 1,
            "success": True,
            "effective_recovery_success": True,
            "peak_handoff_acc_rad_s2": 400.0,
            "survival_at_30": False,
            "mean_route_latency_ms": 70.0,
            "p95_route_latency_ms": 80.0,
            "mean_decision_latency_ms": 70.0,
            "p95_decision_latency_ms": 80.0,
            "mean_grounding_2d_latency_ms": 0.0,
            "p95_grounding_2d_latency_ms": 0.0,
            "grounding_2d_calls_total": 0,
        },
        # G4: 100% effective SR, acc=200 (<=0.7*400), surv=1.0 (>0.0)
        {
            **base,
            "group": "G4_calib_typed_inpainting",
            "seed": 1,
            "success": True,
            "effective_recovery_success": True,
            "peak_handoff_acc_rad_s2": 200.0,
            "survival_at_30": True,
            "mean_route_latency_ms": g4_dec_lat + g4_g2d_lat,
            "p95_route_latency_ms": g4_dec_lat + g4_g2d_lat + 10.0,
            "mean_decision_latency_ms": g4_dec_lat,
            "p95_decision_latency_ms": g4_dec_lat + 5.0,
            "mean_grounding_2d_latency_ms": g4_g2d_lat,
            "p95_grounding_2d_latency_ms": g4_g2d_lat + 5.0,
            "grounding_2d_calls_total": g4_g2d_calls,
        },
        # G4 额外一条 0 次 2D 定位回合，验证不会把 0.0 拉低 Grounding2DLatency 均值
        {
            **base,
            "group": "G4_calib_typed_inpainting",
            "seed": 2,
            "success": True,
            "effective_recovery_success": True,
            "peak_handoff_acc_rad_s2": 180.0,
            "survival_at_30": True,
            "mean_route_latency_ms": g4_dec_lat,
            "p95_route_latency_ms": g4_dec_lat,
            "mean_decision_latency_ms": g4_dec_lat,
            "p95_decision_latency_ms": g4_dec_lat,
            "mean_grounding_2d_latency_ms": 0.0,
            "p95_grounding_2d_latency_ms": 0.0,
            "grounding_2d_calls_total": 0,
        },
        # G4 clean sanity 1/1
        {
            **base,
            "group": "G4_calib_typed_inpainting",
            "split": "stage0_clean_sanity",
            "seed": 99,
            "success": True,
            "num_triggers": 0,
            "primitive_steps": 0,
        },
    ]
    return rows


def test_v1_3_summarize_metrics_dual_latency_gate1_verdicts() -> None:
    # 1. 决策 <100ms 且 2D定位 <1200ms -> PASS（即使端到端总延迟 >100ms！）
    summ_pass = compute_group_metrics(_make_gate1_records(g4_dec_lat=65.0, g4_g2d_lat=958.0, g4_g2d_calls=1))
    g4_m = summ_pass["stack_blocks_two"]["G4_calib_typed_inpainting"]
    assert g4_m["RouteDecisionLatency_ms"] == 65.0
    assert g4_m["Grounding2DLatency_ms"] == 958.0  # 未被 0 调用回合平均成 479.0
    assert g4_m["grounding_2d_calls_total"] == 1
    assert g4_m["mean_route_latency_ms"] > 100.0
    res_pass = evaluate_gate1_stage0(summ_pass["stack_blocks_two"])
    assert res_pass["verdict"] == "PASS"
    assert res_pass["latency_checks"] == {"route_decision_ok": True, "grounding_2d_ok": True}
    table = format_markdown_table(summ_pass)
    assert "DecLat (ms)" in table and "G2DLat (ms)" in table and "TotalLat mean/p95 (ms)" in table

    # 2. 决策 >=100ms -> FIX
    summ_bad_dec = compute_group_metrics(_make_gate1_records(g4_dec_lat=105.0, g4_g2d_lat=800.0, g4_g2d_calls=1))
    res_bad_dec = evaluate_gate1_stage0(summ_bad_dec["stack_blocks_two"])
    assert res_bad_dec["verdict"] == "FIX"
    assert res_bad_dec["latency_checks"]["route_decision_ok"] is False
    assert res_bad_dec["latency_checks"]["grounding_2d_ok"] is True

    # 3. 决策 <100ms 但 2D定位 >=1200ms -> FIX
    summ_bad_g2d = compute_group_metrics(_make_gate1_records(g4_dec_lat=55.0, g4_g2d_lat=1250.0, g4_g2d_calls=1))
    res_bad_g2d = evaluate_gate1_stage0(summ_bad_g2d["stack_blocks_two"])
    assert res_bad_g2d["verdict"] == "FIX"
    assert res_bad_g2d["latency_checks"]["route_decision_ok"] is True
    assert res_bad_g2d["latency_checks"]["grounding_2d_ok"] is False
