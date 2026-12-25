"""RoboTwin 2.0 冻结实验架构 v2.0 全链路单元测试（零 GPU / 零外网可独立验收）。"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from PIL import Image

from src.audit import AuditLogger, PeakVramTracker, summarize_paired_results, validate_against_schema
from src.config_loader import (
    PROJECT_ROOT,
    HaltConditionError,
    load_frozen_config,
    verify_frozen_invariants,
)
from src.env.robotwin_adapter import EpisodeBudget, classify_proprio_state
from src.policy.dp_handoff_controller import FrozenDPController
from src.primitives.ik_checker import IKChecker
from src.primitives.recovery_primitives import AnchorResolver, RecoveryPrimitives
from src.router.playbook_router import EventGate, PlaybookRouter, validate_playbook_semantics
from src.vision.som_renderer import SoMRenderer, project_3d_points_to_cropped_2d
from src.vlm.qwen3b_probe import verify_choices_single_token
from src.vlm.s3_compiler import GeminiLockedClient, System3Compiler


def _sample_calibration() -> dict[str, Any]:
    return {
        "calibration_status": "CALIBRATED_FROZEN",
        "measured_on_task": "handover_block",
        "measured_on_seed": 0,
        "table_and_bounds": {
            "table_z": 0.74,
            "z_min_clearance": 0.008,
            "z_max": 1.18,
            "x_bounds": [-0.42, 0.42],
            "y_bounds": [-0.28, 0.28],
        },
        "arm_kinematics": {
            "left_base_xyz": [-0.26, -0.32, 0.74],
            "right_base_xyz": [0.26, -0.32, 0.74],
            "max_arm_reach": 0.58,
            "min_arm_reach": 0.14,
            "left_topdown_quat_wxyz": [0.5, -0.5, 0.5, 0.5],
            "right_topdown_quat_wxyz": [0.5, -0.5, 0.5, 0.5],
        },
        "gripper_calibration": {
            "gripper_open_val": 1.0,
            "gripper_close_val": 0.0,
            "grasp_hold_min_opening": 0.12,
            "grasp_hold_max_opening": 0.85,
        },
        "head_camera_crop_and_zones": {
            "raw_resolution_hw": [240, 320],
            "crop_xyxy": [10, 20, 310, 195],
            "target_resolution_wh": [336, 196],
            "zone_polygons_3d_xy": {
                "A_left_arm": [[-0.32, -0.18], [-0.02, -0.18], [-0.02, 0.20], [-0.32, 0.20]],
                "B_handover_right": [[-0.02, -0.18], [0.32, -0.18], [0.32, 0.20], [-0.02, 0.20]],
                "C_unreachable_outer_ring": [[-0.45, -0.25], [0.45, -0.25], [0.45, 0.34], [-0.45, 0.34]],
            },
        },
        "dp_io_contract_verified": {
            "action_dim": 14,
            "action_mode": "absolute_qpos",
            "image_channel_order": "RGB",
            "image_value_range": "0_1",
            "n_obs_steps": 2,
            "n_action_exec_steps": 4,
            "get_action_auto_pushes_obs": False,
        },
    }


def _sample_valid_playbook() -> dict[str, Any]:
    return {
        "schema_version": "stage_predicate_playbook_v2.0",
        "task_name": "handover_block",
        "task_instruction": "Pick up the block with one arm, hand it over, and place it on the target pad.",
        "audit_meta": {
            "compiled_by_model": "gemini-helium",
            "allow_model_fallback": False,
            "compile_api_calls": 1,
            "compile_wall_ms": 1234.5,
            "cvr_repair_rounds": 0,
            "compiled_at_utc": "2026-12-18T00:00:00+00:00",
        },
        "initial_stage_id": "S1_left_pick",
        "stages": [
            {
                "stage_id": "S1_left_pick",
                "description": "Locate and pick target object",
                "visual_overlay": "som_3zone_reachability",
                "s2_probe": {
                    "question": "Which shaded zone contains the primary block?",
                    "choices": ["A", "B", "C"],
                },
                "transitions": [
                    {
                        "when": {"vlm": "A", "proprio": "both_empty"},
                        "fault_type": "left_pick_stalled",
                        "terminal_mode": "handoff_dp",
                        "resume_stage": "S2_handover_place",
                        "recovery_seq": [
                            {"primitive": "re_grasp_anchor", "arm": "left", "anchor_ref": "active_object", "is_zone_c_ood": False},
                            {"primitive": "resume_dp", "park_arm": "right"},
                        ],
                    },
                    {
                        "when": {"vlm": "B", "proprio": "both_empty"},
                        "fault_type": "forward_recovery_right_arm",
                        "terminal_mode": "handoff_dp",
                        "resume_stage": "S2_handover_place",
                        "recovery_seq": [
                            {"primitive": "re_grasp_anchor", "arm": "right", "anchor_ref": "active_object", "is_zone_c_ood": False},
                            {"primitive": "resume_dp", "park_arm": "left"},
                        ],
                    },
                    {
                        "when": {"vlm": "C", "proprio": "both_empty"},
                        "fault_type": "ood_zone_c_unreachable",
                        "terminal_mode": "abort_ood_unreachable",
                        "resume_stage": None,
                        "recovery_seq": [],
                    },
                ],
            },
            {
                "stage_id": "S2_handover_place",
                "description": "Place object onto target pad",
                "visual_overlay": "clean_crop_336x196",
                "s2_probe": {
                    "question": "Is the object resting stably on the target pad?",
                    "choices": ["Y", "N"],
                },
                "transitions": [
                    {
                        "when": {"vlm": "N", "proprio": "right_holding"},
                        "fault_type": "right_place_stalled",
                        "terminal_mode": "handoff_dp",
                        "resume_stage": "S2_handover_place",
                        "recovery_seq": [
                            {"primitive": "release_and_align", "arm": "right", "anchor_ref": "goal_region", "is_zone_c_ood": False},
                            {"primitive": "resume_dp", "park_arm": "left"},
                        ],
                    }
                ],
            },
        ],
        "fallback_on_unmatched_state": {
            "terminal_mode": "handoff_dp",
            "recovery_seq": [
                {"primitive": "retract_safe", "arm": "left", "open_gripper_first": False, "return_to_ready": True},
                {"primitive": "resume_dp", "park_arm": None},
            ],
        },
    }


def _make_obs(
    left_xyz=(0.0, 0.0, 0.90),
    right_xyz=(0.2, 0.0, 0.90),
    left_grip=1.0,
    right_grip=1.0,
) -> dict[str, Any]:
    qpos = np.zeros(14, dtype=np.float64)
    qpos[6] = left_grip
    qpos[13] = right_grip
    K = np.array([[280.0, 0.0, 160.0], [0.0, 280.0, 120.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    # 俯视相机外参：相机位于 (0, -0.35, 1.45) 向下俯视桌面
    E = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, -0.8, -0.6, 0.6],
            [0.0, 0.6, -0.8, 1.35],
        ],
        dtype=np.float64,
    )
    return {
        "raw_obs": {"observation": {"head_camera": {"rgb": np.full((240, 320, 3), 128, dtype=np.uint8)}}},
        "head_rgb": np.full((240, 320, 3), 128, dtype=np.uint8),
        "head_depth": None,
        "head_intrinsic_cv": K,
        "head_extrinsic_cv": E,
        "qpos_14": qpos,
        "left_ee_pose": np.array([*left_xyz, 0.5, -0.5, 0.5, 0.5], dtype=np.float64),
        "right_ee_pose": np.array([*right_xyz, 0.5, -0.5, 0.5, 0.5], dtype=np.float64),
        "left_gripper": left_grip,
        "right_gripper": right_grip,
    }


def test_frozen_config_invariants() -> None:
    cfg = load_frozen_config()
    assert cfg["system3_compiler"]["model"] == "gemini-helium"
    assert cfg["system3_compiler"]["max_retries"] == 5
    assert cfg["task_selection"]["baseline_dp_valid_band_pct"] == [20.0, 80.0]

    bad = copy.deepcopy(cfg)
    bad["system3_compiler"]["allow_model_fallback"] = True
    with pytest.raises(HaltConditionError) as exc:
        verify_frozen_invariants(bad)
    assert exc.value.code == "FROZEN_INVARIANT_VIOLATION"


def test_playbook_schema_and_semantics() -> None:
    pb = _sample_valid_playbook()
    validate_against_schema(pb, "schemas/stage_predicate_playbook.schema.json")
    validate_playbook_semantics(pb)

    router = PlaybookRouter(pb)
    dec_ood = router.route("C", "both_empty")
    assert dec_ood.terminal_mode == "abort_ood_unreachable"
    assert dec_ood.recovery_seq == []

    dec_fb = router.route("A", "right_holding")
    assert dec_fb.matched_rule is False
    assert dec_fb.recovery_seq[-1]["primitive"] == "resume_dp"

    # 缺少强制 Zone C 拒答必须报错
    bad_pb = copy.deepcopy(pb)
    bad_pb["stages"][0]["transitions"] = bad_pb["stages"][0]["transitions"][:2]
    with pytest.raises(HaltConditionError) as exc:
        validate_playbook_semantics(bad_pb)
    assert exc.value.code == "PLAYBOOK_SEMANTIC_INVALID"


def test_audit_log_schema_and_paired_summary(tmp_path: Path) -> None:
    logger = AuditLogger(tmp_path / "test_eval.jsonl")
    base_fail = {
        "experiment_tag": "robotwin2_ours_frozen_v2",
        "method": "baseline_dp",
        "task_name": "handover_block",
        "split": "ood_demo_randomized",
        "seed": 200,
        "dp_ckpt_sha256": "deadbeef1234",
        "playbook_sha256": None,
        "playbook_model": None,
        "compile_api_calls_shared": 0,
        "success": False,
        "exit_reason": "max_steps_reached",
        "env_steps": 600,
        "max_steps": 600,
        "recovery_steps": 0,
        "recovery_calls": 0,
        "s2_vlm_calls": 0,
        "s2_vlm_wall_ms_list": [],
        "recovery_wall_ms_total": 0.0,
        "dp_infer_calls": 75,
        "handoff_count": 0,
        "peak_process_vram_mb": 4200.0,
        "saved_video_path": None,
        "events": [],
    }
    ours_ok = copy.deepcopy(base_fail)
    ours_ok.update(
        {
            "method": "ours_frozen_v2",
            "playbook_sha256": "cafebabe5678",
            "playbook_model": "gemini-helium",
            "compile_api_calls_shared": 1,
            "success": True,
            "exit_reason": "task_success",
            "env_steps": 420,
            "recovery_steps": 38,
            "recovery_calls": 1,
            "s2_vlm_calls": 1,
            "s2_vlm_wall_ms_list": [84.5],
            "recovery_wall_ms_total": 312.4,
            "handoff_count": 1,
            "events": [
                {
                    "step": 180,
                    "stage": "S1_left_pick",
                    "trigger": "stall",
                    "proprio": "both_empty",
                    "vlm_pred": "A",
                    "vlm_probs": {"A": 0.96, "B": 0.03, "C": 0.01},
                    "s2_vlm_wall_ms": 84.5,
                    "routed_fault": "left_pick_stalled",
                    "terminal_mode": "handoff_dp",
                    "primitives_status": ["re_grasp_anchor:ok", "resume_dp:ok"],
                    "next_stage": "S2_handover_place",
                }
            ],
        }
    )
    logger.append_record(base_fail)
    logger.append_record(ours_ok)

    summary = summarize_paired_results(logger.read_all(), split="ood_demo_randomized")
    assert summary["transition_matrix"]["fail_to_success"] == 1
    assert summary["abs_gain_pct"] == 100.0
    assert summary["ours_vlm_latency"]["p50_ms"] == 84.5

    # 额外非法字段必须被 additionalProperties=false 拦截
    bad_rec = copy.deepcopy(base_fail)
    bad_rec["extra_illegal_key"] = 123
    with pytest.raises(HaltConditionError) as exc:
        logger.append_record(bad_rec)
    assert exc.value.code == "AUDIT_LOG_SCHEMA_VIOLATION"


def test_vram_22gb_halt_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("src.audit.get_process_vram_mb", lambda gpu_index=0: 23000.0)
    tracker = PeakVramTracker()
    with pytest.raises(HaltConditionError) as exc:
        tracker.sample("overload_test")
    assert exc.value.code == "VRAM_LIMIT_EXCEEDED"


def test_som_renderer_336x196_and_3d_projection() -> None:
    cfg = load_frozen_config()
    calib = _sample_calibration()
    obs = _make_obs()
    renderer = SoMRenderer(cfg, calib)

    clean = renderer.render(obs["head_rgb"], "clean_crop_336x196")
    assert clean.size == (336, 196)

    som = renderer.render(
        obs["head_rgb"],
        "som_3zone_reachability",
        intrinsic_cv=obs["head_intrinsic_cv"],
        extrinsic_cv=obs["head_extrinsic_cv"],
    )
    assert som.size == (336, 196)
    # SoM 图应明显不同于纯灰底图（已绘制半透明色块与角标）
    assert not np.array_equal(np.asarray(clean), np.asarray(som))

    with pytest.raises(ValueError):
        renderer.render(obs["head_rgb"], "illegal_overlay")

    # 验证外环 C 角标锚点落在 mask_c 内且完全避开 A/B 区
    from src.vision.som_renderer import _pick_label_anchor

    mask_ab = np.zeros((196, 336), dtype=bool)
    mask_ab[60:140, 70:266] = True
    mask_c = np.zeros((196, 336), dtype=bool)
    mask_c[20:176, 20:316] = True
    mask_c &= ~mask_ab
    ax, ay = _pick_label_anchor(mask_c, np.array([[20, 20], [316, 176]]), avoid_mask=mask_ab)
    assert not np.any(mask_ab[ay : ay + 20, ax : ax + 20])
    assert int(np.sum(mask_c[ay : ay + 20, ax : ax + 20])) >= 240


def test_event_gate_stall_slip_cooldown_and_cap() -> None:
    cfg = load_frozen_config()
    calib = _sample_calibration()
    gate = EventGate(cfg, calib)

    # 连续 25 步静止触发 stall
    obs_static = _make_obs(left_xyz=(-0.15, 0.0, 0.90), right_xyz=(0.15, 0.0, 0.90))
    trig = None
    for _ in range(25):
        trig = gate.check(obs_static, proprio_state="both_empty")
    assert trig == "stall"

    # 恢复后进入 20 步冷却期，连续 20 步不触发
    gate.on_recovery_handoff()
    assert gate.recovery_calls == 1
    assert gate.cooldown_remaining == 20
    for _ in range(20):
        assert gate.check(obs_static, proprio_state="both_empty") is None

    # 持物掉空（未发张爪指令）立即触发 gripper_slip_or_empty
    gate.check(obs_static, proprio_state="left_holding")
    close_action = np.zeros(14, dtype=np.float64)
    close_action[6] = 0.0  # 仍保持闭合指令
    assert gate.check(obs_static, proprio_state="both_empty", last_action_14=close_action) == "gripper_slip_or_empty"

    # 达到 3 次恢复上限后不再触发
    gate.on_recovery_handoff()
    gate.on_recovery_handoff()
    assert gate.recovery_calls == 3
    gate.cooldown_remaining = 0
    obs_oob = _make_obs(left_xyz=(-0.415, 0.0, 0.90))
    assert gate.check(obs_oob, proprio_state="both_empty") is None


class _FakeAdapter:
    def __init__(self, *, grip_after_close: float = 0.45, plan_ok: bool = True) -> None:
        self.budget = EpisodeBudget(max_steps=600)
        self.step_calls = 0
        self.plan_calls = 0
        self.grip_after_close = grip_after_close
        self.plan_ok = plan_ok
        self.obs = _make_obs(left_xyz=(-0.15, 0.0, 0.90), right_xyz=(0.15, 0.0, 0.90))

    def get_arm_entity_qpos(self, arm: str) -> np.ndarray:
        return np.zeros(8, dtype=np.float64)

    def get_arm_joint_limits(self, arm: str) -> tuple[np.ndarray, np.ndarray]:
        return np.full(6, -3.0), np.full(6, 3.0)

    def get_arm_ready_qpos(self, arm: str) -> np.ndarray:
        return np.zeros(6, dtype=np.float64)

    def plan_arm_path_dry_run(self, arm: str, target_pose_7d: np.ndarray, *, last_qpos=None) -> dict[str, Any]:
        self.plan_calls += 1
        if not self.plan_ok:
            return {"status": "Failed"}
        start = np.zeros(6) if last_qpos is None else last_qpos[:6]
        traj = np.linspace(start, start + 0.1, num=16)
        return {"status": "Success", "position": traj}

    def discover_tabletop_actors(self) -> list[dict[str, Any]]:
        return [
            {"name": "obj_a", "actor": None, "pos": np.array([-0.16, 0.05, 0.78]), "quat_wxyz": np.array([1, 0, 0, 0]), "is_static": False},
            {"name": "pad_b", "actor": None, "pos": np.array([0.18, 0.12, 0.745]), "quat_wxyz": np.array([1, 0, 0, 0]), "is_static": True},
        ]

    def step(self, action_14: np.ndarray, *, is_recovery: bool = False):
        self.step_calls += 1
        self.budget.consume(1, is_recovery=is_recovery)
        self.obs = copy.deepcopy(self.obs)
        self.obs["qpos_14"] = np.asarray(action_14, dtype=np.float64)
        self.obs["left_gripper"] = self.grip_after_close if action_14[6] < 0.5 else 1.0
        self.obs["right_gripper"] = self.grip_after_close if action_14[13] < 0.5 else 1.0
        return self.obs, False, {}

    def is_success(self) -> bool:
        return False


def test_ik_checker_zero_side_effect_and_primitives_budget() -> None:
    cfg = load_frozen_config()
    calib = _sample_calibration()
    checker = IKChecker(cfg, calib)
    adapter = _FakeAdapter(grip_after_close=0.02)

    # Zone C 拦截：零步数、零规划
    wp_valid = np.array([-0.15, 0.05, 0.85, 0.5, -0.5, 0.5, 0.5])
    res_c = checker.check_ik_chain(adapter, "left", [wp_valid], is_zone_c_ood=True)
    assert not res_c.ok and res_c.status == "unreachable"
    assert adapter.step_calls == 0 and adapter.plan_calls == 0

    # 正常路点链干跑：零物理步数副作用
    res_ok = checker.check_ik_chain(adapter, "left", [wp_valid, wp_valid])
    assert res_ok.ok and len(res_ok.planned_segments) == 2
    assert adapter.step_calls == 0 and adapter.plan_calls == 2

    # 畸形四元数立即停机报警
    wp_bad_q = np.array([-0.15, 0.05, 0.85, 0.0, 0.0, 0.0, 0.0])
    with pytest.raises(HaltConditionError) as exc:
        checker.check_ik_chain(adapter, "left", [wp_bad_q])
    assert exc.value.code == "QUATERNION_OR_FRAME_ANOMALY"

    # re_grasp_anchor 抓空检测 + 共享步数严格记账
    resolver = AnchorResolver(calib, mode="sim_generic")
    prims = RecoveryPrimitives(cfg, calib, checker, resolver)
    res_grasp, _ = prims.re_grasp_anchor(adapter, adapter.obs, arm="left", anchor_ref="active_object")
    assert res_grasp.status == "grasp_empty"
    assert res_grasp.steps_used > 0
    assert adapter.budget.env_steps == res_grasp.steps_used
    assert adapter.budget.recovery_steps == res_grasp.steps_used


class _DummyDPPolicy(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))
        self.calls = 0

    def predict_action(self, obs_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        self.calls += 1
        val = float(self.calls)
        chunk = torch.full((1, 8, 14), val, dtype=torch.float32)
        return {"action": chunk}


def test_frozen_dp_controller_handoff_flush_and_reseed() -> None:
    pol = _DummyDPPolicy()
    ctrl = FrozenDPController(
        policy=pol,
        ckpt_sha256="abcdef123456",
        obs_shape_meta={
            "head_cam": {"type": "rgb", "shape": [3, 64, 64]},
            "agent_pos": {"type": "low_dim", "shape": [14]},
        },
        n_obs_steps=2,
        n_action_exec_steps=4,
        device="cpu",
    )
    obs0 = _make_obs()
    ctrl.reset_episode(obs0)
    a0 = ctrl.get_next_action(obs0, already_pushed=True)
    assert np.allclose(a0, 1.0)
    assert len(ctrl.action_queue) == 3  # 4 - 1 = 3 残留动作

    # Handoff 必须清空残留 chunk 且用恢复后新帧填满 n_obs_steps
    obs_post = _make_obs(left_grip=0.45)
    ctrl.handoff_after_recovery(obs_post)
    assert len(ctrl.action_queue) == 0
    assert len(ctrl.obs_history) == 2
    assert ctrl.handoff_count == 1
    assert np.isclose(ctrl.obs_history[0]["agent_pos"][6], 0.45)
    assert np.isclose(ctrl.obs_history[1]["agent_pos"][6], 0.45)

    # 下一步重新推理，绝不弹出旧 chunk 的 1.0
    a_new = ctrl.get_next_action(obs_post, already_pushed=True)
    assert np.allclose(a_new, 2.0)
    assert ctrl.dp_infer_calls == 2


def test_s3_compiler_backoff_no_fallback_and_success() -> None:
    cfg = load_frozen_config()
    sleeps: list[float] = []
    urls_called: list[str] = []

    class _Resp:
        def __init__(self, status_code: int, body: dict[str, Any] | None = None, text: str = "err") -> None:
            self.status_code = status_code
            self._body = body or {}
            self.text = text

        def json(self) -> dict[str, Any]:
            return self._body

    def _always_503(url: str, **kwargs: Any) -> _Resp:
        urls_called.append(url)
        return _Resp(503, text="Service Unavailable")

    client_fail = GeminiLockedClient(
        locked_model="gemini-helium",
        max_retries=5,
        initial_backoff_sec=2.0,
        api_key="dummy_key",
        sleep_fn=sleeps.append,
        post_fn=_always_503,
    )
    dummy_img = Image.fromarray(np.zeros((196, 336, 3), dtype=np.uint8))
    with pytest.raises(HaltConditionError) as exc:
        client_fail.generate_json("compile", dummy_img)
    assert exc.value.code == "S3_API_UNAVAILABLE"
    assert sleeps == [2.0, 4.0, 8.0, 16.0]
    assert len(urls_called) == 5
    # 所有重试均锁定 gemini-helium，绝不降级 flash-lite
    assert all("gemini-helium" in u and "lite" not in u for u in urls_called)

    # 成功编译路径：本地强制写入真实 audit_meta 并通过 Schema + 语义校验
    import json

    pb_text = json.dumps(_sample_valid_playbook())

    def _ok_post(url: str, **kwargs: Any) -> _Resp:
        return _Resp(200, {"candidates": [{"content": {"parts": [{"text": pb_text}]}}]})

    client_ok = GeminiLockedClient(
        locked_model="gemini-helium",
        max_retries=5,
        initial_backoff_sec=2.0,
        api_key="dummy_key",
        sleep_fn=lambda _: None,
        post_fn=_ok_post,
    )
    compiler = System3Compiler(cfg, client=client_ok)
    out = compiler.compile_playbook(
        task_name="handover_block",
        task_instruction="Pick up the block and hand it over to the target pad.",
        init_image=dummy_img,
    )
    assert out["audit_meta"]["compiled_by_model"] == "gemini-helium"
    assert out["audit_meta"]["allow_model_fallback"] is False
    assert out["audit_meta"]["cvr_repair_rounds"] == 0


def test_qwen3b_single_token_verifier() -> None:
    pb = _sample_valid_playbook()

    class _GoodTok:
        def encode(self, s: str, add_special_tokens: bool = False) -> list[int]:
            return [ord(s[0])]

    class _BadTok:
        def encode(self, s: str, add_special_tokens: bool = False) -> list[int]:
            return [10, 11] if s == "C" else [ord(s[0])]

    mapping = verify_choices_single_token(_GoodTok(), pb)
    assert set(mapping.keys()) == {"A", "B", "C", "Y", "N"}

    with pytest.raises(HaltConditionError) as exc:
        verify_choices_single_token(_BadTok(), pb)
    assert exc.value.code == "TOKENIZER_CHECK_FAILED"


def test_proprio_classifier() -> None:
    calib = _sample_calibration()
    assert classify_proprio_state(1.0, 1.0, calib) == "both_empty"
    assert classify_proprio_state(0.02, 0.02, calib) == "both_empty"
    assert classify_proprio_state(0.45, 1.0, calib) == "left_holding"
    assert classify_proprio_state(1.0, 0.45, calib) == "right_holding"
