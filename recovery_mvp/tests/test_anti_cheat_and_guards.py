"""Step 1.1 最小化单测：防作弊 AST 审计与共享服务器显存硬门控。"""
from __future__ import annotations

import pytest

from recovery_mvp.scripts.audit_anti_cheat import MVP_ROOT, audit_python_source, run_audit
from recovery_mvp.vram_guard import (
    GPUGuardError,
    GPUStatus,
    VRAMMonitor,
    enforce_gpu_preflight,
    load_gpu_guard_config,
)


def test_real_recovery_mvp_tree_passes_anti_cheat() -> None:
    issues = run_audit(MVP_ROOT)
    assert issues == [], f"防作弊门禁存在违规: {[i.format() for i in issues]}"


def test_anti_cheat_blocks_privileged_sim_apis() -> None:
    bad_code = """
import sapien
def cheat(env, obs):
    p = env.actor.get_pose()
    c = env.get_contact()
    raw = obs["raw_obs"]
    return env.check_success(), p, c, raw
"""
    issues = audit_python_source(bad_code, rel_path="recovery_mvp/system2/bad.py")
    rules = {i.rule for i in issues}
    assert "GUARD1_NO_SAPIEN" in rules
    assert "GUARD1_PRIVILEGED_ATTR" in rules
    assert "GUARD1_PRIVILEGED_KEY" in rules


def test_anti_cheat_blocks_task_hardcoding_and_direct_step_in_primitives() -> None:
    bad_prims = """
def push_to_region(env, task, target_xyz):
    if task == "handover_block":
        # push the red cube to [0.12, -0.05, 0.78]
        goal = [0.12, -0.05, 0.78]
        env.step(goal)
    return target_xyz
"""
    issues = audit_python_source(
        bad_prims,
        rel_path="recovery_mvp/system1/universal_primitives.py",
        is_universal_primitives=True,
    )
    rules = {i.rule for i in issues}
    assert "GUARD2_NO_DIRECT_ENV_STEP" in rules
    assert "GUARD4_TASK_BRANCH" in rules
    assert "GUARD4_HARDCODED_WORLD_XYZ" in rules
    assert "GUARD4_TASK_OR_COLOR_KEYWORD" in rules


def test_anti_cheat_allows_clean_generic_primitive_code() -> None:
    clean_prims = """
import numpy as np

def align_to_pose(qpos_curr, arm, target_xyz, pre_offset_z=0.08):
    offset = np.array([0.0, 0.0, pre_offset_z], dtype=np.float64)
    goal = target_xyz + offset
    return goal, True
"""
    issues = audit_python_source(
        clean_prims,
        rel_path="recovery_mvp/system1/universal_primitives.py",
        is_universal_primitives=True,
    )
    assert issues == []


def test_gpu_guard_enforces_env_allowed_ids_and_free_vram() -> None:
    cfg = load_gpu_guard_config()
    assert cfg["allowed_gpu_ids"] == [0, 1]
    assert cfg["online_vram_target_max_gb"] <= 15.0

    fake_gpus = [
        GPUStatus(index=0, name="RTX 5880 Ada", used_mb=38000.0, free_mb=10000.0, total_mb=49140.0),
        GPUStatus(index=1, name="RTX 5880 Ada", used_mb=20000.0, free_mb=28000.0, total_mb=49140.0),
        GPUStatus(index=2, name="RTX 5880 Ada", used_mb=0.0, free_mb=49140.0, total_mb=49140.0),
    ]

    # 1. 未设 CUDA_VISIBLE_DEVICES 必须拒绝
    with pytest.raises(GPUGuardError) as exc1:
        enforce_gpu_preflight(min_free_vram_gb=16.0, cuda_visible_devices="", query_fn=lambda: fake_gpus)
    assert exc1.value.code == "CUDA_VISIBLE_DEVICES_UNSET"

    # 2. 越权卡号 GPU 2 必须拒绝
    with pytest.raises(GPUGuardError) as exc2:
        enforce_gpu_preflight(min_free_vram_gb=16.0, cuda_visible_devices="2", query_fn=lambda: fake_gpus)
    assert exc2.value.code == "GPU_ID_FORBIDDEN"

    # 3. GPU 0 仅剩 ~9.77 GB < 16 GB 必须拒绝启动
    with pytest.raises(GPUGuardError) as exc3:
        enforce_gpu_preflight(min_free_vram_gb=16.0, cuda_visible_devices="0", query_fn=lambda: fake_gpus)
    assert exc3.value.code == "INSUFFICIENT_FREE_VRAM"

    # 4. GPU 1 剩 ~27.34 GB >= 16 GB 放行
    checked = enforce_gpu_preflight(min_free_vram_gb=16.0, cuda_visible_devices="1", query_fn=lambda: fake_gpus)
    assert len(checked) == 1 and checked[0].index == 1


def test_vram_monitor_warning_threshold(capsys: pytest.CaptureFixture[str]) -> None:
    mon = VRAMMonitor(warning_gb=16.0, target_max_gb=15.0)
    mon.peak_gb = 16.5
    mon.sample(tag="unit_test")
    captured = capsys.readouterr()
    assert "[VRAM_WARNING]" in captured.err
    assert mon.warned is True
