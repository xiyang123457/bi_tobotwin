"""头号竞品基线 G2：移植 AgentChord（RSS 2026, EDEM-AI/AgentChord）三角色离线静态盲编。

公平性红线（严格对齐 mvp_spec_for_ai.md 4.1 节）：
1. 严禁安装或依赖 EmbodiChain，直接复用本框架的 RoboTwin 2.0、同一份冻结 DP、同一套 5 通用原语与 IK 门控；
2. 与 G3/G4 使用完全相同的顶层模型 Gemini 4 Neon (Medium)（allow_model_fallback=False）；
3. 严格保持 AgentChord 论文中的三角色静态盲编流水线（Composer -> Arranger -> Conductor）：
   - 仅输入任务文字指令 + 1 张初始图像（不提供 DP 训练关键帧，不做校准集失败修补）；
   - Role 1 (Composer)：构建名义有向任务图 agent_task_graph（语义子目标节点与转移边）；
   - Role 2 (Arranger)：预判潜在扰动并插入静态恢复分支 agent_recovery_spec；
   - Role 3 (Conductor)：将节点、边与低延迟触发器编译为标准 Playbook JSON（handoff_mode="hard_cut", frozen=true）。
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .compiler_neon import GeminiNeonClient
from .patch_validator import (
    ALLOWED_3D_PLACEHOLDERS,
    ALLOWED_PRIMITIVES_AND_ABORT,
    assert_valid_playbook,
    compute_playbook_sha256,
)


@dataclass
class AgentChordArtifacts:
    task_graph: dict[str, Any]
    recovery_spec: dict[str, Any]
    compiled_playbook: dict[str, Any]
    playbook_sha256: str


def _composer_prompt(task_name: str, task_instruction: str) -> str:
    return (
        "You are the COMPOSER role in AgentChord (proactive failure recovery via agentic task graph).\n"
        "Analyze ONLY the task instruction and initial tabletop image to build a nominal directed task graph.\n"
        f"Task name: {task_name}\n"
        f"Task instruction: {task_instruction}\n"
        "Output STRICT JSON representing agent_task_graph:\n"
        "{\n"
        '  "task_name": "...",\n'
        '  "nodes": [\n'
        '    {"node_id": "S1_...", "subgoal": "...", "target_object_description": "...", "preconditions": [...], "postconditions": [...]}\n'
        "  ],\n"
        '  "edges": [{"from": "S1_...", "to": "S2_...", "transition": "..."}]\n'
        "}"
    )


def _arranger_prompt(task_name: str, task_instruction: str, task_graph: dict[str, Any]) -> str:
    return (
        "You are the ARRANGER role in AgentChord.\n"
        "Given the nominal task graph below, anticipate potential manipulation failure modes before execution "
        "and attach static recovery branches using ONLY the 5 universal robot primitives.\n"
        f"Task name: {task_name}\n"
        f"Task instruction: {task_instruction}\n"
        f"Allowed primitives: {sorted(ALLOWED_PRIMITIVES_AND_ABORT)}\n"
        f"Allowed 3D placeholders (NEVER output literal world [x,y,z]): {sorted(ALLOWED_3D_PLACEHOLDERS)}\n"
        f"Nominal Task Graph:\n{json.dumps(task_graph, ensure_ascii=False, indent=2)}\n\n"
        "Output STRICT JSON representing agent_recovery_spec:\n"
        "{\n"
        '  "recovery_branches": [\n'
        "    {\n"
        '      "node_id": "S1_...",\n'
        '      "failure_mode": "...",\n'
        '      "monitor_question_yn": "Yes/No visual check question",\n'
        '      "monitor_camera": "head_camera",\n'
        '      "trigger_anomalies": ["stall", "empty_grasp"],\n'
        '      "primitive_plan": [{"primitive": "...", "args": {...}}]\n'
        "    }\n"
        "  ]\n"
        "}"
    )


def _conductor_prompt(
    task_name: str,
    task_instruction: str,
    task_graph: dict[str, Any],
    recovery_spec: dict[str, Any],
) -> str:
    return (
        "You are the CONDUCTOR role in AgentChord.\n"
        "Compile the Composer's task graph and Arranger's recovery branches into a single frozen executable Playbook JSON.\n"
        "HARD CONSTRAINTS:\n"
        f"1. ONLY use primitives: {sorted(ALLOWED_PRIMITIVES_AND_ABORT)}.\n"
        f"2. NEVER output literal 3D world coordinates; ONLY use placeholders: {sorted(ALLOWED_3D_PLACEHOLDERS)}.\n"
        "3. Every recovery rule MUST set handoff_mode to 'hard_cut' (AgentChord baseline flush+reseed handoff).\n"
        "4. Include a retry_count_gte=2 SAFE_ABORT rule in each stage.\n"
        "5. Keep clearances/offsets in [0.02, 0.15], workspace_center_offset_range_m in [0.08, 0.25], yes_threshold in [0.1, 0.95].\n\n"
        f"Task: {task_name} | Instruction: {task_instruction}\n"
        f"Composer Graph:\n{json.dumps(task_graph, ensure_ascii=False, indent=2)}\n\n"
        f"Arranger Recovery Spec:\n{json.dumps(recovery_spec, ensure_ascii=False, indent=2)}\n\n"
        "Output STRICT JSON with top-level keys:\n"
        "schema_version ('1.0'), task_name, generation ('agentchord_static'), frozen (true), compiler_model, stages[].\n"
        "Each stage has: stage_id, description, target_object_description, dp_basin_anchor (with source='static_blind_init_frame' and workspace_center_offset_range_m), "
        "visual_predicates[], recovery_rules[]."
    )


class AgentChordAdaptedCompiler:
    """G2 静态盲编基线编译器（Composer -> Arranger -> Conductor，纯静态零校准）。"""

    def __init__(
        self,
        *,
        client: Any | None = None,
        compiler_model: str = "gemini-4-neon-medium",
        thinking_level: str = "MEDIUM",
    ) -> None:
        self.compiler_model = compiler_model
        self.thinking_level = thinking_level
        self._client = client

    def _get_client(self) -> Any:
        if self._client is None:
            self._client = GeminiNeonClient(
                locked_model=self.compiler_model,
                thinking_level=self.thinking_level,
                allow_model_fallback=False,
            )
        return self._client

    def compile_static_playbook(
        self,
        *,
        task_name: str,
        task_instruction: str,
        init_rgb: np.ndarray | Image.Image,
        output_path: str | Path | None = None,
        save_intermediate_dir: str | Path | None = None,
    ) -> AgentChordArtifacts:
        """执行 AgentChord 三角色离线静态盲编（严禁输入 DP 关键帧或校准失败切片）。"""
        client = self._get_client()

        # Role 1: Composer
        task_graph, meta_c = client.generate_json(
            _composer_prompt(task_name, task_instruction),
            [init_rgb],
            temperature=0.0,
        )

        # Role 2: Arranger
        recovery_spec, meta_a = client.generate_json(
            _arranger_prompt(task_name, task_instruction, task_graph),
            [init_rgb],
            temperature=0.0,
        )

        # Role 3: Conductor
        compiled, meta_d = client.generate_json(
            _conductor_prompt(task_name, task_instruction, task_graph, recovery_spec),
            [init_rgb],
            temperature=0.0,
        )

        # 本地权威盖章：强锁 G2 静态盲编硬切契约
        compiled["schema_version"] = "1.0"
        compiled["task_name"] = task_name
        compiled["generation"] = "agentchord_static"
        compiled["frozen"] = True
        compiled["compiler_model"] = meta_d["compiler_model"]
        compiled["calibrated_on_seeds_sha256"] = None
        compiled["agentchord_audit"] = {
            "composer": meta_c,
            "arranger": meta_a,
            "conductor": meta_d,
            "blind_compile_only": True,
        }
        for stage in compiled.get("stages", []):
            anchor = dict(stage.get("dp_basin_anchor") or {})
            anchor["source"] = "static_blind_init_frame"
            anchor.setdefault("workspace_center_offset_range_m", 0.14)
            stage["dp_basin_anchor"] = anchor
            for rule in stage.get("recovery_rules", []):
                rule["handoff_mode"] = "hard_cut"

        validated = assert_valid_playbook(compiled, require_frozen=True)
        sha = compute_playbook_sha256(validated)

        if save_intermediate_dir is not None:
            idir = Path(save_intermediate_dir)
            idir.mkdir(parents=True, exist_ok=True)
            (idir / "agent_task_graph.json").write_text(
                json.dumps(task_graph, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            (idir / "agent_recovery_spec.json").write_text(
                json.dumps(recovery_spec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )

        if output_path is not None:
            out_p = Path(output_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(validated, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            out_p.with_suffix(out_p.suffix + ".sha256").write_text(f"{sha}  {out_p.name}\n", encoding="utf-8")

        return AgentChordArtifacts(
            task_graph=task_graph,
            recovery_spec=recovery_spec,
            compiled_playbook=validated,
            playbook_sha256=sha,
        )
