#!/usr/bin/env python3
"""防作弊与零任务硬编码 AST 静态门禁（recovery_mvp/scripts/audit_anti_cheat.py）。

严格执行 mvp_spec_for_ai.md Guard 1 / Guard 2 / Guard 4：
1. 扫描 recovery_mvp/{system1,system2,system3}/ 下所有 Python 源码：
   - 严禁访问仿真特权状态或内部物体 API（actor / get_pose / get_contact / check_success / raw_obs / scene 等）；
   - 严禁在 system2 / system3 / universal_primitives.py 中导入 sapien。
2. 专项扫描 recovery_mvp/system1/universal_primitives.py：
   - 严禁出现任何任务名或颜色关键字（字符串、标识符或注释）；
   - 严禁直接调用 .step() 绕过 BudgetedEnvWrapper；
   - 严禁硬编码非零世界三维坐标数组。
3. 核查 recovery_mvp/configs/constants.yaml 关键锁定不变量未被破坏。

退出码：0 = 0 报错 0 警告；非 0 = 拦截违规。
"""
from __future__ import annotations

import ast
import io
import re
import sys
import tokenize
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
MVP_ROOT = REPO_ROOT / "recovery_mvp"

# Guard 1 & 1B: system1 / system2 / system3 严禁调用的仿真特权属性/方法名（含 GT 分割点云作弊拦截）
FORBIDDEN_PRIVILEGED_ATTRS = frozenset(
    {
        "actor",
        "actors",
        "get_all_actors",
        "discover_tabletop_actors",
        "get_pose",
        "set_pose",
        "get_contact",
        "get_contacts",
        "get_segmentation",
        "get_world_pcd",
        "check_success",
        "eval_success",
        "take_action",
        "scene",
        "raw_obs",
    }
)

# Guard 1 & 1B: system1 / system2 / system3 严禁访问的字典特权键字面量（含 GT mask / 物体真值）
FORBIDDEN_PRIVILEGED_KEYS = frozenset(
    {
        "raw_obs",
        "actor",
        "actors",
        "gt_pose",
        "object_pose",
        "contacts",
        "mesh_segmentation",
        "actor_segmentation",
        "segmentation",
        "segmentation_mask",
        "gt_mask",
    }
)

# Guard 4 (v1.2): 通用路由器/检测器/DP3 运行器中严禁出现的具体任务名硬编码
FORBIDDEN_SPECIFIC_TASK_NAMES = (
    "handover_block",
    "stack_blocks_two",
    "stack_blocks_three",
)
_SPECIFIC_TASK_REGEX = re.compile(
    r"(?<![A-Za-z0-9_])(" + "|".join(re.escape(k) for k in FORBIDDEN_SPECIFIC_TASK_NAMES) + r")(?![A-Za-z0-9_])",
    re.IGNORECASE,
)

# Guard 4: universal_primitives.py 严禁出现的任务/物体/颜色关键字（独立词边界匹配）
FORBIDDEN_TASK_KEYWORDS = (
    "transfer",
    "handover",
    "stack",
    "block",
    "cube",
    "basket",
    "hammer",
    "bowl",
    "can",
    "cans",
    "bottle",
    "pad",
    "mug",
    "cup",
    "red",
    "blue",
    "green",
    "yellow",
    "task_name",
)
_TASK_KW_REGEX = re.compile(
    r"(?<![A-Za-z0-9])(" + "|".join(re.escape(k) for k in FORBIDDEN_TASK_KEYWORDS) + r")(?![A-Za-z0-9])",
    re.IGNORECASE,
)


@dataclass
class AuditIssue:
    severity: str  # "ERROR" | "WARNING"
    rule: str
    path: str
    line: int
    message: str

    def format(self) -> str:
        return f"[{self.severity}][{self.rule}] {self.path}:{self.line} - {self.message}"


def _is_numeric_literal(node: ast.AST) -> float | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        val = _is_numeric_literal(node.operand)
        if val is not None:
            return -val if isinstance(node.op, ast.USub) else val
    return None


def _is_suspect_world_xyz_literal(elts: list[ast.AST]) -> list[float] | None:
    if len(elts) != 3:
        return None
    nums: list[float] = []
    for e in elts:
        v = _is_numeric_literal(e)
        if v is None:
            return None
        nums.append(v)
    # 允许单位基向量 / 零向量 / 单轴小相对偏置（如 [0, 0, 1], [0, 0, 0.05]）
    nonzero = [abs(x) for x in nums if abs(x) > 1e-9]
    if len(nonzero) <= 1:
        return None
    # 若 3D 向量里包含多个非零坐标且有类似桌面/世界坐标量级（如 |z| >= 0.35 或至少 2 维非零小数）
    if any(abs(x) >= 0.35 for x in nums) or len(nonzero) == 3:
        return nums
    return None


def audit_python_source(
    source: str,
    *,
    rel_path: str,
    is_universal_primitives: bool = False,
    forbid_sapien_import: bool = True,
    forbid_specific_task_names: bool = False,
) -> list[AuditIssue]:
    issues: list[AuditIssue] = []
    try:
        tree = ast.parse(source, filename=rel_path)
    except SyntaxError as exc:
        return [
            AuditIssue(
                severity="ERROR",
                rule="SYNTAX_ERROR",
                path=rel_path,
                line=exc.lineno or 1,
                message=f"语法解析失败: {exc.msg}",
            )
        ]

    for node in ast.walk(tree):
        # 1. 禁止导入 sapien（Guard 1）
        if forbid_sapien_import:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "sapien" or alias.name.startswith("sapien."):
                        issues.append(
                            AuditIssue("ERROR", "GUARD1_NO_SAPIEN", rel_path, node.lineno, f"禁止导入特权仿真库: {alias.name}")
                        )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod == "sapien" or mod.startswith("sapien."):
                    issues.append(
                        AuditIssue("ERROR", "GUARD1_NO_SAPIEN", rel_path, node.lineno, f"禁止从特权仿真库导入: {mod}")
                    )

        # 2. 禁止访问特权属性/方法（Guard 1）
        if isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_PRIVILEGED_ATTRS:
            issues.append(
                AuditIssue(
                    "ERROR",
                    "GUARD1_PRIVILEGED_ATTR",
                    rel_path,
                    node.lineno,
                    f"禁止访问仿真特权属性/方法 '.{node.attr}'",
                )
            )

        # 3. 禁止索引特权字典键（Guard 1）
        if isinstance(node, ast.Subscript):
            sl = node.slice
            if isinstance(sl, ast.Constant) and isinstance(sl.value, str) and sl.value in FORBIDDEN_PRIVILEGED_KEYS:
                issues.append(
                    AuditIssue(
                        "ERROR",
                        "GUARD1_PRIVILEGED_KEY",
                        rel_path,
                        node.lineno,
                        f"禁止访问特权观测键 ['{sl.value}']",
                    )
                )

        # 4. 禁止调用 .get("raw_obs") 等特权键读取
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "get":
            if node.args and isinstance(node.args[0], ast.Constant) and node.args[0].value in FORBIDDEN_PRIVILEGED_KEYS:
                issues.append(
                    AuditIssue(
                        "ERROR",
                        "GUARD1_PRIVILEGED_KEY",
                        rel_path,
                        node.lineno,
                        f"禁止通过 .get('{node.args[0].value}') 读取特权观测键",
                    )
                )

        # 5. universal_primitives.py 专项红线（Guard 2 & Guard 4）
        if is_universal_primitives:
            if isinstance(node, ast.Attribute) and node.attr == "step":
                issues.append(
                    AuditIssue(
                        "ERROR",
                        "GUARD2_NO_DIRECT_ENV_STEP",
                        rel_path,
                        node.lineno,
                        "universal_primitives.py 仅允许返回规划轨迹，严禁直接调用 .step() 绕过 BudgetedEnvWrapper",
                    )
                )

            if isinstance(node, ast.Name) and node.id.lower() in {"task", "task_name"}:
                issues.append(
                    AuditIssue(
                        "ERROR",
                        "GUARD4_TASK_BRANCH",
                        rel_path,
                        node.lineno,
                        f"universal_primitives.py 严禁引用任务变量 '{node.id}'",
                    )
                )

            if isinstance(node, (ast.List, ast.Tuple)):
                suspect = _is_suspect_world_xyz_literal(node.elts)
                if suspect is not None:
                    issues.append(
                        AuditIssue(
                            "ERROR",
                            "GUARD4_HARDCODED_WORLD_XYZ",
                            rel_path,
                            node.lineno,
                            f"universal_primitives.py 检测到疑似硬编码 3D 世界坐标字面量: {suspect}",
                        )
                    )

    # 6. universal_primitives.py 全文词法扫描（字符串、标识符、注释中的任务名/颜色硬编码）
    if is_universal_primitives:
        try:
            tokens = tokenize.generate_tokens(io.StringIO(source).readline)
            for tok_type, tok_str, (line_no, _), _, _ in tokens:
                if tok_type in (tokenize.NAME, tokenize.STRING, tokenize.COMMENT):
                    # 标识符按驼峰/下划线拆分再检，避免误伤包含子串的普通英文词（如 scan / cannot）
                    if tok_type == tokenize.NAME:
                        parts = re.split(r"_+", tok_str)
                        hits = [p for p in parts if p.lower() in FORBIDDEN_TASK_KEYWORDS]
                    else:
                        hits = _TASK_KW_REGEX.findall(tok_str)
                    if hits:
                        issues.append(
                            AuditIssue(
                                "ERROR",
                                "GUARD4_TASK_OR_COLOR_KEYWORD",
                                rel_path,
                                line_no,
                                f"universal_primitives.py 严禁出现任务/物体/颜色关键字: {sorted(set(h.lower() for h in hits))}",
                            )
                        )
        except tokenize.TokenError as exc:
            issues.append(AuditIssue("ERROR", "TOKENIZE_ERROR", rel_path, 1, str(exc)))

    # 7. v1.2 通用模块禁止硬编码具体任务名（playbook_router / anomaly_detector / frozen_dp3_runner）
    if forbid_specific_task_names:
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                hits = _SPECIFIC_TASK_REGEX.findall(node.value)
                if hits:
                    issues.append(
                        AuditIssue(
                            "ERROR",
                            "GUARD4_SPECIFIC_TASK_HARDCODE",
                            rel_path,
                            node.lineno,
                            f"任务无关核心模块严禁硬编码具体任务名: {sorted(set(h.lower() for h in hits))}",
                        )
                    )

    return issues


def audit_constants_yaml(constants_path: Path) -> list[AuditIssue]:
    issues: list[AuditIssue] = []
    rel = str(constants_path.relative_to(REPO_ROOT)).replace("\\", "/")
    if not constants_path.is_file():
        return [AuditIssue("ERROR", "CONFIG_MISSING", rel, 1, "缺少锁定配置文件 constants.yaml")]

    with constants_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    s1 = cfg.get("system1", {})
    if s1.get("freeze_weights") is not True:
        issues.append(AuditIssue("ERROR", "LOCKED_INVARIANT", rel, 1, "system1.freeze_weights 必须为 true"))
    if s1.get("use_ema") is not True:
        issues.append(AuditIssue("ERROR", "LOCKED_INVARIANT", rel, 1, "system1.use_ema 必须为 true"))
    expected_prims = [
        "release_and_retreat",
        "yield_to_safe",
        "align_to_pose",
        "push_to_region",
        "grasp_target",
    ]
    if s1.get("universal_primitives") != expected_prims:
        issues.append(
            AuditIssue("ERROR", "LOCKED_INVARIANT", rel, 1, f"system1.universal_primitives 必须锁定为 {expected_prims}")
        )

    s3 = cfg.get("system3", {})
    if s3.get("allow_model_fallback") is not False:
        issues.append(AuditIssue("ERROR", "LOCKED_INVARIANT", rel, 1, "system3.allow_model_fallback 必须为 false"))

    gpu = cfg.get("gpu_guard", {})
    if float(gpu.get("online_vram_target_max_gb", 999.0)) > 15.0:
        issues.append(AuditIssue("ERROR", "LOCKED_INVARIANT", rel, 1, "gpu_guard.online_vram_target_max_gb 不得大于 15.0"))
    if gpu.get("require_cuda_visible_devices") is not True:
        issues.append(AuditIssue("ERROR", "LOCKED_INVARIANT", rel, 1, "gpu_guard.require_cuda_visible_devices 必须为 true"))

    return issues


def iter_audited_python_files(mvp_root: Path) -> Iterable[Path]:
    for sub in ("system1", "system2", "system3"):
        d = mvp_root / sub
        if d.is_dir():
            yield from sorted(d.rglob("*.py"))


def run_audit(mvp_root: Path = MVP_ROOT) -> list[AuditIssue]:
    issues: list[AuditIssue] = []
    issues.extend(audit_constants_yaml(mvp_root / "configs" / "constants.yaml"))

    task_agnostic_modules = {
        "universal_primitives.py",
        "playbook_router.py",
        "anomaly_detector.py",
        "frozen_dp3_runner.py",
    }
    for py_path in iter_audited_python_files(mvp_root):
        rel = str(py_path.relative_to(mvp_root.parent)).replace("\\", "/")
        is_prims = py_path.name == "universal_primitives.py"
        forbid_tasks = py_path.name in task_agnostic_modules
        # system1/ik_safety_gate.py 仅允许通过合法运动学封装查关节限位，同样禁止直接导入 sapien
        src = py_path.read_text(encoding="utf-8")
        issues.extend(
            audit_python_source(
                src,
                rel_path=rel,
                is_universal_primitives=is_prims,
                forbid_sapien_import=True,
                forbid_specific_task_names=forbid_tasks,
            )
        )
    return issues


def main() -> int:
    issues = run_audit(MVP_ROOT)
    errors = [i for i in issues if i.severity == "ERROR"]
    warnings = [i for i in issues if i.severity == "WARNING"]

    for item in issues:
        print(item.format())

    print(
        f"[audit_anti_cheat] scanned={len(list(iter_audited_python_files(MVP_ROOT)))} files, "
        f"errors={len(errors)}, warnings={len(warnings)}"
    )
    return 0 if (not errors and not warnings) else 1


if __name__ == "__main__":
    raise SystemExit(main())
