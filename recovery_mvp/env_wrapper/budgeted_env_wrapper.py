"""Guard 2：全局唯一步数计数器与统一执行环境（BudgetedEnvWrapper）。

红线约束：
1. 无论当前是冻结 DP 还是 5 个通用原语控臂，每推进 1 步仿真都必须通过同一个 step(action_14d, source="dp"|"primitive")；
2. 强制不变量：total_steps == dp_steps + primitive_steps <= max_steps；
3. 预算归零立刻强制结束回合，严禁任何恢复原语享受“额外步数”或“免费加时”；
4. 全程记录 14D 关节历史轨迹与步来源标记，供交接瞬间加速度峰值（PeakHandoffAcc）与存活率精确计算。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Literal

import numpy as np

from .clean_obs_wrapper import CleanObsWrapper, assert_clean_obs

ActionSource = Literal["dp", "primitive"]


@dataclass
class StepBudgetStats:
    max_steps: int
    total_steps: int = 0
    dp_steps: int = 0
    primitive_steps: int = 0

    @property
    def remaining_steps(self) -> int:
        return max(0, self.max_steps - self.total_steps)

    @property
    def exhausted(self) -> bool:
        return self.total_steps >= self.max_steps

    def check_invariant(self) -> None:
        assert self.total_steps == self.dp_steps + self.primitive_steps <= self.max_steps, (
            f"步数账本不变量违背: total={self.total_steps}, dp={self.dp_steps}, "
            f"prim={self.primitive_steps}, max={self.max_steps}"
        )


@dataclass
class TrajectoryExecSummary:
    executed_steps: int
    budget_exhausted: bool
    last_obs: dict[str, Any]
    executed_actions: list[np.ndarray] = field(default_factory=list)


class BudgetedEnvWrapper:
    """统一全局步数账本的环境封装器（Guard 2）。"""

    def __init__(self, clean_env: CleanObsWrapper, *, max_steps: int | None = None) -> None:
        self.clean_env = clean_env
        self.max_steps = int(clean_env.max_steps if max_steps is None else max_steps)
        self.clean_env.max_steps = self.max_steps
        self.budget = StepBudgetStats(max_steps=self.max_steps)
        self.last_obs: dict[str, Any] | None = None
        self.qpos_trace: list[np.ndarray] = []
        self.action_trace: list[np.ndarray] = []
        self.source_trace: list[str] = []

    @property
    def kinematics(self) -> CleanObsWrapper:
        """暴露给 System 1 的合法本体运动学接口（不包含特权评估钩子）。"""
        return self.clean_env

    def reset(self, seed: int) -> dict[str, Any]:
        self.budget = StepBudgetStats(max_steps=self.max_steps)
        self.qpos_trace = []
        self.action_trace = []
        self.source_trace = []
        obs = assert_clean_obs(self.clean_env.reset(seed=int(seed)))
        self.last_obs = obs
        self.qpos_trace.append(np.asarray(obs["qpos_14d"], dtype=np.float64).copy())
        return obs

    def step(
        self,
        action_14d: np.ndarray,
        *,
        source: ActionSource,
    ) -> tuple[dict[str, Any], bool, dict[str, Any]]:
        """推进 1 个全局控制步并严格扣减唯一预算。

        Returns:
            (clean_obs, budget_exhausted, step_info)
        """
        if source not in ("dp", "primitive"):
            raise ValueError(f"非法步数来源 source='{source}'，仅允许 'dp' 或 'primitive'")
        if self.last_obs is None:
            raise RuntimeError("请先调用 reset(seed) 再调用 step()")

        self.budget.check_invariant()
        if self.budget.exhausted:
            return (
                self.last_obs,
                True,
                {
                    "budget_exhausted": True,
                    "total_steps": self.budget.total_steps,
                    "dp_steps": self.budget.dp_steps,
                    "primitive_steps": self.budget.primitive_steps,
                    "remaining_steps": 0,
                    "source": source,
                },
            )

        act = np.asarray(action_14d, dtype=np.float64).reshape(14)
        next_step_idx = self.budget.total_steps + 1
        obs = assert_clean_obs(self.clean_env._step_backend(act, step_idx=next_step_idx))

        self.budget.total_steps += 1
        if source == "dp":
            self.budget.dp_steps += 1
        else:
            self.budget.primitive_steps += 1
        self.budget.check_invariant()

        self.last_obs = obs
        self.qpos_trace.append(np.asarray(obs["qpos_14d"], dtype=np.float64).copy())
        self.action_trace.append(act.copy())
        self.source_trace.append(source)

        info = {
            "budget_exhausted": self.budget.exhausted,
            "total_steps": self.budget.total_steps,
            "dp_steps": self.budget.dp_steps,
            "primitive_steps": self.budget.primitive_steps,
            "remaining_steps": self.budget.remaining_steps,
            "source": source,
        }
        return obs, self.budget.exhausted, info

    def execute_trajectory(
        self,
        traj_14d: np.ndarray,
        *,
        source: ActionSource = "primitive",
        on_step_obs: Callable[[dict[str, Any], np.ndarray], None] | None = None,
        stop_check_fn: Callable[[], bool] | None = None,
    ) -> TrajectoryExecSummary:
        """逐步执行规划好的 [T, 14] 轨迹，强制经由同一 step() 扣步，并回调不断流观测更新。"""
        traj = np.asarray(traj_14d, dtype=np.float64)
        if traj.ndim != 2 or traj.shape[1] != 14:
            raise ValueError(f"轨迹形状必须为 [T, 14]，实际得到 {traj.shape}")
        if self.last_obs is None:
            raise RuntimeError("请先调用 reset(seed)")

        executed_actions: list[np.ndarray] = []
        obs = self.last_obs
        exhausted = self.budget.exhausted
        for row in traj:
            if self.budget.exhausted:
                exhausted = True
                break
            obs, exhausted, _ = self.step(row, source=source)
            executed_actions.append(row.copy())
            if on_step_obs is not None:
                on_step_obs(obs, row)
            if stop_check_fn is not None and stop_check_fn():
                break
            if exhausted:
                break

        return TrajectoryExecSummary(
            executed_steps=len(executed_actions),
            budget_exhausted=exhausted,
            last_obs=obs,
            executed_actions=executed_actions,
        )

    def close(self) -> None:
        self.clean_env.close()
