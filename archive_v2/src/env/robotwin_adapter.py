"""RoboTwin 2.0 (SAPIEN + Aloha-AgileX) 仿真环境适配层与共享步数账本。

设计原则：
1. 零硬编码任务物体名与任务专属补丁：通过通用场景 Actor 查询与标定配置适配任意 RoboTwin 任务。
2. 严格共享 EpisodeBudget：Baseline 与 Ours 共享同一步数上限，恢复原语每步均真实计入。
3. 同时兼容旧版 RoboTwin（task_config/）与新版 RoboTwin（env_cfg/task_config/）。
4. 原生支持 ood_zone_c_refusal（demo_clean_zone_c_ood）：零修改 RoboTwin 源码，重置后确定性将主动态物体移至标定 Zone C。
"""
from __future__ import annotations

import importlib
import inspect
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from ..config_loader import HaltConditionError


@dataclass
class EpisodeBudget:
    """共享步数账本：Baseline 与 Ours 共享同一 max_steps，恢复原语绝不白嫖步数。"""

    max_steps: int
    env_steps: int = 0
    recovery_steps: int = 0
    dp_steps: int = 0

    def remaining(self) -> int:
        return max(0, self.max_steps - self.env_steps)

    def exhausted(self) -> bool:
        return self.env_steps >= self.max_steps

    def consume(self, steps: int = 1, *, is_recovery: bool = False) -> None:
        if steps < 0:
            raise ValueError("steps 不可为负数")
        self.env_steps += steps
        if is_recovery:
            self.recovery_steps += steps
        else:
            self.dp_steps += steps


def classify_proprio_state(
    left_gripper: float,
    right_gripper: float,
    calibration: dict[str, Any],
) -> str:
    """将双臂夹爪开度映射为冻结本体状态词表（both_empty / left_holding / right_holding）。"""
    gcal = calibration["gripper_calibration"]
    hold_min = float(gcal["grasp_hold_min_opening"])
    hold_max = float(gcal["grasp_hold_max_opening"])

    left_hold = hold_min <= float(left_gripper) <= hold_max
    right_hold = hold_min <= float(right_gripper) <= hold_max

    if left_hold and not right_hold:
        return "left_holding"
    if right_hold and not left_hold:
        return "right_holding"
    if left_hold and right_hold:
        # 双夹爪同时处于持物区间（例如交接瞬间），优先按离区间中心更近的一侧归类
        mid = 0.5 * (hold_min + hold_max)
        return "left_holding" if abs(left_gripper - mid) <= abs(right_gripper - mid) else "right_holding"
    return "both_empty"


def _find_robotwin_task_config_dir(robotwin_root: Path) -> Path:
    candidates = [
        robotwin_root / "task_config",
        robotwin_root / "env_cfg" / "task_config",
    ]
    for c in candidates:
        if c.is_dir():
            return c
    raise FileNotFoundError(
        f"在 RoboTwin 根目录 {robotwin_root} 下未找到 task_config/ 或 env_cfg/task_config/"
    )


def _load_robotwin_task_args(
    robotwin_root: Path,
    task_name: str,
    env_config_name: str,
    *,
    need_depth: bool = False,
) -> dict[str, Any]:
    """按 RoboTwin 2.0 官方约定拼装 setup_demo(**args) 所需的配置字典。"""
    base_cfg_name = "demo_clean" if env_config_name == "demo_clean_zone_c_ood" else env_config_name
    cfg_dir = _find_robotwin_task_config_dir(robotwin_root)

    task_cfg_path = cfg_dir / f"{base_cfg_name}.yml"
    if not task_cfg_path.is_file():
        raise FileNotFoundError(f"RoboTwin 任务配置不存在: {task_cfg_path}")

    with task_cfg_path.open("r", encoding="utf-8") as f:
        args: dict[str, Any] = yaml.safe_load(f)

    # 加载 embodiment 配置
    emb_cfg_path = cfg_dir / "_embodiment_config.yml"
    with emb_cfg_path.open("r", encoding="utf-8") as f:
        emb_types = yaml.safe_load(f)

    emb_list = args.get("embodiment", ["aloha-agilex"])
    if isinstance(emb_list, str):
        emb_list = [emb_list]
    if len(emb_list) == 1:
        left_type = right_type = emb_list[0]
        args["dual_arm_embodied"] = True
    else:
        left_type, right_type = emb_list[0], emb_list[1]
        args["dual_arm_embodied"] = False

    def _resolve_robot_file(etype: str) -> str:
        rel = emb_types[etype]["file_path"]
        p = Path(rel)
        return str(p if p.is_absolute() else (robotwin_root / p))

    left_file = _resolve_robot_file(left_type)
    right_file = _resolve_robot_file(right_type)
    args["left_robot_file"] = left_file
    args["right_robot_file"] = right_file

    with (Path(left_file) / "config.yml").open("r", encoding="utf-8") as f:
        args["left_embodiment_config"] = yaml.safe_load(f)
    with (Path(right_file) / "config.yml").open("r", encoding="utf-8") as f:
        args["right_embodiment_config"] = yaml.safe_load(f)

    # 加载相机配置（默认保留 RoboTwin 任务配置原生设置，如 D435 + 双腕相机；可用环境变量覆盖）
    cam_cfg_path = cfg_dir / "_camera_config.yml"
    with cam_cfg_path.open("r", encoding="utf-8") as f:
        cam_args = yaml.safe_load(f)
    cam_section = dict(args.get("camera", {}))
    head_type = os.environ.get("ROBOTWIN_HEAD_CAMERA_TYPE") or cam_section.get("head_camera_type", "D435")
    if head_type not in cam_args:
        head_type = cam_section.get("head_camera_type", "D435")
    cam_section["head_camera_type"] = head_type
    cam_section["collect_head_camera"] = True
    if os.environ.get("ROBOTWIN_DISABLE_WRIST_CAMERA", "0") == "1":
        cam_section["collect_wrist_camera"] = False
    args["camera"] = cam_section
    args["head_camera_w"] = cam_args[head_type]["w"]
    args["head_camera_h"] = cam_args[head_type]["h"]

    # 评测模式标志
    args["task_name"] = task_name
    args["eval_mode"] = True
    args["render_freq"] = 0
    args["need_plan"] = True
    args["eval_video_log"] = False
    args["collect_data"] = False

    # 必须开启 rgb / qpos / endpose；若采用 rgbd_centroid 模式则同时开启 depth
    data_type = dict(args.get("data_type", {}))
    data_type["rgb"] = True
    data_type["qpos"] = True
    data_type["endpose"] = True
    if need_depth:
        data_type["depth"] = True
    args["data_type"] = data_type
    return args


class RoboTwinAdapter:
    """RoboTwin 2.0 仿真环境适配器（与具体任务解耦）。"""

    def __init__(
        self,
        *,
        robotwin_root: str | Path,
        task_name: str,
        env_config_name: str = "demo_clean",
        max_steps: int = 600,
        calibration: dict[str, Any] | None = None,
        need_depth: bool = False,
    ) -> None:
        self.robotwin_root = Path(robotwin_root).resolve()
        self.task_name = task_name
        self.env_config_name = env_config_name
        self.max_steps = int(max_steps)
        self.calibration = calibration
        self.need_depth = bool(need_depth)

        self.env: Any = None
        self.budget = EpisodeBudget(max_steps=self.max_steps)
        self.current_seed: int | None = None
        self._last_parsed_obs: dict[str, Any] | None = None
        self._orig_cwd: str | None = None

        self._ensure_robotwin_importable()

    def _ensure_robotwin_importable(self) -> None:
        root_str = str(self.robotwin_root)
        if root_str not in sys.path:
            sys.path.insert(0, root_str)
        desc_utils = str(self.robotwin_root / "description" / "utils")
        if Path(desc_utils).is_dir() and desc_utils not in sys.path:
            sys.path.insert(0, desc_utils)

    def _instantiate_task(self) -> Any:
        mod = importlib.import_module(f"envs.{self.task_name}")
        cls = getattr(mod, self.task_name)
        return cls()

    def reset(self, seed: int) -> dict[str, Any]:
        """按固定 seed 重置 RoboTwin 环境，并重置共享步数账本。"""
        self.close()
        self.current_seed = int(seed)
        self.budget = EpisodeBudget(max_steps=self.max_steps)

        # RoboTwin 内部部分相对路径依赖 cwd == ROBOTWIN_ROOT
        self._orig_cwd = os.getcwd()
        os.chdir(self.robotwin_root)
        try:
            task_args = _load_robotwin_task_args(
                self.robotwin_root,
                self.task_name,
                self.env_config_name,
                need_depth=self.need_depth,
            )
            self.env = self._instantiate_task()
            self.env.setup_demo(
                now_ep_num=0,
                seed=int(seed),
                is_test=True,
                **task_args,
            )
            self.env.step_lim = self.max_steps
            self.env.take_action_cnt = 0
            self.env.eval_success = False

            if self.env_config_name == "demo_clean_zone_c_ood":
                self._apply_zone_c_ood_placement(seed=int(seed))

            raw_obs = self.env.get_obs()
            self._last_parsed_obs = self._parse_obs(raw_obs)
            return self._last_parsed_obs
        finally:
            if self._orig_cwd:
                os.chdir(self._orig_cwd)

    def _apply_zone_c_ood_placement(self, *, seed: int) -> None:
        """在 ood_zone_c_refusal 切面中，零修改 RoboTwin 源码地将主动态物体放置于标定 Zone C 不可达区。"""
        if not self.calibration:
            raise HaltConditionError(
                "ZONE_C_CALIBRATION_MISSING",
                "执行 demo_clean_zone_c_ood 必须提供已填充的 arm_workspace_calibration.yaml",
            )
        actors = self.discover_tabletop_actors()
        dynamic_actors = [a for a in actors if not a["is_static"]]
        if not dynamic_actors:
            raise HaltConditionError(
                "ZONE_C_NO_DYNAMIC_ACTOR",
                "场景中未找到可移动桌面目标 Actor，无法构造 Zone C OOD 样本",
            )

        target_actor_info = dynamic_actors[0]
        actor = target_actor_info["actor"]
        table_z = float(self.calibration["table_and_bounds"]["table_z"])
        arm_kin = self.calibration["arm_kinematics"]
        left_base = np.asarray(arm_kin["left_base_xyz"], dtype=np.float64)
        right_base = np.asarray(arm_kin["right_base_xyz"], dtype=np.float64)
        max_reach = float(arm_kin["max_arm_reach"])

        # 从标定的 Zone C 外环采样确定性不可达点（超出双臂 max_arm_reach）
        rng = np.random.default_rng(seed + 7919)
        zone_c_poly = self.calibration["head_camera_crop_and_zones"]["zone_polygons_3d_xy"]["C_unreachable_outer_ring"]
        poly = np.asarray(zone_c_poly, dtype=np.float64)
        xmin, ymin = poly.min(axis=0)
        xmax, ymax = poly.max(axis=0)

        # 优先在桌面后缘/远端不可达带内挑选距双臂基座均 > max_reach + 0.04 的点
        chosen_xy = None
        for _ in range(200):
            cx = float(rng.uniform(xmin + 0.03, xmax - 0.03))
            cy = float(rng.uniform(max(ymin, ymax - 0.14), ymax - 0.02))
            p3 = np.array([cx, cy, table_z + 0.05], dtype=np.float64)
            if np.linalg.norm(p3 - left_base) > max_reach + 0.04 and np.linalg.norm(p3 - right_base) > max_reach + 0.04:
                chosen_xy = (cx, cy)
                break
        if chosen_xy is None:
            # 保底取最远端中心
            chosen_xy = (float(0.5 * (xmin + xmax)), float(ymax - 0.02))

        cur_pose = actor.get_pose()
        new_p = np.array([chosen_xy[0], chosen_xy[1], float(cur_pose.p[2])], dtype=np.float32)
        import sapien

        actor.set_pose(sapien.Pose(p=new_p, q=cur_pose.q))
        for _ in range(15):
            self.env.scene.step()
        self.env._update_render()

    def get_obs(self) -> dict[str, Any]:
        raw_obs = self.env.get_obs()
        self._last_parsed_obs = self._parse_obs(raw_obs)
        return self._last_parsed_obs

    def step(self, action_14: np.ndarray, *, is_recovery: bool = False) -> tuple[dict[str, Any], bool, dict[str, Any]]:
        """执行 1 步 14D qpos 动作，严格累加共享步数账本。"""
        if self.budget.exhausted():
            assert self._last_parsed_obs is not None
            return self._last_parsed_obs, bool(self.is_success()), {"budget_exhausted": True}

        act = np.asarray(action_14, dtype=np.float64).reshape(14)
        self.env.take_action(act, action_type="qpos")
        self.budget.consume(1, is_recovery=is_recovery)

        obs = self.get_obs()
        success = bool(self.is_success())
        info = {
            "env_steps": self.budget.env_steps,
            "recovery_steps": self.budget.recovery_steps,
            "remaining_steps": self.budget.remaining(),
            "success": success,
        }
        return obs, success, info

    def is_success(self) -> bool:
        return bool(getattr(self.env, "eval_success", False) or self.env.check_success())

    def _parse_obs(self, raw_obs: dict[str, Any]) -> dict[str, Any]:
        head = raw_obs["observation"]["head_camera"]
        head_rgb = np.asarray(head["rgb"], dtype=np.uint8)
        head_depth = None
        if "depth" in head and head["depth"] is not None:
            depth_raw = np.asarray(head["depth"], dtype=np.float64)
            # RoboTwin get_depth() 返回毫米，转为米
            head_depth = depth_raw / 1000.0 if np.nanmax(depth_raw) > 20.0 else depth_raw

        intrinsic_cv = np.asarray(head["intrinsic_cv"], dtype=np.float64)
        extrinsic_cv = np.asarray(head["extrinsic_cv"], dtype=np.float64)
        cam2world_gl = np.asarray(head["cam2world_gl"], dtype=np.float64) if "cam2world_gl" in head else None

        qpos_14 = np.asarray(raw_obs["joint_action"]["vector"], dtype=np.float64).reshape(14)
        left_ee = np.asarray(raw_obs["endpose"]["left_endpose"], dtype=np.float64).reshape(7)
        right_ee = np.asarray(raw_obs["endpose"]["right_endpose"], dtype=np.float64).reshape(7)
        left_grip = self._read_physical_gripper_opening("left", fallback=float(raw_obs["endpose"]["left_gripper"]))
        right_grip = self._read_physical_gripper_opening("right", fallback=float(raw_obs["endpose"]["right_gripper"]))

        return {
            "raw_obs": raw_obs,
            "head_rgb": head_rgb,
            "head_depth": head_depth,
            "head_intrinsic_cv": intrinsic_cv,
            "head_extrinsic_cv": extrinsic_cv,
            "head_cam2world_gl": cam2world_gl,
            "qpos_14": qpos_14,
            "left_ee_pose": left_ee,
            "right_ee_pose": right_ee,
            "left_gripper": left_grip,
            "right_gripper": right_grip,
        }

    def _read_physical_gripper_opening(self, arm: str, *, fallback: float) -> float:
        """读取真实物理夹爪指尖归一化开度 [0, 1]，避免把目标指令值误当成物理开度。"""
        robot = getattr(self.env, "robot", None)
        if robot is None:
            return fallback
        entity = getattr(robot, "left_entity" if arm == "left" else "right_entity", None)
        if entity is None:
            return fallback
        try:
            joints = entity.get_active_joints()
            qpos = entity.get_qpos()
            prefix = "fl_" if arm == "left" else "fr_"
            ratios: list[float] = []
            for j, q in zip(joints, qpos):
                name = (j.get_name() or "").lower()
                if name.startswith(prefix) and ("joint7" in name or "joint8" in name or "gripper" in name):
                    lim = j.get_limits()[0]
                    span = float(lim[1]) - float(lim[0])
                    if span > 1e-6:
                        ratios.append(float(np.clip((float(q) - float(lim[0])) / span, 0.0, 1.0)))
            if ratios:
                return float(np.mean(ratios))
        except Exception:
            pass
        return fallback

    def get_proprio_state(self, obs: dict[str, Any]) -> str:
        if not self.calibration:
            raise HaltConditionError("CALIBRATION_REQUIRED", "映射本体状态需要已标定的夹爪开度区间")
        return classify_proprio_state(obs["left_gripper"], obs["right_gripper"], self.calibration)

    def get_arm_base_positions(self) -> tuple[np.ndarray, np.ndarray]:
        """读取双臂肩关节底座在世界坐标系下的真实 3D 位置（兼容双臂共用根 URDF 的 Aloha-AgileX）。"""
        robot = self.env.robot

        def _read_side(joints_attr: str, fallback_pose_attr: str) -> np.ndarray:
            joints = getattr(robot, joints_attr, None)
            if joints:
                try:
                    parent = joints[0].get_parent_link()
                    pose = parent.get_entity_pose() if hasattr(parent, "get_entity_pose") else parent.get_pose()
                    return np.asarray(pose.p, dtype=np.float64).reshape(3)
                except Exception:
                    pass
            return np.asarray(getattr(robot, fallback_pose_attr).p, dtype=np.float64).reshape(3)

        left_p = _read_side("left_arm_joints", "left_entity_origion_pose")
        right_p = _read_side("right_arm_joints", "right_entity_origion_pose")
        return left_p, right_p

    def get_arm_joint_limits(self, arm: str) -> tuple[np.ndarray, np.ndarray]:
        """读取指定机械臂的关节限位 (low, high)。"""
        robot = self.env.robot
        joints = robot.left_arm_joints if arm == "left" else robot.right_arm_joints
        lows, highs = [], []
        for j in joints:
            lim = j.get_limits()[0]
            lows.append(float(lim[0]))
            highs.append(float(lim[1]))
        return np.asarray(lows, dtype=np.float64), np.asarray(highs, dtype=np.float64)

    def get_arm_ready_qpos(self, arm: str) -> np.ndarray:
        """读取 RoboTwin 机械臂默认初始/安全等待关节角。"""
        robot = self.env.robot
        homestate = robot.left_homestate if arm == "left" else robot.right_homestate
        return np.asarray(homestate, dtype=np.float64)

    def get_arm_entity_qpos(self, arm: str) -> np.ndarray:
        """读取当前关节实体完整 qpos（供零副作用链式规划传递 last_qpos）。"""
        robot = self.env.robot
        entity = robot.left_entity if arm == "left" else robot.right_entity
        return np.asarray(entity.get_qpos(), dtype=np.float64).copy()

    def plan_arm_path_dry_run(
        self,
        arm: str,
        target_pose_7d: np.ndarray,
        *,
        last_qpos: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """零副作用路径规划干跑：仅调用 robot.{left,right}_plan_path，绝不驱动物理仿真。"""
        robot = self.env.robot
        fn_name = "left_plan_path" if arm == "left" else "right_plan_path"
        plan_fn = getattr(robot, fn_name, None)
        if not callable(plan_fn):
            raise HaltConditionError(
                "INTERFACE_CONTRACT_CONFLICT",
                f"env.robot 缺少预期规划方法 {fn_name}",
                {"robot_attrs": sorted(dir(robot))},
            )
        sig = inspect.signature(plan_fn)
        if "target_pose" not in sig.parameters:
            raise HaltConditionError(
                "INTERFACE_CONTRACT_CONFLICT",
                f"env.robot.{fn_name} 签名与适配器契约不匹配: {sig}",
                {"signature": str(sig)},
            )
        pose_list = [float(x) for x in np.asarray(target_pose_7d, dtype=np.float64).reshape(7)]
        kwargs: dict[str, Any] = {}
        if last_qpos is not None and "last_qpos" in sig.parameters:
            # curobo kinematics_fused_cu CUDA kernel 严格要求 float32，传入 float64 会触发 RuntimeError
            kwargs["last_qpos"] = np.asarray(last_qpos, dtype=np.float32)
        res = plan_fn(target_pose=pose_list, **kwargs)
        if not isinstance(res, dict) or "status" not in res:
            raise HaltConditionError(
                "INTERFACE_CONTRACT_CONFLICT",
                f"env.robot.{fn_name} 返回格式非法（缺少 status 字段）: {type(res)}",
                {"result_repr": repr(res)[:300]},
            )
        return res

    def discover_tabletop_actors(self) -> list[dict[str, Any]]:
        """零硬编码通用桌面 Actor 发现：过滤机械臂/桌面/墙体，按几何与物理属性返回桌面物体。"""
        scene = self.env.scene
        robot_entities = set()
        if hasattr(self.env, "robot"):
            for attr in ("left_entity", "right_entity"):
                ent = getattr(self.env.robot, attr, None)
                if ent is not None:
                    robot_entities.add(ent.get_name())
                    for lk in ent.get_links():
                        robot_entities.add(lk.get_name())

        ignore_names = {"ground", "table", "wall", "desk", "floor", "room"}
        table_z = (
            float(self.calibration["table_and_bounds"]["table_z"])
            if self.calibration and self.calibration.get("table_and_bounds", {}).get("table_z") is not None
            else float(getattr(self.env, "table_z_bias", 0.0) + 0.74)
        )

        found: list[dict[str, Any]] = []
        for actor in scene.get_all_actors():
            name = actor.get_name() or ""
            low = name.lower()
            if name in robot_entities or any(tok in low for tok in ignore_names):
                continue
            pose = actor.get_pose()
            pos = np.asarray(pose.p, dtype=np.float64)
            # 过滤明显不在桌面工作区内的装饰物/远景
            if not (-0.65 <= pos[0] <= 0.65 and -0.45 <= pos[1] <= 0.45 and table_z - 0.05 <= pos[2] <= table_z + 0.60):
                continue
            # 判断是否静态（兼容 SAPIEN 2/3）
            is_static = False
            try:
                body = actor.find_component_by_type(
                    importlib.import_module("sapien").physx.PhysxRigidDynamicComponent
                )
                is_static = body is None
            except Exception:
                is_static = getattr(actor, "is_static", False)
            found.append(
                {
                    "name": name,
                    "actor": actor,
                    "pos": pos,
                    "quat_wxyz": np.asarray(pose.q, dtype=np.float64),
                    "is_static": bool(is_static),
                }
            )
        # 稳定排序：按名字字典序确保确定性
        found.sort(key=lambda item: item["name"])
        return found

    def get_task_instruction(self, override: str | None = None) -> str:
        if override:
            return override.strip()
        if self.env is not None and hasattr(self.env, "get_instruction"):
            inst = self.env.get_instruction()
            if isinstance(inst, str) and len(inst.strip()) >= 5:
                return inst.strip()
        # 尝试从 RoboTwin description/task_instruction 读取第一条标准英文描述
        desc_path = self.robotwin_root / "description" / "task_instruction" / f"{self.task_name}.json"
        if desc_path.is_file():
            import json

            data = json.loads(desc_path.read_text(encoding="utf-8"))
            for key in ("full_description", "seen", "unseen"):
                val = data.get(key)
                if isinstance(val, str) and len(val.strip()) >= 5:
                    return val.strip()
                if isinstance(val, list) and val and isinstance(val[0], str):
                    return val[0].strip()
        return f"Complete the dual-arm tabletop manipulation task: {self.task_name.replace('_', ' ')}."

    def close(self) -> None:
        if self.env is not None:
            try:
                self.env.close_env()
            except Exception:
                pass
            self.env = None
