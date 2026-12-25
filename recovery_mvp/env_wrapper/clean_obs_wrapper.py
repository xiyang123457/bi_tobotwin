"""Guard 1：零仿真器特权信息隔离观测封装（CleanObsWrapper）与合法本体运动学桥接。

红线约束：
1. 暴露给 System 1 / System 2 的观测字典严格仅允许包含 ALLOWED_OBS_KEYS；
2. 严禁把 env.actor、get_pose()、get_contact()、check_success()、raw_obs 或底层 SAPIEN scene 泄露给策略、检测器、VLM 或原语；
3. 物理夹爪开度（gripper_opening_left / gripper_opening_right）仅从机器人自身指尖关节编码器 fl_joint7/8、fr_joint7/8 读取（100% 合法本体传感器），与喂给 DP 的 qpos_14d 解耦；
4. 仅离线体检脚本（diag_3d_grounding.py）与回合终止评估（run_eval.py）可通过显式隔离的 PrivilegedEvalHooks 读取最终 is_success 或离线 GT 位置。
"""
from __future__ import annotations

import importlib
import inspect
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import yaml

ALLOWED_OBS_KEYS: frozenset[str] = frozenset(
    {
        "rgb_head",
        "depth_head",
        "cam_intrinsics_head",
        "cam_extrinsics_head",
        "rgb_left_wrist",
        "rgb_right_wrist",
        "qpos_14d",
        "ee_pose_left",
        "ee_pose_right",
        "gripper_opening_left",
        "gripper_opening_right",
        "step_idx",
        "max_steps",
    }
)


class PrivilegedObsLeakError(RuntimeError):
    """观测字典包含未授权/特权键或缺失必需合法键时立即抛出。"""


def assert_clean_obs(obs: dict[str, Any]) -> dict[str, Any]:
    """强校验观测字典严格符合 Guard 1 白名单，杜绝特权真值泄露。"""
    if not isinstance(obs, dict):
        raise PrivilegedObsLeakError(f"clean_obs 必须为 dict，实际得到 {type(obs)}")
    keys = set(obs.keys())
    extra = keys - ALLOWED_OBS_KEYS
    if extra:
        raise PrivilegedObsLeakError(
            f"检测到未授权/特权观测键: {sorted(extra)}（仅允许: {sorted(ALLOWED_OBS_KEYS)}）"
        )
    missing = ALLOWED_OBS_KEYS - keys
    if missing:
        raise PrivilegedObsLeakError(f"clean_obs 缺失必需合法键: {sorted(missing)}")
    return obs


def _normalize_extrinsic_4x4(ext: np.ndarray) -> np.ndarray:
    arr = np.asarray(ext, dtype=np.float64)
    if arr.shape == (4, 4):
        return arr.copy()
    if arr.shape == (3, 4):
        out = np.eye(4, dtype=np.float64)
        out[:3, :] = arr
        return out
    raise ValueError(f"cam_extrinsics_head 必须为 (3, 4) 或 (4, 4)，实际得到 {arr.shape}")


def _normalize_depth_meters(depth_raw: np.ndarray | None) -> np.ndarray | None:
    if depth_raw is None:
        return None
    arr = np.asarray(depth_raw, dtype=np.float32)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return arr
    # RoboTwin Camera.get_depth() 乘以 1000.0 返回毫米，统一换算为米
    if float(np.nanmax(finite)) > 20.0:
        arr = arr / 1000.0
    return arr.astype(np.float32, copy=False)


class KinematicsInterface(Protocol):
    """仅暴露机器人本体运动学能力（零场景物体/接触/成败特权访问）。"""

    def get_arm_joint_limits(self, arm: str) -> tuple[np.ndarray, np.ndarray]: ...

    def get_arm_ready_qpos(self, arm: str) -> np.ndarray: ...

    def get_arm_entity_qpos(self, arm: str) -> np.ndarray: ...

    def plan_arm_path_dry_run(
        self,
        arm: str,
        target_pose_7d: np.ndarray,
        *,
        last_qpos: np.ndarray | None = None,
    ) -> dict[str, Any]: ...

    def compute_fk_world(self, arm: str, arm_qpos_6d: np.ndarray) -> np.ndarray | None: ...


@dataclass(frozen=True)
class PrivilegedEvalHooks:
    """仅限 run_eval.py（回合结束判成败/碰撞统计）与 diag_3d_grounding.py（离线 GT 体检）使用的受控钩子。"""

    is_success_fn: Any
    secondary_collision_fn: Any
    list_dynamic_objects_gt_fn: Any
    place_unreachable_ood_fn: Any

    def is_success(self) -> bool:
        return bool(self.is_success_fn())

    def has_secondary_collision(self) -> bool:
        return bool(self.secondary_collision_fn())

    def list_dynamic_objects_gt(self) -> list[dict[str, Any]]:
        return list(self.list_dynamic_objects_gt_fn())

    def place_unreachable_ood(self, seed: int, calibration: dict[str, Any]) -> None:
        self.place_unreachable_ood_fn(seed, calibration)


def _find_robotwin_task_config_dir(robotwin_root: Path) -> Path:
    for cand in (robotwin_root / "env_cfg" / "task_config", robotwin_root / "task_config"):
        if cand.is_dir():
            return cand
    raise FileNotFoundError(f"在 {robotwin_root} 下未找到 env_cfg/task_config 或 task_config")


def _load_robotwin_task_args(
    robotwin_root: Path,
    task_name: str,
    env_mode: str,
) -> dict[str, Any]:
    cfg_dir = _find_robotwin_task_config_dir(robotwin_root)
    base_cfg = "demo_clean" if env_mode == "demo_clean_ood_unreachable" else env_mode
    task_cfg_path = cfg_dir / f"{base_cfg}.yml"
    if not task_cfg_path.is_file():
        raise FileNotFoundError(f"RoboTwin 任务配置不存在: {task_cfg_path}")

    with task_cfg_path.open("r", encoding="utf-8") as f:
        args: dict[str, Any] = yaml.safe_load(f)
    with (cfg_dir / "_embodiment_config.yml").open("r", encoding="utf-8") as f:
        emb_types = yaml.safe_load(f)
    with (cfg_dir / "_camera_config.yml").open("r", encoding="utf-8") as f:
        cam_args = yaml.safe_load(f)

    emb_list = args.get("embodiment", ["aloha-agilex"])
    if isinstance(emb_list, str):
        emb_list = [emb_list]
    if len(emb_list) == 1:
        lt = rt = emb_list[0]
        args["dual_arm_embodied"] = True
    else:
        lt, rt = emb_list[0], emb_list[1]
        args["dual_arm_embodied"] = False

    def _rpath(etype: str) -> str:
        p = Path(emb_types[etype]["file_path"])
        return str(p if p.is_absolute() else (robotwin_root / p))

    args["left_robot_file"] = _rpath(lt)
    args["right_robot_file"] = _rpath(rt)
    with (Path(args["left_robot_file"]) / "config.yml").open("r", encoding="utf-8") as f:
        args["left_embodiment_config"] = yaml.safe_load(f)
    with (Path(args["right_robot_file"]) / "config.yml").open("r", encoding="utf-8") as f:
        args["right_embodiment_config"] = yaml.safe_load(f)

    cam_sec = dict(args.get("camera", {}))
    head_type = cam_sec.get("head_camera_type", "D435")
    cam_sec["head_camera_type"] = head_type
    cam_sec["collect_head_camera"] = True
    cam_sec["collect_wrist_camera"] = True
    args["camera"] = cam_sec
    args["head_camera_w"] = cam_args[head_type]["w"]
    args["head_camera_h"] = cam_args[head_type]["h"]

    args["task_name"] = task_name
    args["eval_mode"] = True
    args["render_freq"] = 0
    args["need_plan"] = True
    args["eval_video_log"] = False
    args["collect_data"] = False

    dt = dict(args.get("data_type", {}))
    dt.update({"rgb": True, "depth": True, "qpos": True, "endpose": True})
    args["data_type"] = dt
    return args


class CleanObsWrapper:
    """Guard 1 隔离包装器：将底层仿真观测裁剪为严格白名单字典，并隔离本体运动学与特权评估钩子。"""

    def __init__(
        self,
        *,
        robotwin_root: str | Path | None = None,
        task_name: str = "handover_block",
        env_mode: str = "demo_clean",
        max_steps: int = 800,
        raw_env: Any | None = None,
    ) -> None:
        self.robotwin_root = Path(robotwin_root).resolve() if robotwin_root is not None else None
        self.task_name = str(task_name)
        self.env_mode = str(env_mode)
        self.max_steps = int(max_steps)
        self._env: Any = raw_env
        self._last_clean_obs: dict[str, Any] | None = None

        if self.robotwin_root is not None:
            self._ensure_robotwin_importable()

    def _ensure_robotwin_importable(self) -> None:
        assert self.robotwin_root is not None
        root_str = str(self.robotwin_root)
        if root_str not in sys.path:
            sys.path.insert(0, root_str)
        desc_utils = self.robotwin_root / "description" / "utils"
        if desc_utils.is_dir() and str(desc_utils) not in sys.path:
            sys.path.insert(0, str(desc_utils))

    def reset(self, seed: int) -> dict[str, Any]:
        """重置底层 RoboTwin 环境，仅返回 Guard 1 白名单干净观测。"""
        if self._env is not None and self.robotwin_root is None:
            # Mock / 注入式后端（供本地无 SAPIEN 单测）
            raw = self._env.reset(seed=int(seed))
            clean = self.sanitize_raw_obs(raw, step_idx=0)
            self._last_clean_obs = clean
            return clean

        if self.robotwin_root is None:
            raise RuntimeError("CleanObsWrapper 未提供 robotwin_root 或注入的 raw_env")

        self.close()
        orig_cwd = os.getcwd()
        os.chdir(self.robotwin_root)
        try:
            task_args = _load_robotwin_task_args(self.robotwin_root, self.task_name, self.env_mode)
            mod = importlib.import_module(f"envs.{self.task_name}")
            cls = getattr(mod, self.task_name)
            self._env = cls()
            self._env.setup_demo(now_ep_num=0, seed=int(seed), is_test=True, **task_args)
            self._env.step_lim = self.max_steps
            self._env.take_action_cnt = 0
            self._env.eval_success = False
            raw = self._env.get_obs()
            clean = self.sanitize_raw_obs(raw, step_idx=0)
            self._last_clean_obs = clean
            return clean
        finally:
            os.chdir(orig_cwd)

    def _step_backend(self, action_14d: np.ndarray, *, step_idx: int) -> dict[str, Any]:
        """仅供 BudgetedEnvWrapper 调用的单步推进入口。"""
        if self._env is None:
            raise RuntimeError("环境尚未 reset()")
        act = np.asarray(action_14d, dtype=np.float64).reshape(14)
        if hasattr(self._env, "take_action"):
            self._env.take_action(act, action_type="qpos")
            raw = self._env.get_obs()
        else:
            raw = self._env.step(act)
        clean = self.sanitize_raw_obs(raw, step_idx=step_idx)
        self._last_clean_obs = clean
        return clean

    def get_clean_obs(self, *, step_idx: int) -> dict[str, Any]:
        if self._env is None:
            raise RuntimeError("环境尚未 reset()")
        raw = self._env.get_obs()
        clean = self.sanitize_raw_obs(raw, step_idx=step_idx)
        self._last_clean_obs = clean
        return clean

    def _read_physical_gripper_opening(self, arm: str, *, fallback: float) -> float:
        """读取机械臂物理指尖编码器归一化开度 [0, 1]（fl_joint7/8 或 fr_joint7/8）。"""
        robot = getattr(self._env, "robot", None)
        if robot is None:
            return float(fallback)
        entity = getattr(robot, "left_entity" if arm == "left" else "right_entity", None)
        if entity is None:
            return float(fallback)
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
        except Exception as exc:
            raise RuntimeError(f"读取 {arm} 夹爪物理编码器失败: {exc}") from exc
        return float(fallback)

    def sanitize_raw_obs(self, raw_obs: dict[str, Any], *, step_idx: int) -> dict[str, Any]:
        """将原始 RoboTwin 观测严格裁剪为 ALLOWED_OBS_KEYS 白名单。"""
        obs_cams = raw_obs.get("observation", {})
        head = obs_cams["head_camera"]
        left_w = obs_cams.get("left_camera", {})
        right_w = obs_cams.get("right_camera", {})

        rgb_head = np.asarray(head["rgb"], dtype=np.uint8).copy()
        depth_head = _normalize_depth_meters(head.get("depth"))
        intrinsics_head = np.asarray(head["intrinsic_cv"], dtype=np.float64).reshape(3, 3).copy()
        extrinsics_head = _normalize_extrinsic_4x4(head["extrinsic_cv"])

        rgb_left = (
            np.asarray(left_w["rgb"], dtype=np.uint8).copy()
            if "rgb" in left_w and left_w["rgb"] is not None
            else np.zeros_like(rgb_head)
        )
        rgb_right = (
            np.asarray(right_w["rgb"], dtype=np.uint8).copy()
            if "rgb" in right_w and right_w["rgb"] is not None
            else np.zeros_like(rgb_head)
        )

        qpos_14d = np.asarray(raw_obs["joint_action"]["vector"], dtype=np.float64).reshape(14).copy()
        endpose = raw_obs["endpose"]
        ee_left = np.asarray(endpose["left_endpose"], dtype=np.float64).reshape(7).copy()
        ee_right = np.asarray(endpose["right_endpose"], dtype=np.float64).reshape(7).copy()

        # 若 raw_obs 已显式提供物理夹爪开度（例如 mock 测试），直接使用；否则读机器人真实指尖编码器
        if "physical_left_gripper" in endpose:
            grip_l = float(endpose["physical_left_gripper"])
        else:
            grip_l = self._read_physical_gripper_opening("left", fallback=float(endpose.get("left_gripper", qpos_14d[6])))
        if "physical_right_gripper" in endpose:
            grip_r = float(endpose["physical_right_gripper"])
        else:
            grip_r = self._read_physical_gripper_opening("right", fallback=float(endpose.get("right_gripper", qpos_14d[13])))

        clean = {
            "rgb_head": rgb_head,
            "depth_head": depth_head,
            "cam_intrinsics_head": intrinsics_head,
            "cam_extrinsics_head": extrinsics_head,
            "rgb_left_wrist": rgb_left,
            "rgb_right_wrist": rgb_right,
            "qpos_14d": qpos_14d,
            "ee_pose_left": ee_left,
            "ee_pose_right": ee_right,
            "gripper_opening_left": grip_l,
            "gripper_opening_right": grip_r,
            "step_idx": int(step_idx),
            "max_steps": int(self.max_steps),
        }
        return assert_clean_obs(clean)

    # ------------------------------------------------------------------
    # 合法机器人本体运动学接口（供 system1/ik_safety_gate.py 使用，零特权状态）
    # ------------------------------------------------------------------
    def get_arm_joint_limits(self, arm: str) -> tuple[np.ndarray, np.ndarray]:
        if arm not in ("left", "right"):
            raise ValueError(f"非法机械臂名称: {arm}")
        if hasattr(self._env, "get_arm_joint_limits"):
            return self._env.get_arm_joint_limits(arm)
        robot = self._env.robot
        joints = robot.left_arm_joints if arm == "left" else robot.right_arm_joints
        lows, highs = [], []
        for j in joints:
            lim = j.get_limits()[0]
            lows.append(float(lim[0]))
            highs.append(float(lim[1]))
        return np.asarray(lows, dtype=np.float64), np.asarray(highs, dtype=np.float64)

    def get_arm_ready_qpos(self, arm: str) -> np.ndarray:
        if arm not in ("left", "right"):
            raise ValueError(f"非法机械臂名称: {arm}")
        if hasattr(self._env, "get_arm_ready_qpos"):
            return np.asarray(self._env.get_arm_ready_qpos(arm), dtype=np.float64).copy()
        robot = self._env.robot
        hs = robot.left_homestate if arm == "left" else robot.right_homestate
        return np.asarray(hs, dtype=np.float64)[:6].copy()

    def get_arm_entity_qpos(self, arm: str) -> np.ndarray:
        if arm not in ("left", "right"):
            raise ValueError(f"非法机械臂名称: {arm}")
        if hasattr(self._env, "get_arm_entity_qpos"):
            return np.asarray(self._env.get_arm_entity_qpos(arm), dtype=np.float64).copy()
        robot = self._env.robot
        entity = robot.left_entity if arm == "left" else robot.right_entity
        return np.asarray(entity.get_qpos(), dtype=np.float64).copy()

    def plan_arm_path_dry_run(
        self,
        arm: str,
        target_pose_7d: np.ndarray,
        *,
        last_qpos: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """零副作用 IK / 运动规划干跑（仅调用 Curobo/mplib 规划器，绝不推进物理仿真）。"""
        if arm not in ("left", "right"):
            raise ValueError(f"非法机械臂名称: {arm}")
        if hasattr(self._env, "plan_arm_path_dry_run"):
            return self._env.plan_arm_path_dry_run(arm, target_pose_7d, last_qpos=last_qpos)

        robot = self._env.robot
        fn_name = "left_plan_path" if arm == "left" else "right_plan_path"
        plan_fn = getattr(robot, fn_name)
        sig = inspect.signature(plan_fn)
        pose_list = [float(x) for x in np.asarray(target_pose_7d, dtype=np.float64).reshape(7)]
        kwargs: dict[str, Any] = {}
        if last_qpos is not None and "last_qpos" in sig.parameters:
            # Curobo kinematics_fused_cu 严格要求 float32
            kwargs["last_qpos"] = np.asarray(last_qpos, dtype=np.float32)
        return plan_fn(target_pose=pose_list, **kwargs)

    def compute_fk_world(self, arm: str, arm_qpos_6d: np.ndarray) -> np.ndarray | None:
        """零副作用正向运动学（仅通过机器人自身运动学模型计算末端世界位姿 [x,y,z,qw,qx,qy,qz]）。"""
        if arm not in ("left", "right"):
            raise ValueError(f"非法机械臂名称: {arm}")
        if hasattr(self._env, "compute_fk_world"):
            res = self._env.compute_fk_world(arm, np.asarray(arm_qpos_6d, dtype=np.float64))
            return None if res is None else np.asarray(res, dtype=np.float64).reshape(7)

        robot = getattr(self._env, "robot", None)
        planner = getattr(robot, "left_planner" if arm == "left" else "right_planner", None) if robot is not None else None
        motion_gen = getattr(planner, "motion_gen", None) if planner is not None else None
        if motion_gen is None:
            return None
        try:
            import torch
            import transforms3d as t3d

            q = torch.tensor(np.asarray(arm_qpos_6d, dtype=np.float32).reshape(1, -1), device=motion_gen.tensor_args.device)
            kin_state = motion_gen.compute_kinematics(
                motion_gen.get_active_js(
                    importlib.import_module("curobo.types.state").JointState.from_position(
                        q, joint_names=planner.active_joints_name
                    )
                )
            )
            ee_p = kin_state.ee_position[0].detach().cpu().numpy().astype(np.float64)
            ee_q = kin_state.ee_quaternion[0].detach().cpu().numpy().astype(np.float64)
            base_p = np.asarray(planner.robot_origion_pose.p, dtype=np.float64)
            base_q = np.asarray(planner.robot_origion_pose.q, dtype=np.float64)
            R_b = t3d.quaternions.quat2mat(base_q)
            world_p = R_b @ ee_p + base_p
            world_q = t3d.quaternions.qmult(base_q, ee_q)
            return np.concatenate([world_p, world_q]).astype(np.float64)
        except Exception:
            return None

    def get_task_instruction(self, override: str | None = None) -> str:
        if override:
            return override.strip()
        if self._env is not None and hasattr(self._env, "get_instruction"):
            inst = self._env.get_instruction()
            if isinstance(inst, str) and len(inst.strip()) >= 5:
                return inst.strip()
        if self.robotwin_root is not None:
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

    # ------------------------------------------------------------------
    # 受控特权评估钩子（仅 run_eval.py 与 diag_3d_grounding.py 允许获取）
    # ------------------------------------------------------------------
    def get_privileged_eval_hooks(self) -> PrivilegedEvalHooks:
        """返回严格隔离的特权评估钩子；严禁传递给 system1/system2/system3。"""

        def _is_success() -> bool:
            if self._env is None:
                return False
            if hasattr(self._env, "check_success"):
                return bool(getattr(self._env, "eval_success", False) or self._env.check_success())
            return bool(getattr(self._env, "eval_success", False))

        def _has_secondary_collision() -> bool:
            if self._env is None or not hasattr(self._env, "scene"):
                return False
            # 仅统计末端穿透桌面或异常剧烈冲击
            if self._last_clean_obs is not None:
                lz = float(self._last_clean_obs["ee_pose_left"][2])
                rz = float(self._last_clean_obs["ee_pose_right"][2])
                table_z = float(getattr(self._env, "table_z_bias", 0.0) + 0.74)
                if lz < table_z - 0.005 or rz < table_z - 0.005:
                    return True
            return False

        def _list_dynamic_objects_gt() -> list[dict[str, Any]]:
            if self._env is None:
                return []
            if hasattr(self._env, "list_dynamic_objects_gt"):
                return list(self._env.list_dynamic_objects_gt())
            scene = getattr(self._env, "scene", None)
            if scene is None:
                return []
            robot_links = set()
            robot = getattr(self._env, "robot", None)
            if robot is not None:
                for attr in ("left_entity", "right_entity"):
                    ent = getattr(robot, attr, None)
                    if ent is not None:
                        robot_links.add(ent.get_name())
                        for lk in ent.get_links():
                            robot_links.add(lk.get_name())
            ignore = {"ground", "table", "wall", "desk", "floor", "room"}
            out: list[dict[str, Any]] = []
            for actor in scene.get_all_actors():
                name = actor.get_name() or ""
                if name in robot_links or any(tok in name.lower() for tok in ignore):
                    continue
                pose = actor.get_pose()
                pos = np.asarray(pose.p, dtype=np.float64)
                if not (-0.65 <= pos[0] <= 0.65 and -0.45 <= pos[1] <= 0.45 and 0.65 <= pos[2] <= 1.35):
                    continue
                is_static = False
                try:
                    sapien_mod = importlib.import_module("sapien")
                    body = actor.find_component_by_type(sapien_mod.physx.PhysxRigidDynamicComponent)
                    is_static = body is None
                except Exception:
                    is_static = bool(getattr(actor, "is_static", False))
                if not is_static:
                    out.append({"name": name, "actor": actor, "pos_xyz": pos, "quat_wxyz": np.asarray(pose.q, dtype=np.float64)})
            out.sort(key=lambda x: x["name"])
            return out

        def _place_unreachable_ood(seed: int, calibration: dict[str, Any]) -> None:
            objs = _list_dynamic_objects_gt()
            if not objs:
                raise RuntimeError("未找到可移动动态物体，无法构造不可达死角 OOD 场景")
            actor = objs[0]["actor"]
            left_base = np.asarray(calibration["left_base_xyz"], dtype=np.float64)
            right_base = np.asarray(calibration["right_base_xyz"], dtype=np.float64)
            max_reach = float(calibration["max_arm_reach"])
            table_z = float(calibration["table_z"])
            rng = np.random.default_rng(int(seed) + 7919)
            chosen_xy = (0.0, 0.34)
            for _ in range(200):
                cx = float(rng.uniform(-0.42, 0.42))
                cy = float(rng.uniform(0.26, 0.36))
                p3 = np.array([cx, cy, table_z + 0.05], dtype=np.float64)
                if np.linalg.norm(p3 - left_base) > max_reach + 0.04 and np.linalg.norm(p3 - right_base) > max_reach + 0.04:
                    chosen_xy = (cx, cy)
                    break
            sapien_mod = importlib.import_module("sapien")
            cur_pose = actor.get_pose()
            new_p = np.array([chosen_xy[0], chosen_xy[1], float(cur_pose.p[2])], dtype=np.float32)
            actor.set_pose(sapien_mod.Pose(p=new_p, q=cur_pose.q))
            for _ in range(15):
                self._env.scene.step()
            self._env._update_render()

        return PrivilegedEvalHooks(
            is_success_fn=_is_success,
            secondary_collision_fn=_has_secondary_collision,
            list_dynamic_objects_gt_fn=_list_dynamic_objects_gt,
            place_unreachable_ood_fn=_place_unreachable_ood,
        )

    def close(self) -> None:
        if self._env is not None:
            try:
                if hasattr(self._env, "close_env"):
                    self._env.close_env()
                elif hasattr(self._env, "close"):
                    self._env.close()
            finally:
                self._env = None
