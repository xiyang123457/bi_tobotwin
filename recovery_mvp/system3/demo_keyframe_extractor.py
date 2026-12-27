"""System 3 合法训练演示关键帧提取器（demo_keyframe_extractor.py）。

红线约束（Guard 1 & Guard 3）：
1. 仅允许读取底座 DP 原本用于训练的 demo_clean 演示文件（HDF5 或 Zarr）；
2. 严禁读取任何仿真器特权物体 6D 真值位姿或测试集数据；
3. 仅利用合法 RGB-D、14D qpos 关节序列（及演示自带的机器人本体末端位姿）切分阶段关键帧，
   生成供 System 3 策略接地编译使用的 dp_basin_anchor 统计特征与关键帧图像。
"""
from __future__ import annotations

import glob
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image


@dataclass
class StageKeyframeStats:
    keyframe_idx: int
    normalized_progress: float
    reference_qpos_mean_14d: list[float]
    reference_qpos_std_14d: list[float]
    workspace_center_offset_range_m: float
    basin_center_xyz: list[float] | None
    sample_rgb: np.ndarray | None = None  # HxWx3 uint8
    sample_depth_m: np.ndarray | None = None  # HxW float32
    saved_rgb_path: str | None = None


@dataclass
class DemoKeyframeBundle:
    task_name: str
    source_dir: str
    num_episodes_used: int
    keyframes: list[StageKeyframeStats] = field(default_factory=list)

    def to_metadata_dict(self) -> dict[str, Any]:
        return {
            "task_name": self.task_name,
            "source_dir": self.source_dir,
            "num_episodes_used": self.num_episodes_used,
            "keyframes": [
                {
                    "source": "demo_keyframe_stats",
                    "keyframe_idx": kf.keyframe_idx,
                    "normalized_progress": round(kf.normalized_progress, 4),
                    "workspace_center_offset_range_m": round(kf.workspace_center_offset_range_m, 4),
                    "reference_qpos_mean_14d": [round(x, 5) for x in kf.reference_qpos_mean_14d],
                    "reference_qpos_std_14d": [round(x, 5) for x in kf.reference_qpos_std_14d],
                    "basin_center_xyz": None if kf.basin_center_xyz is None else [round(x, 5) for x in kf.basin_center_xyz],
                    "saved_rgb_path": kf.saved_rgb_path,
                }
                for kf in self.keyframes
            ],
        }


def _decode_rgb_frame(raw: Any) -> np.ndarray:
    if isinstance(raw, (bytes, bytearray, np.bytes_)):
        import cv2

        arr = np.frombuffer(raw, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    arr = np.asarray(raw)
    if arr.ndim == 1:
        import cv2

        bgr = cv2.imdecode(arr.astype(np.uint8), cv2.IMREAD_COLOR)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[2] != 3:
        arr = np.moveaxis(arr, 0, -1)
    return arr.astype(np.uint8)


def _detect_keyframe_indices(qpos_seq_tx14: np.ndarray, num_keyframes: int = 3) -> list[int]:
    """根据双臂夹爪开合跳变点（合法本体状态）优先定位阶段关键帧，不足时按进度均匀补齐。"""
    T = int(qpos_seq_tx14.shape[0])
    if T <= 1:
        return [0] * num_keyframes

    g_left = qpos_seq_tx14[:, 6]
    g_right = qpos_seq_tx14[:, 13]
    dl = np.abs(np.diff(g_left))
    dr = np.abs(np.diff(g_right))
    events = np.where((dl > 0.25) | (dr > 0.25))[0] + 1

    picked: list[int] = []
    min_gap = max(3, T // (num_keyframes * 2 + 1))
    for idx in events.tolist():
        if not picked or abs(idx - picked[-1]) >= min_gap:
            picked.append(int(idx))
        if len(picked) >= num_keyframes:
            break

    if len(picked) < num_keyframes:
        # 用标准分段进度点补齐（例如 0.20, 0.50, 0.80）
        fallback = [int(round(p * (T - 1))) for p in np.linspace(0.20, 0.80, num=num_keyframes)]
        merged = sorted(set(picked + fallback))
        if len(merged) > num_keyframes:
            sel = np.linspace(0, len(merged) - 1, num=num_keyframes, dtype=int)
            picked = [merged[i] for i in sel]
        else:
            picked = merged
    return picked[:num_keyframes]


def extract_demo_keyframes_from_episodes(
    episodes: Sequence[dict[str, Any]],
    *,
    task_name: str,
    source_dir: str = "<in_memory>",
    num_keyframes: int = 3,
    save_dir: str | Path | None = None,
) -> DemoKeyframeBundle:
    """从合法演示列表提取阶段关键帧统计（每条 episode 含 qpos_14d [T,14]、可选 head_rgb [T,H,W,3]、head_depth [T,H,W]、ee_xyz [T,3]）。"""
    if not episodes:
        raise ValueError("episodes 为空，无法提取 DP 训练集合法关键帧")

    per_stage_qpos: list[list[np.ndarray]] = [[] for _ in range(num_keyframes)]
    per_stage_prog: list[list[float]] = [[] for _ in range(num_keyframes)]
    per_stage_ee: list[list[np.ndarray]] = [[] for _ in range(num_keyframes)]
    rep_rgb: list[np.ndarray | None] = [None] * num_keyframes
    rep_depth: list[np.ndarray | None] = [None] * num_keyframes

    for ep_i, ep in enumerate(episodes):
        qseq = np.asarray(ep["qpos_14d"], dtype=np.float64)
        if qseq.ndim != 2 or qseq.shape[1] != 14:
            raise ValueError(f"第 {ep_i} 条演示 qpos 维度非法: {qseq.shape}")
        T = qseq.shape[0]
        k_indices = _detect_keyframe_indices(qseq, num_keyframes=num_keyframes)
        ee_seq = ep.get("ee_xyz")
        rgb_seq = ep.get("head_rgb")
        depth_seq = ep.get("head_depth")

        for s_idx, f_idx in enumerate(k_indices):
            per_stage_qpos[s_idx].append(qseq[f_idx])
            per_stage_prog[s_idx].append(float(f_idx) / max(1.0, float(T - 1)))
            if ee_seq is not None and len(ee_seq) > f_idx:
                per_stage_ee[s_idx].append(np.asarray(ee_seq[f_idx], dtype=np.float64).reshape(3))
            if rep_rgb[s_idx] is None and rgb_seq is not None and len(rgb_seq) > f_idx:
                rep_rgb[s_idx] = _decode_rgb_frame(rgb_seq[f_idx])
            if rep_depth[s_idx] is None and depth_seq is not None and len(depth_seq) > f_idx:
                d = np.asarray(depth_seq[f_idx], dtype=np.float32)
                if np.isfinite(d).any() and float(np.nanmax(d)) > 20.0:
                    d = d / 1000.0
                rep_depth[s_idx] = d

    out_dir = Path(save_dir) if save_dir is not None else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    keyframes: list[StageKeyframeStats] = []
    for s_idx in range(num_keyframes):
        q_mat = np.stack(per_stage_qpos[s_idx], axis=0)
        q_mean = np.mean(q_mat, axis=0)
        q_std = np.std(q_mat, axis=0)
        prog_mean = float(np.mean(per_stage_prog[s_idx]))

        basin_center: list[float] | None = None
        offset_range = 0.14
        if per_stage_ee[s_idx]:
            ee_mat = np.stack(per_stage_ee[s_idx], axis=0)
            center = np.mean(ee_mat, axis=0)
            basin_center = [float(x) for x in center]
            radial = np.linalg.norm(ee_mat[:, :2] - center[:2].reshape(1, 2), axis=1)
            # 限制在合法通用范围 [0.08, 0.25]
            offset_range = float(np.clip(np.percentile(radial, 90) + 0.03, 0.08, 0.25))

        saved_path: str | None = None
        if out_dir is not None and rep_rgb[s_idx] is not None:
            img_path = out_dir / f"{task_name}_keyframe_{s_idx}.png"
            Image.fromarray(rep_rgb[s_idx], mode="RGB").save(img_path)
            saved_path = str(img_path)

        keyframes.append(
            StageKeyframeStats(
                keyframe_idx=s_idx,
                normalized_progress=prog_mean,
                reference_qpos_mean_14d=[float(x) for x in q_mean],
                reference_qpos_std_14d=[float(x) for x in q_std],
                workspace_center_offset_range_m=offset_range,
                basin_center_xyz=basin_center,
                sample_rgb=rep_rgb[s_idx],
                sample_depth_m=rep_depth[s_idx],
                saved_rgb_path=saved_path,
            )
        )

    bundle = DemoKeyframeBundle(
        task_name=task_name,
        source_dir=str(source_dir),
        num_episodes_used=len(episodes),
        keyframes=keyframes,
    )
    if out_dir is not None:
        (out_dir / f"{task_name}_keyframes_meta.json").write_text(
            json.dumps(bundle.to_metadata_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    return bundle


def extract_demo_keyframes_from_hdf5_dir(
    raw_demo_dir: str | Path,
    *,
    task_name: str,
    max_episodes: int = 30,
    num_keyframes: int = 3,
    save_dir: str | Path | None = None,
) -> DemoKeyframeBundle:
    """从 RoboTwin 2.0 demo_clean 训练 HDF5 目录提取合法关键帧（零特权物体位姿）。"""
    import h5py

    demo_dir = Path(raw_demo_dir)
    data_subdir = demo_dir / "data" if (demo_dir / "data").is_dir() else demo_dir
    files = sorted(glob.glob(str(data_subdir / "episode_*.hdf5")))[: int(max_episodes)]
    if not files:
        raise FileNotFoundError(f"在 {data_subdir} 下未找到任何 episode_*.hdf5 训练演示")

    episodes: list[dict[str, Any]] = []
    for idx, fp in enumerate(files):
        with h5py.File(fp, "r") as f:
            if "joint_action" in f and "vector" in f["joint_action"]:
                q = np.asarray(f["joint_action"]["vector"], dtype=np.float64)
            elif "state" in f and isinstance(f["state"], h5py.Dataset):
                q = np.asarray(f["state"], dtype=np.float64)
            elif "state" in f and isinstance(f["state"], h5py.Group):
                st = f["state"]
                req_keys = (
                    "left_arm_joint_states",
                    "left_ee_joint_states",
                    "right_arm_joint_states",
                    "right_ee_joint_states",
                )
                if not all(k in st for k in req_keys):
                    raise KeyError(f"{fp} 的 state group 缺少必需本体键 {req_keys}，实际: {sorted(st.keys())}")
                la = np.asarray(st["left_arm_joint_states"], dtype=np.float64)
                lg = np.asarray(st["left_ee_joint_states"], dtype=np.float64).reshape(la.shape[0], -1)
                ra = np.asarray(st["right_arm_joint_states"], dtype=np.float64)
                rg = np.asarray(st["right_ee_joint_states"], dtype=np.float64).reshape(ra.shape[0], -1)
                q = np.concatenate([la, lg, ra, rg], axis=-1)
            else:
                raise KeyError(f"{fp} 缺少 joint_action/vector 或 state 合法本体键")

            ep_item: dict[str, Any] = {"qpos_14d": q}
            # 仅第一条演示读取代表性 RGB/Depth 图像即可满足多模态提示，加速扫描
            if idx == 0:
                if "observation" in f and "head_camera" in f["observation"]:
                    hc = f["observation"]["head_camera"]
                    if "rgb" in hc:
                        ep_item["head_rgb"] = hc["rgb"][:]
                    if "depth" in hc:
                        ep_item["head_depth"] = hc["depth"][:]
                elif "vision" in f and "cam_head" in f["vision"]:
                    ch = f["vision"]["cam_head"]
                    if "colors" in ch:
                        ep_item["head_rgb"] = ch["colors"][:]
                    if "depths" in ch:
                        ep_item["head_depth"] = ch["depths"][:]

            # 可选读取合法本体末端位姿（endpose / state.left_ee_poses 均为机械臂自身 FK）
            if "endpose" in f and "left_endpose" in f["endpose"]:
                le = np.asarray(f["endpose"]["left_endpose"], dtype=np.float64)
                if le.ndim == 2 and le.shape[1] >= 3:
                    ep_item["ee_xyz"] = le[:, :3]
            elif "state" in f and isinstance(f["state"], h5py.Group) and "left_ee_poses" in f["state"]:
                le = np.asarray(f["state"]["left_ee_poses"], dtype=np.float64)
                if le.ndim == 2 and le.shape[1] >= 3:
                    ep_item["ee_xyz"] = le[:, :3]
            episodes.append(ep_item)

    return extract_demo_keyframes_from_episodes(
        episodes,
        task_name=task_name,
        source_dir=str(demo_dir),
        num_keyframes=num_keyframes,
        save_dir=save_dir,
    )
