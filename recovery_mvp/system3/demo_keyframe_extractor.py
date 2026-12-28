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
    active_arm: str = "left"  # "left" | "right" | "both"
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
                    "active_arm": kf.active_arm,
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


def _detect_active_arm_in_window(qseq: np.ndarray, f_idx: int, half_window: int = 5) -> tuple[str, float, float]:
    """根据合法本体轨迹在 [f_idx-5, f_idx+5] 内的关节运动量与夹爪活跃度判定该阶段主动臂。"""
    T = int(qseq.shape[0])
    lo = max(0, int(f_idx) - int(half_window))
    hi = min(T, int(f_idx) + int(half_window) + 1)
    win = qseq[lo:hi]
    if win.shape[0] < 2:
        l_closed = float(qseq[f_idx, 6]) < 0.5
        r_closed = float(qseq[f_idx, 13]) < 0.5
        if r_closed and not l_closed:
            return "right", 0.0, 1.0
        if l_closed and r_closed:
            return "both", 1.0, 1.0
        return "left", 1.0, 0.0

    dq_l = float(np.sum(np.linalg.norm(np.diff(win[:, 0:6], axis=0), axis=1)))
    dq_r = float(np.sum(np.linalg.norm(np.diff(win[:, 7:13], axis=0), axis=1)))
    dg_l = float(np.sum(np.abs(np.diff(win[:, 6]))))
    dg_r = float(np.sum(np.abs(np.diff(win[:, 13]))))
    # 夹爪开合是强阶段事件信号，赋权后与关节运动量合并评估主动度
    score_l = dq_l + 2.0 * dg_l + (0.25 if float(qseq[f_idx, 6]) < 0.35 else 0.0)
    score_r = dq_r + 2.0 * dg_r + (0.25 if float(qseq[f_idx, 13]) < 0.35 else 0.0)

    if score_l < 1e-4 and score_r < 1e-4:
        return "left", score_l, score_r
    ratio = min(score_l, score_r) / max(score_l, score_r, 1e-6)
    if ratio >= 0.55 and min(score_l, score_r) >= 0.15:
        return "both", score_l, score_r
    return ("left" if score_l >= score_r else "right"), score_l, score_r


def extract_demo_keyframes_from_episodes(
    episodes: Sequence[dict[str, Any]],
    *,
    task_name: str,
    source_dir: str = "<in_memory>",
    num_keyframes: int = 3,
    save_dir: str | Path | None = None,
) -> DemoKeyframeBundle:
    """从合法演示列表提取阶段关键帧统计（v1.2 按阶段主动臂提取 basin_center_xyz 与 active_arm）。"""
    if not episodes:
        raise ValueError("episodes 为空，无法提取 DP 训练集合法关键帧")

    per_stage_qpos: list[list[np.ndarray]] = [[] for _ in range(num_keyframes)]
    per_stage_prog: list[list[float]] = [[] for _ in range(num_keyframes)]
    per_stage_left_ee: list[list[np.ndarray]] = [[] for _ in range(num_keyframes)]
    per_stage_right_ee: list[list[np.ndarray]] = [[] for _ in range(num_keyframes)]
    per_stage_active_ee: list[list[np.ndarray]] = [[] for _ in range(num_keyframes)]
    per_stage_arm_scores: list[list[tuple[float, float]]] = [[] for _ in range(num_keyframes)]
    per_stage_arm_votes: list[list[str]] = [[] for _ in range(num_keyframes)]
    rep_rgb: list[np.ndarray | None] = [None] * num_keyframes
    rep_depth: list[np.ndarray | None] = [None] * num_keyframes

    for ep_i, ep in enumerate(episodes):
        qseq = np.asarray(ep["qpos_14d"], dtype=np.float64)
        if qseq.ndim != 2 or qseq.shape[1] != 14:
            raise ValueError(f"第 {ep_i} 条演示 qpos 维度非法: {qseq.shape}")
        T = qseq.shape[0]
        k_indices = _detect_keyframe_indices(qseq, num_keyframes=num_keyframes)
        left_ee_seq = ep.get("left_ee_xyz", ep.get("ee_xyz"))
        right_ee_seq = ep.get("right_ee_xyz")
        rgb_seq = ep.get("head_rgb")
        depth_seq = ep.get("head_depth")

        for s_idx, f_idx in enumerate(k_indices):
            per_stage_qpos[s_idx].append(qseq[f_idx])
            per_stage_prog[s_idx].append(float(f_idx) / max(1.0, float(T - 1)))
            arm_vote, s_l, s_r = _detect_active_arm_in_window(qseq, f_idx, half_window=5)
            per_stage_arm_scores[s_idx].append((s_l, s_r))
            per_stage_arm_votes[s_idx].append(arm_vote)

            l_pt = None
            r_pt = None
            if left_ee_seq is not None and len(left_ee_seq) > f_idx:
                l_pt = np.asarray(left_ee_seq[f_idx], dtype=np.float64).reshape(3)
                per_stage_left_ee[s_idx].append(l_pt)
            if right_ee_seq is not None and len(right_ee_seq) > f_idx:
                r_pt = np.asarray(right_ee_seq[f_idx], dtype=np.float64).reshape(3)
                per_stage_right_ee[s_idx].append(r_pt)

            if arm_vote == "right" and r_pt is not None:
                per_stage_active_ee[s_idx].append(r_pt)
            elif arm_vote == "both" and l_pt is not None and r_pt is not None:
                l_closed = float(qseq[f_idx, 6]) < 0.35
                r_closed = float(qseq[f_idx, 13]) < 0.35
                if l_closed and not r_closed:
                    per_stage_active_ee[s_idx].append(l_pt)
                elif r_closed and not l_closed:
                    per_stage_active_ee[s_idx].append(r_pt)
                else:
                    per_stage_active_ee[s_idx].append(0.5 * (l_pt + r_pt))
            elif l_pt is not None:
                per_stage_active_ee[s_idx].append(l_pt)
            elif r_pt is not None:
                per_stage_active_ee[s_idx].append(r_pt)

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

        # 汇总该阶段跨演示的主动臂判定
        mean_sl = float(np.mean([x[0] for x in per_stage_arm_scores[s_idx]]))
        mean_sr = float(np.mean([x[1] for x in per_stage_arm_scores[s_idx]]))
        if mean_sl < 1e-4 and mean_sr < 1e-4:
            stage_active_arm = "left"
        else:
            ratio = min(mean_sl, mean_sr) / max(mean_sl, mean_sr, 1e-6)
            if ratio >= 0.55 and min(mean_sl, mean_sr) >= 0.15:
                stage_active_arm = "both"
            else:
                stage_active_arm = "left" if mean_sl >= mean_sr else "right"

        # 优先采用按阶段主动臂收集的末端坐标；若阶段明确为单臂且对应侧可用，保持单臂一致性
        chosen_ee_list = per_stage_active_ee[s_idx]
        if stage_active_arm == "left" and per_stage_left_ee[s_idx]:
            chosen_ee_list = per_stage_left_ee[s_idx]
        elif stage_active_arm == "right" and per_stage_right_ee[s_idx]:
            chosen_ee_list = per_stage_right_ee[s_idx]

        basin_center: list[float] | None = None
        offset_range = 0.14
        if chosen_ee_list:
            ee_mat = np.stack(chosen_ee_list, axis=0)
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
                active_arm=stage_active_arm,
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

            # 读取双臂合法本体末端位姿（endpose / state.{left,right}_ee_poses 均为机械臂自身 FK）
            if "endpose" in f:
                ep_g = f["endpose"]
                if "left_endpose" in ep_g:
                    le = np.asarray(ep_g["left_endpose"], dtype=np.float64)
                    if le.ndim == 2 and le.shape[1] >= 3:
                        ep_item["left_ee_xyz"] = le[:, :3]
                        ep_item["ee_xyz"] = le[:, :3]
                if "right_endpose" in ep_g:
                    re_arr = np.asarray(ep_g["right_endpose"], dtype=np.float64)
                    if re_arr.ndim == 2 and re_arr.shape[1] >= 3:
                        ep_item["right_ee_xyz"] = re_arr[:, :3]
            elif "state" in f and isinstance(f["state"], h5py.Group):
                st_g = f["state"]
                if "left_ee_poses" in st_g:
                    le = np.asarray(st_g["left_ee_poses"], dtype=np.float64)
                    if le.ndim == 2 and le.shape[1] >= 3:
                        ep_item["left_ee_xyz"] = le[:, :3]
                        ep_item["ee_xyz"] = le[:, :3]
                if "right_ee_poses" in st_g:
                    re_arr = np.asarray(st_g["right_ee_poses"], dtype=np.float64)
                    if re_arr.ndim == 2 and re_arr.shape[1] >= 3:
                        ep_item["right_ee_xyz"] = re_arr[:, :3]
            episodes.append(ep_item)

    return extract_demo_keyframes_from_episodes(
        episodes,
        task_name=task_name,
        source_dir=str(demo_dir),
        num_keyframes=num_keyframes,
        save_dir=save_dir,
    )
