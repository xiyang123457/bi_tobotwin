"""2D 像素点/框 -> 5×5 深度中位数补丁 -> 机械臂基座/世界 3D 坐标反投影（grounding_3d.py）。

严格对齐 RoboTwin 2.0 / SAPIEN 相机坐标系约定（已核对 envs/camera/camera.py）：
1. Camera.get_depth() 取 -position[..., 2]（即相机前方正深度 Z_cv），原始输出为毫米，经 CleanObsWrapper 已统一为米；
2. Camera.get_config()["intrinsic_cv"] 为标准 3x3 OpenCV 内参矩阵 K；
3. Camera.get_config()["extrinsic_cv"] 为标准 OpenCV 世界到相机外参 T_cw（3x4 或 4x4）：
     p_cam_cv = [(u - cx) * z / fx, (v - cy) * z / fy, z]
     p_world  = (inv(T_cw) @ [p_cam_cv, 1])[:3]
4. 抗噪铁律（LOCKED）：取中心点周围 5×5 像素邻域，过滤无效深度（<=0.05m 或 >=3.0m）与桌面背景极值后取中位数深度 z_med；
5. 严禁静默兜底：深度全无效或越界时返回明确失败码（DEPTH_INVALID / OUT_OF_BOUNDS / INVALID_CAMERA）。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np


@dataclass(frozen=True)
class Grounding3DResult:
    ok: bool
    xyz: np.ndarray | None
    z_med_m: float | None = None
    pixel_uv: tuple[float, float] | None = None
    valid_patch_pixels: int = 0
    error_code: str | None = None
    detail: str = ""


def _to_4x4(mat: np.ndarray) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float64)
    if arr.shape == (4, 4):
        return arr
    if arr.shape == (3, 4):
        out = np.eye(4, dtype=np.float64)
        out[:3, :] = arr
        return out
    raise ValueError(f"外参矩阵形状必须为 (3, 4) 或 (4, 4)，实际得到 {arr.shape}")


def unproject_pixel_cv_to_world(
    u: float,
    v: float,
    z_m: float,
    cam_intrinsics: np.ndarray,
    cam_extrinsics_cv: np.ndarray,
) -> np.ndarray:
    """按 OpenCV 内外参约定反投影单像素 (u, v, z_m) 到世界/基座 3D 坐标。"""
    K = np.asarray(cam_intrinsics, dtype=np.float64).reshape(3, 3)
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    if abs(fx) < 1e-8 or abs(fy) < 1e-8:
        raise ValueError(f"非法相机内参焦距 fx={fx}, fy={fy}")

    T_cw = _to_4x4(cam_extrinsics_cv)
    T_wc = np.linalg.inv(T_cw)

    x_c = (float(u) - cx) * float(z_m) / fx
    y_c = (float(v) - cy) * float(z_m) / fy
    p_cam = np.array([x_c, y_c, float(z_m)], dtype=np.float64)
    p_world = T_wc[:3, :3] @ p_cam + T_wc[:3, 3]
    return p_world.astype(np.float64)


def unproject_pixel_gl_to_world(
    u: float,
    v: float,
    z_m: float,
    cam_intrinsics: np.ndarray,
    cam2world_gl: np.ndarray,
) -> np.ndarray:
    """按 SAPIEN OpenGL cam2world_gl 矩阵反投影（用于 diag_3d_grounding 交叉核验符号约定）。"""
    K = np.asarray(cam_intrinsics, dtype=np.float64).reshape(3, 3)
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    x_cv = (float(u) - cx) * float(z_m) / fx
    y_cv = (float(v) - cy) * float(z_m) / fy
    # OpenCV (+X right, +Y down, +Z forward) -> OpenGL (+X right, +Y up, -Z forward)
    p_gl = np.array([x_cv, -y_cv, -float(z_m)], dtype=np.float64)
    T_gl = _to_4x4(cam2world_gl)
    return (T_gl[:3, :3] @ p_gl + T_gl[:3, 3]).astype(np.float64)


def project_world_to_pixel_cv(
    xyz_world: np.ndarray,
    cam_intrinsics: np.ndarray,
    cam_extrinsics_cv: np.ndarray,
) -> tuple[float, float, float]:
    """正向投影世界 3D 点到 OpenCV 像素坐标 (u, v, z_m)。"""
    K = np.asarray(cam_intrinsics, dtype=np.float64).reshape(3, 3)
    T_cw = _to_4x4(cam_extrinsics_cv)
    p_w = np.asarray(xyz_world, dtype=np.float64).reshape(3)
    p_c = T_cw[:3, :3] @ p_w + T_cw[:3, 3]
    z = float(p_c[2])
    if z <= 1e-6:
        raise ValueError(f"点位于相机后方或光心平面上: z={z}")
    u = float(K[0, 0] * (p_c[0] / z) + K[0, 2])
    v = float(K[1, 1] * (p_c[1] / z) + K[1, 2])
    return u, v, z


def project_world_point_to_pixel(
    ee_xyz: np.ndarray,
    intrinsics: np.ndarray,
    extrinsics: np.ndarray,
) -> tuple[float, float, float]:
    """v1.2 契约别名：将合法 FK 末端世界坐标投影至相机 OpenCV 像素 (u, v, z_m)（零额外检测器）。"""
    return project_world_to_pixel_cv(ee_xyz, intrinsics, extrinsics)


def crop_fk_ee_roi(
    rgb_head: np.ndarray,
    ee_xyz: np.ndarray,
    cam_intrinsics_head: np.ndarray,
    cam_extrinsics_head: np.ndarray,
    *,
    crop_ratio: float = 0.45,
) -> tuple[np.ndarray | None, tuple[int, int, int, int] | None]:
    """按合法 FK 末端投影 (u, v) 从 head_camera 裁切正方形局部 ROI（<1 ms，零特权信息）。

    返回:
        (cropped_rgb_uint8_or_none, (x0, y0, x1, y1)_or_none)
    """
    img = np.asarray(rgb_head, dtype=np.uint8)
    if img.ndim != 3 or img.shape[2] != 3:
        return None, None
    H, W = int(img.shape[0]), int(img.shape[1])
    if H <= 4 or W <= 4:
        return None, None
    try:
        u, v, z = project_world_point_to_pixel(ee_xyz, cam_intrinsics_head, cam_extrinsics_head)
    except ValueError:
        return None, None
    if not (np.isfinite(u) and np.isfinite(v) and np.isfinite(z)) or z <= 0.05:
        return None, None
    if u < -0.25 * W or u > 1.25 * W or v < -0.25 * H or v > 1.25 * H:
        return None, None

    ratio = float(np.clip(crop_ratio, 0.15, 1.0))
    side = max(16, int(round(min(H, W) * ratio)))
    side = min(side, H, W)
    half = side // 2
    uc = int(round(np.clip(u, 0.0, float(W - 1))))
    vc = int(round(np.clip(v, 0.0, float(H - 1))))

    x0 = max(0, min(W - side, uc - half))
    y0 = max(0, min(H - side, vc - half))
    x1 = x0 + side
    y1 = y0 + side
    return img[y0:y1, x0:x1].copy(), (int(x0), int(y0), int(x1), int(y1))


def unproject_2d_to_3d(
    uv: Sequence[float],
    depth_head: np.ndarray | None,
    cam_intrinsics_head: np.ndarray,
    cam_extrinsics_head: np.ndarray,
    *,
    coord_mode: Literal["pixel", "normalized"] = "pixel",
    patch_size: int = 5,
    depth_min_m: float = 0.05,
    depth_max_m: float = 3.0,
    table_z_hint: float | None = None,
    table_bg_margin_m: float = 0.008,
) -> Grounding3DResult:
    """将 2D 点 (u, v) 经 5×5 有效深度中位数反投影为机械臂基座/世界 3D 坐标。"""
    if depth_head is None:
        return Grounding3DResult(ok=False, xyz=None, error_code="DEPTH_INVALID", detail="depth_head 为 None")

    depth = np.asarray(depth_head, dtype=np.float64)
    if depth.ndim != 2:
        return Grounding3DResult(ok=False, xyz=None, error_code="DEPTH_INVALID", detail=f"depth 维度非法: {depth.shape}")
    # 防御性单位换算（若上游直接传毫米）
    finite_all = depth[np.isfinite(depth)]
    if finite_all.size > 0 and float(np.nanmax(finite_all)) > 20.0:
        depth = depth / 1000.0

    H, W = depth.shape
    u_raw, v_raw = float(uv[0]), float(uv[1])
    if not (np.isfinite(u_raw) and np.isfinite(v_raw)):
        return Grounding3DResult(ok=False, xyz=None, error_code="OUT_OF_BOUNDS", detail=f"非有限坐标: {uv}")

    if coord_mode == "normalized":
        u = u_raw * (W - 1) if 0.0 <= u_raw <= 1.0 else u_raw
        v = v_raw * (H - 1) if 0.0 <= v_raw <= 1.0 else v_raw
    else:
        u, v = u_raw, v_raw

    if u < 0.0 or u > float(W - 1) or v < 0.0 or v > float(H - 1):
        return Grounding3DResult(
            ok=False,
            xyz=None,
            pixel_uv=(u, v),
            error_code="OUT_OF_BOUNDS",
            detail=f"像素 ({u:.1f}, {v:.1f}) 超出图像范围 ({W}x{H})",
        )

    half = max(1, int(patch_size) // 2)
    uc, vc = int(round(u)), int(round(v))
    u0, u1 = max(0, uc - half), min(W, uc + half + 1)
    v0, v1 = max(0, vc - half), min(H, vc + half + 1)
    patch = depth[v0:v1, u0:u1]
    valid_mask = np.isfinite(patch) & (patch > float(depth_min_m)) & (patch < float(depth_max_m))
    valid_vals = patch[valid_mask]
    if valid_vals.size == 0:
        return Grounding3DResult(
            ok=False,
            xyz=None,
            pixel_uv=(u, v),
            valid_patch_pixels=0,
            error_code="DEPTH_INVALID",
            detail=f"5x5 邻域 [{u0}:{u1}, {v0}:{v1}] 内无有效深度值",
        )

    # 过滤桌面背景极值：优先剔除明显落在桌面及以下的背景像素（若前景非空则取前景中位数）
    selected_vals = valid_vals
    try:
        K = np.asarray(cam_intrinsics_head, dtype=np.float64).reshape(3, 3)
        T_cw = _to_4x4(cam_extrinsics_head)
        T_wc = np.linalg.inv(T_cw)
    except Exception as exc:
        return Grounding3DResult(ok=False, xyz=None, pixel_uv=(u, v), error_code="INVALID_CAMERA", detail=str(exc))

    if table_z_hint is not None:
        ys, xs = np.nonzero(valid_mask)
        us = (xs + u0).astype(np.float64)
        vs = (ys + v0).astype(np.float64)
        zs = patch[ys, xs]
        xc = (us - K[0, 2]) * zs / K[0, 0]
        yc = (vs - K[1, 2]) * zs / K[1, 1]
        pts_c = np.stack([xc, yc, zs], axis=1)
        pts_w = (T_wc[:3, :3] @ pts_c.T).T + T_wc[:3, 3].reshape(1, 3)
        fg_mask = pts_w[:, 2] >= (float(table_z_hint) + float(table_bg_margin_m))
        if np.any(fg_mask):
            selected_vals = zs[fg_mask]
    elif valid_vals.size >= 5:
        # 无 table_z_hint 时：若 5x5 补丁跨物体边缘出现双峰（最大深度比最小深度远 >4cm），过滤最远端背景 25%
        if float(np.max(valid_vals) - np.min(valid_vals)) > 0.04:
            cutoff = float(np.percentile(valid_vals, 75))
            fg = valid_vals[valid_vals <= cutoff]
            if fg.size > 0:
                selected_vals = fg

    z_med = float(np.median(selected_vals))
    xyz = unproject_pixel_cv_to_world(u, v, z_med, K, T_cw)
    if not np.all(np.isfinite(xyz)):
        return Grounding3DResult(ok=False, xyz=None, z_med_m=z_med, pixel_uv=(u, v), error_code="DEPTH_INVALID", detail="反投影结果为非有限值")

    return Grounding3DResult(
        ok=True,
        xyz=xyz,
        z_med_m=z_med,
        pixel_uv=(u, v),
        valid_patch_pixels=int(selected_vals.size),
        error_code=None,
        detail="ok",
    )


def unproject_bbox_to_3d(
    bbox_xyxy: Sequence[float],
    depth_head: np.ndarray | None,
    cam_intrinsics_head: np.ndarray,
    cam_extrinsics_head: np.ndarray,
    *,
    coord_mode: Literal["pixel", "normalized"] = "pixel",
    patch_size: int = 5,
    depth_min_m: float = 0.05,
    depth_max_m: float = 3.0,
    table_z_hint: float | None = None,
) -> Grounding3DResult:
    """将 2D 框 [x1, y1, x2, y2] 取中心点并反投影至 3D。"""
    if len(bbox_xyxy) != 4:
        return Grounding3DResult(ok=False, xyz=None, error_code="OUT_OF_BOUNDS", detail=f"bbox 长度须为 4，实际 {len(bbox_xyxy)}")
    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
    if x2 < x1 or y2 < y1:
        return Grounding3DResult(ok=False, xyz=None, error_code="OUT_OF_BOUNDS", detail=f"非法 bbox: {bbox_xyxy}")
    uc = 0.5 * (x1 + x2)
    vc = 0.5 * (y1 + y2)
    return unproject_2d_to_3d(
        (uc, vc),
        depth_head,
        cam_intrinsics_head,
        cam_extrinsics_head,
        coord_mode=coord_mode,
        patch_size=patch_size,
        depth_min_m=depth_min_m,
        depth_max_m=depth_max_m,
        table_z_hint=table_z_hint,
    )


def estimate_table_z_from_depth(
    depth_head: np.ndarray | None,
    cam_intrinsics_head: np.ndarray,
    cam_extrinsics_head: np.ndarray,
    *,
    x_bounds: tuple[float, float] = (-0.42, 0.42),
    y_bounds: tuple[float, float] = (-0.30, 0.25),
    z_search_range: tuple[float, float] = (0.68, 0.80),
    fallback_table_z: float = 0.74,
) -> float:
    """仅利用合法深度图估计当前桌面高度（兼容 demo_randomized 的 ±3cm 桌面高度随机化，零特权读取）。"""
    if depth_head is None:
        return float(fallback_table_z)
    depth = np.asarray(depth_head, dtype=np.float64)
    if depth.ndim != 2:
        return float(fallback_table_z)
    finite = depth[np.isfinite(depth)]
    if finite.size == 0:
        return float(fallback_table_z)
    if float(np.nanmax(finite)) > 20.0:
        depth = depth / 1000.0

    K = np.asarray(cam_intrinsics_head, dtype=np.float64).reshape(3, 3)
    T_wc = np.linalg.inv(_to_4x4(cam_extrinsics_head))
    H, W = depth.shape
    # 步长 4 降采样，毫秒级耗时
    vs = np.arange(0, H, 4, dtype=np.float64)
    us = np.arange(0, W, 4, dtype=np.float64)
    uu, vv = np.meshgrid(us, vs)
    sub = depth[::4, ::4]
    valid = np.isfinite(sub) & (sub > 0.1) & (sub < 3.0)
    if not np.any(valid):
        return float(fallback_table_z)
    z = sub[valid]
    xc = (uu[valid] - K[0, 2]) * z / K[0, 0]
    yc = (vv[valid] - K[1, 2]) * z / K[1, 1]
    pts_c = np.stack([xc, yc, z], axis=1)
    pts_w = (T_wc[:3, :3] @ pts_c.T).T + T_wc[:3, 3].reshape(1, 3)
    in_table = (
        (pts_w[:, 0] >= x_bounds[0])
        & (pts_w[:, 0] <= x_bounds[1])
        & (pts_w[:, 1] >= y_bounds[0])
        & (pts_w[:, 1] <= y_bounds[1])
        & (pts_w[:, 2] >= z_search_range[0])
        & (pts_w[:, 2] <= z_search_range[1])
    )
    zs = pts_w[in_table, 2]
    if zs.size < 30:
        return float(fallback_table_z)
    # 桌面在工作区内占主导面积，取下 25% 分位数可避开桌面上方物体和手臂
    return float(np.percentile(zs, 25))
