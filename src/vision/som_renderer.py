"""336x196 单主视角裁切与 3D-to-2D 高对比度 Shaded SoM 渲染器。

严格遵循 configs/ours_frozen_v2.yaml 的 vision_partitioning 冻结口径：
- 仅使用 head_camera RGB，严禁拼接腕部相机；
- 精确裁切并双线性缩放到 336x196（28x28 patch 精确对齐，12x7=84 visual tokens）；
- 仅支持两种允许模式：som_3zone_reachability / clean_crop_336x196；
- Zone A (青色 cyan)、Zone B (黄色 yellow)、Zone C (紫色 purple) 均由真实 3D 桌面多边形经 SAPIEN K 与 T_cw 投影得到。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def project_3d_points_to_cropped_2d(
    points_world_3d: np.ndarray,
    intrinsic_cv: np.ndarray,
    extrinsic_cv: np.ndarray,
    crop_xyxy: tuple[int, int, int, int],
    target_wh: tuple[int, int] = (336, 196),
) -> np.ndarray:
    """将世界坐标系 3D 点经 SAPIEN OpenCV 内外参投影，再映射到裁切缩放后的 2D 像素坐标。

    Args:
        points_world_3d: (N, 3) 世界坐标点。
        intrinsic_cv: (3, 3) 相机内参 K。
        extrinsic_cv: (3, 4) 或 (4, 4) 世界到相机外参 T_{c<-w}（OpenCV 坐标系：+X 右, +Y 下, +Z 前）。
        crop_xyxy: 原图裁切框 (x1, y1, x2, y2)。
        target_wh: 输出目标分辨率，冻结为 (336, 196)。
    Returns:
        (N, 2) 浮点像素坐标 (u, v)，位于目标分辨率坐标系中。
    """
    pts = np.asarray(points_world_3d, dtype=np.float64).reshape(-1, 3)
    K = np.asarray(intrinsic_cv, dtype=np.float64).reshape(3, 3)
    E = np.asarray(extrinsic_cv, dtype=np.float64)
    if E.shape == (4, 4):
        R = E[:3, :3]
        t = E[:3, 3]
    elif E.shape == (3, 4):
        R = E[:, :3]
        t = E[:, 3]
    else:
        raise ValueError(f"extrinsic_cv 形状非法: {E.shape}，应为 (3,4) 或 (4,4)")

    p_cam = (R @ pts.T).T + t.reshape(1, 3)
    z = np.clip(p_cam[:, 2], 1e-6, None)
    uvw = (K @ p_cam.T).T
    u_raw = uvw[:, 0] / z
    v_raw = uvw[:, 1] / z

    x1, y1, x2, y2 = [float(c) for c in crop_xyxy]
    crop_w = max(1.0, x2 - x1)
    crop_h = max(1.0, y2 - y1)
    out_w, out_h = float(target_wh[0]), float(target_wh[1])

    u_out = (u_raw - x1) * (out_w / crop_w)
    v_out = (v_raw - y1) * (out_h / crop_h)
    return np.stack([u_out, v_out], axis=1)


def _polygon_xy_to_world_3d(poly_xy: list[list[float]], table_z: float) -> np.ndarray:
    arr = np.asarray(poly_xy, dtype=np.float64).reshape(-1, 2)
    z_col = np.full((arr.shape[0], 1), float(table_z), dtype=np.float64)
    return np.hstack([arr, z_col])


def _rasterize_polygon_mask(width: int, height: int, pts_2d: np.ndarray) -> np.ndarray:
    mask_img = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask_img)
    poly_tuples = [(float(x), float(y)) for x, y in pts_2d]
    if len(poly_tuples) >= 3:
        draw.polygon(poly_tuples, fill=255)
    return np.asarray(mask_img, dtype=np.uint8) > 0


def _box_sum(integral: np.ndarray, x: np.ndarray, y: np.ndarray, bw: int, bh: int) -> np.ndarray:
    return (
        integral[y + bh, x + bw]
        - integral[y, x + bw]
        - integral[y + bh, x]
        + integral[y, x]
    )


def _pick_label_anchor(
    mask: np.ndarray,
    fallback_pts: np.ndarray,
    *,
    avoid_mask: np.ndarray | None = None,
    box_w: int = 20,
    box_h: int = 20,
) -> tuple[int, int]:
    """在区域 mask 内选择清晰的安全角标锚点；对外环 C 优先避开 avoid_mask 并落入宽阔紫色带。"""
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        cx = int(np.clip(np.mean(fallback_pts[:, 0]), 6, w - box_w - 4))
        cy = int(np.clip(np.mean(fallback_pts[:, 1]), 6, h - box_h - 4))
        return cx, cy

    if avoid_mask is not None and np.any(avoid_mask):
        margin = 4
        max_x = max(margin, w - box_w - margin)
        max_y = max(margin, h - box_h - margin)
        int_m = np.pad(mask.astype(np.int32), ((1, 0), (1, 0))).cumsum(axis=0).cumsum(axis=1)
        int_a = np.pad(avoid_mask.astype(np.int32), ((1, 0), (1, 0))).cumsum(axis=0).cumsum(axis=1)

        gx, gy = np.meshgrid(
            np.arange(margin, max_x + 1, 2, dtype=np.int32),
            np.arange(margin, max_y + 1, 2, dtype=np.int32),
        )
        gx_f = gx.ravel()
        gy_f = gy.ravel()
        in_cnt = _box_sum(int_m, gx_f, gy_f, box_w, box_h)
        av_cnt = _box_sum(int_a, gx_f, gy_f, box_w, box_h)

        # 优先选择完全不与 avoid_mask 重叠且覆盖 mask 面积充足的候选框
        clean = (av_cnt == 0) & (in_cnt >= int(0.6 * box_w * box_h))
        if not np.any(clean):
            clean = (av_cnt == 0) & (in_cnt > 0)
        if not np.any(clean):
            min_av = int(np.min(av_cnt[in_cnt > 0])) if np.any(in_cnt > 0) else int(np.min(av_cnt))
            clean = (av_cnt == min_av) & (in_cnt > 0)

        cand_x = gx_f[clean]
        cand_y = gy_f[clean]
        cand_in = in_cnt[clean]
        if len(cand_x) > 0:
            # 筛选覆盖度位于前 25% 的宽阔位置，再取离 avoid_mask 质心/边缘最远且偏上外侧的锚点
            in_thresh = np.percentile(cand_in, 75)
            good = cand_in >= in_thresh
            cand_x = cand_x[good]
            cand_y = cand_y[good]

            ay_pts, ax_pts = np.nonzero(avoid_mask)
            # 对 avoid_mask 稀疏采样加速最近距离计算
            step = max(1, len(ax_pts) // 400)
            ax_s = ax_pts[::step].astype(np.float32)
            ay_s = ay_pts[::step].astype(np.float32)
            cx_c = (cand_x + box_w * 0.5).astype(np.float32)[:, None]
            cy_c = (cand_y + box_h * 0.5).astype(np.float32)[:, None]
            min_dist2 = np.min((cx_c - ax_s[None, :]) ** 2 + (cy_c - ay_s[None, :]) ** 2, axis=1)
            # 轻微偏好上半区域与靠外侧，使角标稳定醒目
            score = np.sqrt(min_dist2) - 0.05 * cand_y.astype(np.float32)
            best_idx = int(np.argmax(score))
            return int(cand_x[best_idx]), int(cand_y[best_idx])

    # A/B 实心区域：取垂直 18% 分位点、水平偏左的安全位置，视觉清晰且少挡物体
    y_target = int(np.percentile(ys, 18))
    row_xs = xs[np.abs(ys - y_target) <= 2]
    x_target = int(np.percentile(row_xs, 20)) if len(row_xs) > 0 else int(np.percentile(xs, 25))
    return (
        int(np.clip(x_target, 6, w - box_w - 6)),
        int(np.clip(y_target, 6, h - box_h - 6)),
    )


def _load_bold_font(size: int = 16) -> ImageFont.ImageFont:
    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if Path(candidate).is_file():
            try:
                return ImageFont.truetype(candidate, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


class SoMRenderer:
    """336x196 视觉前处理器与 3D-to-2D Shaded SoM 渲染器。"""

    def __init__(self, frozen_cfg: dict[str, Any], calibration: dict[str, Any]) -> None:
        self.vp_cfg = frozen_cfg["vision_partitioning"]
        self.calibration = calibration
        self.target_w, self.target_h = [int(x) for x in self.vp_cfg["resolution"]]
        patch = int(self.vp_cfg.get("patch_unit_px", 28))
        if self.target_w != 336 or self.target_h != 196 or self.target_w % patch != 0 or self.target_h % patch != 0:
            raise ValueError(f"分辨率必须锁死 336x196 且对齐 {patch}px patch，当前: {(self.target_w, self.target_h)}")

        self.allowed_modes = set(self.vp_cfg["allowed_overlay_modes"])
        self.zones_cfg = self.vp_cfg["zones"]
        self.font = _load_bold_font(size=15)

    def _get_crop_box(self, raw_w: int, raw_h: int) -> tuple[int, int, int, int]:
        crop = self.calibration["head_camera_crop_and_zones"].get("crop_xyxy")
        if crop is None:
            return (0, 0, raw_w, raw_h)
        x1, y1, x2, y2 = [int(c) for c in crop]
        x1 = max(0, min(x1, raw_w - 2))
        y1 = max(0, min(y1, raw_h - 2))
        x2 = max(x1 + 2, min(x2, raw_w))
        y2 = max(y1 + 2, min(y2, raw_h))
        return (x1, y1, x2, y2)

    def crop_and_resize(self, head_rgb: np.ndarray) -> tuple[Image.Image, tuple[int, int, int, int]]:
        """裁切 head_camera 黑边与无关背景，双线性缩放到精确 336x196。"""
        arr = np.asarray(head_rgb, dtype=np.uint8)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"head_rgb 必须为 (H, W, 3) RGB uint8，当前: {arr.shape}")
        raw_h, raw_w = arr.shape[:2]
        crop_xyxy = self._get_crop_box(raw_w, raw_h)
        pil_img = Image.fromarray(arr, mode="RGB").crop(crop_xyxy)
        resized = pil_img.resize((self.target_w, self.target_h), resample=Image.Resampling.BILINEAR)
        return resized, crop_xyxy

    def render(
        self,
        head_rgb: np.ndarray,
        overlay_mode: str,
        *,
        intrinsic_cv: np.ndarray | None = None,
        extrinsic_cv: np.ndarray | None = None,
    ) -> Image.Image:
        """按 Playbook 指定的 visual_overlay 模式渲染 336x196 RGB 图像。"""
        if overlay_mode not in self.allowed_modes:
            raise ValueError(f"非法 visual_overlay 模式 '{overlay_mode}'，仅允许: {sorted(self.allowed_modes)}")

        base_img, crop_xyxy = self.crop_and_resize(head_rgb)
        if overlay_mode == "clean_crop_336x196":
            return base_img

        # som_3zone_reachability：使用真实 SAPIEN 内外参将 3D 桌面可达区投影到 336x196
        if intrinsic_cv is None or extrinsic_cv is None:
            raise ValueError("som_3zone_reachability 模式必须提供真实 SAPIEN intrinsic_cv 和 extrinsic_cv")

        table_z = float(self.calibration["table_and_bounds"]["table_z"])
        polys_3d = self.calibration["head_camera_crop_and_zones"]["zone_polygons_3d_xy"]

        pts_a = project_3d_points_to_cropped_2d(
            _polygon_xy_to_world_3d(polys_3d["A_left_arm"], table_z),
            intrinsic_cv,
            extrinsic_cv,
            crop_xyxy,
            (self.target_w, self.target_h),
        )
        pts_b = project_3d_points_to_cropped_2d(
            _polygon_xy_to_world_3d(polys_3d["B_handover_right"], table_z),
            intrinsic_cv,
            extrinsic_cv,
            crop_xyxy,
            (self.target_w, self.target_h),
        )
        pts_c_outer = project_3d_points_to_cropped_2d(
            _polygon_xy_to_world_3d(polys_3d["C_unreachable_outer_ring"], table_z),
            intrinsic_cv,
            extrinsic_cv,
            crop_xyxy,
            (self.target_w, self.target_h),
        )

        mask_a = _rasterize_polygon_mask(self.target_w, self.target_h, pts_a)
        mask_b = _rasterize_polygon_mask(self.target_w, self.target_h, pts_b) & (~mask_a)
        mask_c_raw = _rasterize_polygon_mask(self.target_w, self.target_h, pts_c_outer)
        mask_c = mask_c_raw & (~mask_a) & (~mask_b)

        canvas = np.asarray(base_img, dtype=np.float32)
        zone_masks = {"A": mask_a, "B": mask_b, "C": mask_c}
        zone_polys = {"A": pts_a, "B": pts_b, "C": pts_c_outer}

        # 1. 半透明高对比度着色（避免重叠混色：C、A、B 互斥）
        for letter in ("C", "A", "B"):
            zcfg = self.zones_cfg[letter]
            rgb = np.asarray(zcfg["shade_rgb"], dtype=np.float32).reshape(1, 3)
            alpha = float(zcfg["shade_alpha"])
            m = zone_masks[letter]
            if np.any(m):
                canvas[m] = canvas[m] * (1.0 - alpha) + rgb * alpha

        out_img = Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8), mode="RGB")
        draw = ImageDraw.Draw(out_img)

        # 2. 边界线绘制
        for letter in ("C", "A", "B"):
            zcfg = self.zones_cfg[letter]
            color = tuple(int(c) for c in zcfg["shade_rgb"])
            thickness = int(zcfg.get("border_thickness_px", 2))
            pts = [(float(x), float(y)) for x, y in zone_polys[letter]]
            if len(pts) >= 3:
                pts_closed = pts + [pts[0]]
                draw.line(pts_closed, fill=color, width=thickness)

        # 3. 黑底白字实心角标
        avoid_ab = mask_a | mask_b
        for letter in ("A", "B", "C"):
            ax, ay = _pick_label_anchor(
                zone_masks[letter],
                zone_polys[letter],
                avoid_mask=avoid_ab if letter == "C" else None,
            )
            box_w, box_h = 20, 20
            draw.rectangle([ax, ay, ax + box_w, ay + box_h], fill=(0, 0, 0), outline=(255, 255, 255), width=1)
            bbox = draw.textbbox((0, 0), letter, font=self.font)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            tx = ax + (box_w - tw) / 2.0 - bbox[0]
            ty = ay + (box_h - th) / 2.0 - bbox[1]
            draw.text((tx, ty), letter, fill=(255, 255, 255), font=self.font)

        return out_img

    @staticmethod
    def save_debug_image(img: Image.Image, out_path: str | Path) -> Path:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        img.save(p)
        return p
