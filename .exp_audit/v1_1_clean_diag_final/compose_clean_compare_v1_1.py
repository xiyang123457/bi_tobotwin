#!/usr/bin/env python3
"""Compose 4-column side-by-side comparison MP4s for demo_clean v1.1 (BaseDP | Static+HardCut | Calib+HardCut | Calib+Inpaint)."""
from __future__ import annotations

import json
from pathlib import Path
import cv2
import imageio.v2 as imageio
import numpy as np

GROUPS = [
    ("BaseDP", "BaseDP"),
    ("StaticHardCut", "Static+HardCut"),
    ("CalibHardCut", "Calib+HardCut"),
    ("CalibInpaint", "Calib+Inpaint"),
]
SUCC_SEEDS_2 = [1003, 1005]
FAIL_SEEDS_9 = [1002, 1006, 1007, 1008, 1010, 1013, 1014, 1015, 1018]


def read_all_frames(path: Path) -> list[np.ndarray]:
    reader = imageio.get_reader(str(path))
    try:
        return [np.asarray(fr, dtype=np.uint8) for fr in reader]
    finally:
        reader.close()


def mark_ended(frame: np.ndarray, ok: bool) -> np.ndarray:
    img = frame.copy()
    h, w = img.shape[:2]
    tag = "[ENDED OK]" if ok else "[ENDED FAIL]"
    color = (80, 255, 100) if ok else (255, 85, 85)
    (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
    x0 = max(4, w - tw - 10)
    y0 = max(th + 8, h - 8)
    overlay = img.copy()
    cv2.rectangle(overlay, (x0 - 4, y0 - th - 4), (w - 2, h - 2), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.60, img, 0.40, 0, img)
    cv2.putText(img, tag, (x0, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    return img


def main() -> int:
    root = Path("/mnt/sda/students/yangxi/outputs/clean_diag_v1_1")
    records_by_tag: dict[str, dict[int, dict]] = {}
    for tag, _ in GROUPS:
        jp = root / "raw" / tag / "episodes.jsonl"
        by_seed: dict[int, dict] = {}
        for line in jp.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            by_seed[int(r["seed"])] = r
        records_by_tag[tag] = by_seed

    rescued_fail = [
        s for s in FAIL_SEEDS_9
        if any(records_by_tag[tag][s]["success"] for tag, _ in GROUPS[1:])
    ]
    unrescued_top4 = [s for s in FAIL_SEEDS_9 if s not in rescued_fail][:4]
    target_seeds = SUCC_SEEDS_2 + rescued_fail + unrescued_top4
    print(
        f"COMPARE_SELECTION: succ2={SUCC_SEEDS_2}, rescued_fail={rescued_fail}, "
        f"unrescued_top4={unrescued_top4}, total={len(target_seeds)}",
        flush=True,
    )

    comp_dir = root / "compare"
    comp_dir.mkdir(parents=True, exist_ok=True)
    for seed in target_seeds:
        vid_frames = []
        end_frames = []
        for tag, _ in GROUPS:
            vp = root / "raw" / tag / f"{tag}_clean_seed{seed}.mp4"
            frs = read_all_frames(vp)
            ok = bool(records_by_tag[tag][seed]["success"])
            vid_frames.append(frs)
            end_frames.append(mark_ended(frs[-1], ok))

        max_len = max(len(frs) for frs in vid_frames)
        any_rec_ok = any(records_by_tag[tag][seed]["success"] for tag, _ in GROUPS[1:])
        kind = "baseOK" if seed in SUCC_SEEDS_2 else ("RESCUED" if any_rec_ok else "fail")
        out_p = comp_dir / f"compare_clean_v1_1_{kind}_seed{seed}_BaseDP_Static_CalibHC_CalibInp.mp4"

        with imageio.get_writer(
            str(out_p),
            fps=20,
            codec="libx264",
            pixelformat="yuv420p",
            macro_block_size=1,
            output_params=["-movflags", "+faststart"],
        ) as writer:
            h = vid_frames[0][0].shape[0]
            sep = np.full((h, 4, 3), 240, dtype=np.uint8)
            for idx in range(max_len):
                cols = []
                for g_i in range(len(GROUPS)):
                    frs = vid_frames[g_i]
                    cols.append(frs[idx] if idx < len(frs) else end_frames[g_i])
                row = np.concatenate([cols[0], sep, cols[1], sep, cols[2], sep, cols[3]], axis=1)
                writer.append_data(row)
        lens = tuple(len(frs) for frs in vid_frames)
        print(f"[COMPARE_OK] seed={seed} ({kind}) lens={lens} max={max_len} -> {out_p.name}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
