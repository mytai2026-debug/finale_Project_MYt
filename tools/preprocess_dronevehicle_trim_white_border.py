#!/usr/bin/env python3
"""Trim white borders from DroneVehicle and remap YOLO labels.

This script keeps the original dataset untouched and writes processed data to
another root directory with the same multimodal layout:
  - images/{train,val,test}
  - image/{train,val,test}
  - labels/{train,val,test}
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

import cv2


def detect_white_margins(
    img,
    white_thr: int = 245,
    line_white_ratio: float = 0.99,
    max_margin_px: int = 200,
) -> Tuple[int, int, int, int]:
    """Detect near-white constant borders in (top, bottom, left, right)."""
    gray = img.mean(axis=2)
    h, w = gray.shape

    top = 0
    while top < min(h, max_margin_px) and (gray[top] >= white_thr).mean() >= line_white_ratio:
        top += 1

    bottom = 0
    while bottom < min(h - top, max_margin_px) and (gray[h - 1 - bottom] >= white_thr).mean() >= line_white_ratio:
        bottom += 1

    left = 0
    while left < min(w, max_margin_px) and (gray[:, left] >= white_thr).mean() >= line_white_ratio:
        left += 1

    right = 0
    while right < min(w - left, max_margin_px) and (gray[:, w - 1 - right] >= white_thr).mean() >= line_white_ratio:
        right += 1

    # Ensure positive output size. If margins too aggressive, drop trimming.
    if top + bottom >= h - 1 or left + right >= w - 1:
        return 0, 0, 0, 0
    return top, bottom, left, right


def yolo_to_xyxy(x: float, y: float, w: float, h: float, iw: int, ih: int) -> Tuple[float, float, float, float]:
    bw = w * iw
    bh = h * ih
    cx = x * iw
    cy = y * ih
    return cx - bw / 2.0, cy - bh / 2.0, cx + bw / 2.0, cy + bh / 2.0


def xyxy_to_yolo(x1: float, y1: float, x2: float, y2: float, iw: int, ih: int) -> Tuple[float, float, float, float]:
    bw = max(0.0, x2 - x1)
    bh = max(0.0, y2 - y1)
    cx = x1 + bw / 2.0
    cy = y1 + bh / 2.0
    return cx / iw, cy / ih, bw / iw, bh / ih


def remap_labels(
    src_label: Path,
    dst_label: Path,
    old_w: int,
    old_h: int,
    left: int,
    top: int,
    new_w: int,
    new_h: int,
) -> Tuple[int, int]:
    kept = 0
    dropped = 0
    rows: List[str] = []
    if src_label.exists():
        for line in src_label.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            cls = parts[0]
            x, y, w, h = map(float, parts[1:])
            x1, y1, x2, y2 = yolo_to_xyxy(x, y, w, h, old_w, old_h)

            # shift to cropped coordinates
            x1 -= left
            x2 -= left
            y1 -= top
            y2 -= top

            # clip to new image
            x1 = max(0.0, min(x1, float(new_w)))
            x2 = max(0.0, min(x2, float(new_w)))
            y1 = max(0.0, min(y1, float(new_h)))
            y2 = max(0.0, min(y2, float(new_h)))
            if x2 <= x1 or y2 <= y1:
                dropped += 1
                continue

            nx, ny, nw, nh = xyxy_to_yolo(x1, y1, x2, y2, new_w, new_h)
            rows.append(f"{cls} {nx:.6f} {ny:.6f} {nw:.6f} {nh:.6f}")
            kept += 1

    dst_label.parent.mkdir(parents=True, exist_ok=True)
    dst_label.write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")
    return kept, dropped


def process_split(
    src_root: Path,
    dst_root: Path,
    split: str,
    white_thr: int,
    line_white_ratio: float,
    max_margin_px: int,
) -> None:
    src_vis = src_root / "images" / split
    src_ir = src_root / "image" / split
    src_lb = src_root / "labels" / split
    dst_vis = dst_root / "images" / split
    dst_ir = dst_root / "image" / split
    dst_lb = dst_root / "labels" / split
    dst_vis.mkdir(parents=True, exist_ok=True)
    dst_ir.mkdir(parents=True, exist_ok=True)
    dst_lb.mkdir(parents=True, exist_ok=True)

    files = sorted(src_vis.glob("*.jpg"))
    if not files:
        raise FileNotFoundError(f"No images under {src_vis}")

    total_kept = 0
    total_dropped = 0
    margins = []
    for idx, vis_path in enumerate(files, start=1):
        name = vis_path.name
        ir_path = src_ir / name
        if not ir_path.exists():
            raise FileNotFoundError(f"Missing IR pair: {ir_path}")

        vis = cv2.imread(str(vis_path), cv2.IMREAD_COLOR)
        ir = cv2.imread(str(ir_path), cv2.IMREAD_COLOR)
        if vis is None or ir is None:
            raise FileNotFoundError(f"Failed to read pair: {vis_path} / {ir_path}")
        if vis.shape[:2] != ir.shape[:2]:
            raise ValueError(f"Shape mismatch: {vis_path} {vis.shape} vs {ir_path} {ir.shape}")

        old_h, old_w = vis.shape[:2]
        top, bottom, left, right = detect_white_margins(
            vis, white_thr=white_thr, line_white_ratio=line_white_ratio, max_margin_px=max_margin_px
        )
        margins.append((top, bottom, left, right))

        y1 = top
        y2 = old_h - bottom
        x1 = left
        x2 = old_w - right
        vis_crop = vis[y1:y2, x1:x2]
        ir_crop = ir[y1:y2, x1:x2]
        new_h, new_w = vis_crop.shape[:2]

        cv2.imwrite(str(dst_vis / name), vis_crop)
        cv2.imwrite(str(dst_ir / name), ir_crop)

        kept, dropped = remap_labels(
            src_label=src_lb / f"{vis_path.stem}.txt",
            dst_label=dst_lb / f"{vis_path.stem}.txt",
            old_w=old_w,
            old_h=old_h,
            left=left,
            top=top,
            new_w=new_w,
            new_h=new_h,
        )
        total_kept += kept
        total_dropped += dropped

        if idx % 1000 == 0 or idx == len(files):
            print(f"[{split}] {idx}/{len(files)} processed")

    avg_t = sum(m[0] for m in margins) / len(margins)
    avg_b = sum(m[1] for m in margins) / len(margins)
    avg_l = sum(m[2] for m in margins) / len(margins)
    avg_r = sum(m[3] for m in margins) / len(margins)
    print(
        f"[{split}] done images={len(files)}, labels_kept={total_kept}, labels_dropped={total_dropped}, "
        f"avg_margin(t,b,l,r)=({avg_t:.2f},{avg_b:.2f},{avg_l:.2f},{avg_r:.2f})"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--src",
        type=Path,
        default=Path("/data/yolo-multimodal_main/dronevehicle"),
        help="Source dronevehicle root",
    )
    parser.add_argument(
        "--dst",
        type=Path,
        default=Path("/data/yolo-multimodal_main/dronevehicle_trimmed"),
        help="Destination root for trimmed dataset",
    )
    parser.add_argument("--white-thr", type=int, default=245)
    parser.add_argument("--line-white-ratio", type=float, default=0.99)
    parser.add_argument("--max-margin-px", type=int, default=200)
    parser.add_argument(
        "--splits",
        type=str,
        default="train,val,test",
        help="Comma-separated splits to process (default: train,val,test).",
    )
    args = parser.parse_args()

    src = args.src.resolve()
    dst = args.dst.resolve()
    if not src.exists():
        raise FileNotFoundError(src)
    dst.mkdir(parents=True, exist_ok=True)

    split_list = [s.strip() for s in args.splits.split(",") if s.strip()]
    if not split_list:
        raise ValueError("No splits in --splits")

    for split in split_list:
        process_split(
            src_root=src,
            dst_root=dst,
            split=split,
            white_thr=args.white_thr,
            line_white_ratio=args.line_white_ratio,
            max_margin_px=args.max_margin_px,
        )
    print(f"trimmed dataset ready at: {dst}")


if __name__ == "__main__":
    main()
