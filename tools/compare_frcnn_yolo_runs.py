#!/usr/bin/env python3
"""读取 YOLO 与 Faster R-CNN 的 results.csv 最后一行，输出对比表（终端 + 可选 Markdown）。"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List


def _read_last_row(csv_path: Path) -> Dict[str, str]:
    with open(csv_path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"Empty CSV: {csv_path}")
    return rows[-1]


def _fmt_row(tag: str, row: Dict[str, str]) -> str:
    return (
        f"{tag}: P={row.get('metrics/precision(B)', '?')} R={row.get('metrics/recall(B)', '?')} "
        f"mAP50={row.get('metrics/mAP50(B)', '?')} mAP50-95={row.get('metrics/mAP50-95(B)', '?')} "
        f"train_box={row.get('train/box_loss', '?')} train_cls={row.get('train/cls_loss', '?')}"
    )


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--yolo-csv", type=str, default="runs/baseline/baseline/results.csv")
    p.add_argument("--frcnn-csv", type=str, default="runs/baseline_frcnn/frcnn_rgbir/results.csv")
    p.add_argument("--out-md", type=str, default="", help="若指定则写入对比 Markdown")
    args = p.parse_args()

    yp = Path(args.yolo_csv)
    fp = Path(args.frcnn_csv)
    if not yp.is_file():
        print(f"Missing YOLO csv: {yp}")
        return 1
    if not fp.is_file():
        print(f"Missing FRCNN csv: {fp}")
        return 1

    y = _read_last_row(yp)
    f = _read_last_row(fp)
    print("=== 最后一轮（或最后一行）指标对比 ===")
    print(_fmt_row("YOLO   ", y))
    print(_fmt_row("FRCNN  ", f))

    lines: List[str] = [
        "# YOLO vs Faster R-CNN（results.csv 对齐列）",
        "",
        "| 指标 | YOLO | Faster R-CNN |",
        "|------|------|--------------|",
        f"| metrics/precision(B) | {y.get('metrics/precision(B)', '')} | {f.get('metrics/precision(B)', '')} |",
        f"| metrics/recall(B) | {y.get('metrics/recall(B)', '')} | {f.get('metrics/recall(B)', '')} |",
        f"| metrics/mAP50(B) | {y.get('metrics/mAP50(B)', '')} | {f.get('metrics/mAP50(B)', '')} |",
        f"| metrics/mAP50-95(B) | {y.get('metrics/mAP50-95(B)', '')} | {f.get('metrics/mAP50-95(B)', '')} |",
        "",
        f"- YOLO CSV: `{yp.as_posix()}`",
        f"- FRCNN CSV: `{fp.as_posix()}`",
        "",
        "说明：FRCNN 的 train/cls_loss、train/box_loss 为 RPN+RoI 分类与回归项之和；train/dfl_loss 恒为 0。",
        "",
    ]
    text = "\n".join(lines)
    if args.out_md:
        Path(args.out_md).write_text(text, encoding="utf-8")
        print(f"Wrote {args.out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
