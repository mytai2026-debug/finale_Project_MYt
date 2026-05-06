#!/usr/bin/env python3
"""仅针对 Faster R-CNN `baseline_seed2` 的 100 epoch 全量训练入口。

策略说明（与 `tools/run_frcnn_automation.py` 全量阶段中 B2 seed=2 一致）：
  - 目录：`runs/baseline_frcnn/baseline_seed2`
  - 数据：`data.yaml`，`fraction=1.0`
  - 模型：6ch ResNet50-FPN，**COCO 预训练检测头**（与主 baseline / seed1 相同，不设 `--no-pretrained-detection`）
  - 超参：`epochs=100`，`batch=8`，`imgsz=512`，`workers=2`，`seed=2`
  - 验证：开启 `--val-each-epoch`（与自动化全量四阶段默认一致）

重要：
  - 当前 `faster_rcnn_multimodal.train` **不支持**从 `last.pth` 断点续跑；此前 seed2 若只跑到约 80 epoch，
    本脚本执行的是 **从头完整 100 epoch**。每次启动会 **重写** `results.csv` 表头后再逐轮追加；
    `train.log` 为 **追加** 写入。若需保留旧曲线，请先自行备份 `runs/baseline_frcnn/baseline_seed2`。

用法：
  cd /root/yolo-multimodal_main
  PYTHONPATH=. python3 tools/run_frcnn_seed2_full100.py --dry-run   # 只打印命令
  PYTHONPATH=. python3 tools/run_frcnn_seed2_full100.py --smoke    # 1 epoch + 2% 数据烟测
  PYTHONPATH=. python3 tools/run_frcnn_seed2_full100.py             # 正式 100 epoch
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable


def _build_cmd(
    *,
    smoke: bool,
    workers: int,
    device: str,
) -> list[str]:
    epochs = 1 if smoke else 100
    fraction = 0.02 if smoke else 1.0
    w = 0 if smoke else workers
    cmd: list[str] = [
        PY,
        "-m",
        "faster_rcnn_multimodal.train",
        "--data",
        "data.yaml",
        "--epochs",
        str(epochs),
        "--batch",
        "8",
        "--imgsz",
        "512",
        "--workers",
        str(w),
        "--project",
        "runs/baseline_frcnn",
        "--name",
        "baseline_seed2",
        "--seed",
        "2",
        "--fraction",
        str(fraction),
        "--exist-ok",
        "--val-each-epoch",
    ]
    if device:
        cmd.extend(["--device", device])
    return cmd


def main() -> int:
    ap = argparse.ArgumentParser(description="FRCNN baseline_seed2 专用 100 epoch（或烟测）")
    ap.add_argument("--smoke", action="store_true", help="1 epoch、fraction=0.02、workers=0")
    ap.add_argument("--dry-run", action="store_true", help="只打印命令，不执行")
    ap.add_argument("--workers", type=int, default=2, help="非 smoke 时 DataLoader workers")
    ap.add_argument("--device", type=str, default="", help="留空则 train 内默认 cuda（若可用）")
    args = ap.parse_args()

    os.chdir(ROOT)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "").strip(os.pathsep)

    cmd = _build_cmd(smoke=args.smoke, workers=args.workers, device=args.device)
    print("[seed2_full100] " + " ".join(cmd), flush=True)
    if args.dry_run:
        return 0
    r = subprocess.run(cmd, cwd=str(ROOT), env=env)
    return int(r.returncode or 0)


if __name__ == "__main__":
    raise SystemExit(main())
