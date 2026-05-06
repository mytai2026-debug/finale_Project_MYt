#!/usr/bin/env python3
"""Neck-MSB（yolo11-rgbir-neck-msb / exp neck_msb）单独训练自动化入口。

  --smoke   1 epoch + fraction=0.02，验证环境与脚本
  默认      100 epoch、batch=8、与 baseline 对齐的常用开关（--save --val）

日志：runs/train_neck_msb/automation.log
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="只打印命令")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--imgsz", type=int, default=512)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--project", type=str, default="runs/train_neck_msb")
    ap.add_argument("--tag", type=str, default="", help="传给 run_signal_ablation 的 --tag")
    args = ap.parse_args()

    os.chdir(ROOT)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "").strip(os.pathsep)

    log_dir = ROOT / args.project
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "automation.log"

    def log(msg: str) -> None:
        print(msg, flush=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(msg + "\n")

    epochs = 1 if args.smoke else args.epochs
    fraction = 0.02 if args.smoke else 1.0
    save_val = [] if args.smoke else ["--save", "--val"]

    cmd = [
        PY,
        str(ROOT / "tools" / "run_signal_ablation.py"),
        "--exp",
        "neck_msb",
        "--data",
        "data.yaml",
        "--epochs",
        str(epochs),
        "--imgsz",
        str(args.imgsz),
        "--batch",
        str(args.batch),
        "--workers",
        str(args.workers),
        "--project",
        args.project,
        "--exist-ok",
        "--fraction",
        str(fraction),
        *save_val,
    ]
    if args.tag:
        cmd.extend(["--tag", args.tag])

    log(f"[neck_msb] smoke={args.smoke} cmd={' '.join(cmd)}")
    if args.dry_run:
        return 0

    r = subprocess.run(cmd, cwd=str(ROOT), env=env)
    if r.returncode != 0:
        log(f"[neck_msb] FAILED code={r.returncode}")
        return int(r.returncode or 1)
    log("[neck_msb] finished OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
