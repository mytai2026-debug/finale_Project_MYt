#!/usr/bin/env python3
"""WT L2 + MSB（exp wt_l2_neck_msb）仅补跑 seed 1 / seed 2 的自动化入口。

前提：seed 0 已由 `run_signal_ablation.py --exp wt_l2_neck_msb` 完成，
      结果在 `runs/train_wt_l2_msb/wt_l2_neck_msb/`（args.yaml 中 seed=0）。

本脚本：
  - 阶段 1：`--seed 1 --tag seed1` → 保存名 `wt_l2_neck_msb_seed1`
  - 阶段 2：`--seed 2 --tag seed2` → 保存名 `wt_l2_neck_msb_seed2`
  超参（epochs/batch/imgsz/data）与 seed 0 主训对齐，便于论文多 seed 叙事（对齐 FRCNN B2）。

  --smoke   各阶段 1 epoch + fraction=0.02，workers=0
  --dry-run 只打印两条命令，不执行

日志：runs/train_wt_l2_msb/automation_seed12.log
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable

EXP = "wt_l2_neck_msb"


def _build_cmd(
    *,
    smoke: bool,
    epochs: int,
    batch: int,
    imgsz: int,
    workers: int,
    project: str,
    seed: int,
    tag: str,
) -> list[str]:
    e = 1 if smoke else epochs
    frac = 0.02 if smoke else 1.0
    w = 0 if smoke else workers
    save_val = [] if smoke else ["--save", "--val"]
    return [
        PY,
        str(ROOT / "tools" / "run_signal_ablation.py"),
        "--exp",
        EXP,
        "--data",
        "data.yaml",
        "--epochs",
        str(e),
        "--imgsz",
        str(imgsz),
        "--batch",
        str(batch),
        "--workers",
        str(w),
        "--project",
        project,
        "--exist-ok",
        "--fraction",
        str(frac),
        "--seed",
        str(seed),
        "--tag",
        tag,
        *save_val,
    ]


def main() -> int:
    ap = argparse.ArgumentParser(description="WT L2 + MSB：seed 1 与 seed 2 串行训练")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="只打印命令")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--imgsz", type=int, default=512)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--project", type=str, default="runs/train_wt_l2_msb")
    args = ap.parse_args()

    os.chdir(ROOT)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "").strip(os.pathsep)

    log_dir = ROOT / args.project
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "automation_seed12.log"

    def log(msg: str) -> None:
        print(msg, flush=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(msg + "\n")

    phases = [
        (1, "seed1", "seed=1 → wt_l2_neck_msb_seed1"),
        (2, "seed2", "seed=2 → wt_l2_neck_msb_seed2"),
    ]

    log(f"[wt_l2_msb_seed12] smoke={args.smoke} dry_run={args.dry_run}")

    for i, (seed, tag, desc) in enumerate(phases, 1):
        cmd = _build_cmd(
            smoke=args.smoke,
            epochs=args.epochs,
            batch=args.batch,
            imgsz=args.imgsz,
            workers=args.workers,
            project=args.project,
            seed=seed,
            tag=tag,
        )
        log(f"[{i}/2] {desc} :: {' '.join(cmd)}")
        if args.dry_run:
            continue
        r = subprocess.run(cmd, cwd=str(ROOT), env=env)
        if r.returncode != 0:
            log(f"[wt_l2_msb_seed12] FAILED phase seed={seed} code={r.returncode}")
            return int(r.returncode or 1)

    if args.dry_run:
        print("(dry-run: no training executed)", flush=True)
        return 0

    log("[wt_l2_msb_seed12] all phases finished OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
