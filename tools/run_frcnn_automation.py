#!/usr/bin/env python3
"""Faster R-CNN 自动化训练套件（与 YOLO baseline 对齐的一次主训练 + B1/B2/B3）。

约定：
  - 主结果目录：runs/baseline_frcnn/baseline（seed=0，COCO 预训练检测权重，batch=8）
  - B1：无 COCO 预训练整模（--no-pretrained-detection）→ baseline_no_coco_det
  - B2：多 seed → baseline_seed1、baseline_seed2
  - B3：每轮验证（--val-each-epoch）→ 默认 **全部 4 套** 均开启（可用 --val-each-main-only 仅主训练）

用法：
  PYTHONPATH=/path/to/yolo-multimodal_main python3 tools/run_frcnn_automation.py --smoke
  PYTHONPATH=... python3 tools/run_frcnn_automation.py --dry-run
  PYTHONPATH=... python3 tools/run_frcnn_automation.py
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable


def _build_cmd(
    *,
    epochs: int,
    batch: int,
    fraction: float,
    name: str,
    seed: int,
    no_pretrained: bool,
    val_each_epoch: bool,
    workers: int,
    device: str,
    exist_ok: bool,
) -> List[str]:
    cmd: List[str] = [
        PY,
        "-m",
        "faster_rcnn_multimodal.train",
        "--data",
        "data.yaml",
        "--epochs",
        str(epochs),
        "--batch",
        str(batch),
        "--imgsz",
        "512",
        "--workers",
        str(workers),
        "--project",
        "runs/baseline_frcnn",
        "--name",
        name,
        "--seed",
        str(seed),
        "--fraction",
        str(fraction),
    ]
    if device:
        cmd.extend(["--device", device])
    if exist_ok:
        cmd.append("--exist-ok")
    if no_pretrained:
        cmd.append("--no-pretrained-detection")
    if val_each_epoch:
        cmd.append("--val-each-epoch")
    return cmd


def _phases(*, full: bool, val_each_main_only: bool) -> List[Dict[str, Any]]:
    """B3：full 且非 smoke 时开启每轮验证；若 val_each_main_only 则仅主 baseline。"""
    ve_all = bool(full) and not val_each_main_only
    ve_main = bool(full) and val_each_main_only

    def _ve(phase_id: str) -> bool:
        if not full:
            return False
        if ve_all:
            return True
        if ve_main:
            return phase_id == "main"
        return False

    return [
        {
            "id": "main",
            "name": "baseline",
            "seed": 0,
            "no_pretrained": False,
            "val_each_epoch": _ve("main"),
            "desc": "主训练 runs/baseline_frcnn/baseline",
        },
        {
            "id": "b2_seed1",
            "name": "baseline_seed1",
            "seed": 1,
            "no_pretrained": False,
            "val_each_epoch": _ve("b2_seed1"),
            "desc": "B2：seed=1",
        },
        {
            "id": "b2_seed2",
            "name": "baseline_seed2",
            "seed": 2,
            "no_pretrained": False,
            "val_each_epoch": _ve("b2_seed2"),
            "desc": "B2：seed=2",
        },
        {
            "id": "b1",
            "name": "baseline_no_coco_det",
            "seed": 0,
            "no_pretrained": True,
            "val_each_epoch": _ve("b1"),
            "desc": "B1：--no-pretrained-detection（整模随机初始化）",
        },
    ]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="1 epoch、fraction=0.02，验证 4 阶段串联")
    ap.add_argument("--dry-run", action="store_true", help="只打印命令不执行")
    ap.add_argument("--epochs", type=int, default=100, help="非 smoke 时的 epoch 数")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", type=str, default="", help="留空则 train 模块自动选 cuda/cpu")
    ap.add_argument(
        "--val-each-main-only",
        action="store_true",
        help="B3 仅作用于主目录 baseline；默认 B3 作用于全部 4 套训练",
    )
    args = ap.parse_args()

    os.chdir(ROOT)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "").strip(":")

    full = not args.smoke
    epochs = 1 if args.smoke else args.epochs
    fraction = 0.02 if args.smoke else 1.0
    phases = _phases(full=full, val_each_main_only=args.val_each_main_only)

    log_path = ROOT / "runs" / "baseline_frcnn" / "automation.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(msg: str) -> None:
        line = msg.rstrip()
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    log(
        f"[automation] smoke={args.smoke} epochs={epochs} fraction={fraction} batch={args.batch} "
        f"val_each_main_only={args.val_each_main_only}"
    )

    for i, ph in enumerate(phases, 1):
        cmd = _build_cmd(
            epochs=epochs,
            batch=args.batch,
            fraction=fraction,
            name=ph["name"],
            seed=int(ph["seed"]),
            no_pretrained=bool(ph["no_pretrained"]),
            val_each_epoch=bool(ph["val_each_epoch"]),
            workers=args.workers,
            device=args.device,
            exist_ok=True,
        )
        log(f"[{i}/{len(phases)}] {ph['desc']} :: {' '.join(cmd)}")
        if args.dry_run:
            continue
        r = subprocess.run(cmd, cwd=str(ROOT), env=env)
        if r.returncode != 0:
            log(f"[automation] FAILED phase={ph['id']} code={r.returncode}")
            return int(r.returncode or 1)

    if args.dry_run:
        print("(dry-run: no training executed)")
        return 0

    log("[automation] all phases finished OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
