#!/usr/bin/env python3
"""Faster R-CNN 自动化训练套件（与 YOLO baseline 对齐的一次主训练 + B1/B2/B3）。

约定：
  - 主结果目录：runs/baseline_frcnn/baseline（seed=0，COCO 预训练检测权重，batch=8）
  - B1：无 COCO 预训练整模（--no-pretrained-detection）→ baseline_no_coco_det
  - B2：多 seed → baseline_seed1、baseline_seed2
  - B3：每轮验证（--val-each-epoch）→ 默认 **全部 4 套** 均开启（可用 --val-each-main-only 仅主训练）
  - 可选 --with-dual-deform：在以上阶段之后追加 **双支路+Deform+C3k2_WT_L2** FRCNN（与 c3k2_wt_l2 yaml 一致），
    **epochs / batch / imgsz / workers / data / fraction（含 smoke）/ seed=0 / val-each 策略与主 baseline 相同**；
    仅 arch 与 yolo-yaml 不同。可用 --wait-min-free-vram-mib 在每阶段前排队等显存。

用法：
  PYTHONPATH=/path/to/yolo-multimodal_main python3 tools/run_frcnn_automation.py --smoke
  PYTHONPATH=... python3 tools/run_frcnn_automation.py --dry-run
  PYTHONPATH=... python3 tools/run_frcnn_automation.py
  PYTHONPATH=... python3 tools/run_frcnn_automation.py --with-dual-deform --wait-min-free-vram-mib 12000
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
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
    arch: str = "resnet50_6ch",
    yolo_yaml: str | None = None,
    project: str = "runs/baseline_frcnn",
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
        project,
        "--name",
        name,
        "--seed",
        str(seed),
        "--fraction",
        str(fraction),
        "--arch",
        arch,
    ]
    if yolo_yaml:
        cmd.extend(["--yolo-yaml", yolo_yaml])
    if device:
        cmd.extend(["--device", device])
    if exist_ok:
        cmd.append("--exist-ok")
    if no_pretrained and arch == "resnet50_6ch":
        cmd.append("--no-pretrained-detection")
    if val_each_epoch:
        cmd.append("--val-each-epoch")
    return cmd


def _wait_min_free_vram(min_free_mib: int, poll_sec: int, log) -> None:
    """nvidia-smi 轮询空闲显存；min_free_mib<=0 则跳过。"""
    if min_free_mib <= 0:
        return
    while True:
        try:
            r = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            line = (r.stdout or "").strip().splitlines()
            free_mib = int(line[0].strip()) if line else 0
        except (ValueError, IndexError, subprocess.TimeoutExpired, OSError) as e:
            log(f"[automation] VRAM wait skipped (nvidia-smi): {e}")
            return
        if free_mib >= min_free_mib:
            log(f"[automation] VRAM ok: free={free_mib} MiB >= {min_free_mib} MiB")
            return
        log(f"[automation] VRAM wait: free={free_mib} MiB < {min_free_mib} MiB, sleep {poll_sec}s")
        time.sleep(poll_sec)


def _phases(*, full: bool, val_each_main_only: bool, with_dual_deform: bool) -> List[Dict[str, Any]]:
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

    phases: List[Dict[str, Any]] = [
        {
            "id": "main",
            "name": "baseline",
            "seed": 0,
            "no_pretrained": False,
            "val_each_epoch": _ve("main"),
            "desc": "主训练 runs/baseline_frcnn/baseline",
            "arch": "resnet50_6ch",
            "yolo_yaml": None,
            "project": "runs/baseline_frcnn",
        },
        {
            "id": "b2_seed1",
            "name": "baseline_seed1",
            "seed": 1,
            "no_pretrained": False,
            "val_each_epoch": _ve("b2_seed1"),
            "desc": "B2：seed=1",
            "arch": "resnet50_6ch",
            "yolo_yaml": None,
            "project": "runs/baseline_frcnn",
        },
        {
            "id": "b2_seed2",
            "name": "baseline_seed2",
            "seed": 2,
            "no_pretrained": False,
            "val_each_epoch": _ve("b2_seed2"),
            "desc": "B2：seed=2",
            "arch": "resnet50_6ch",
            "yolo_yaml": None,
            "project": "runs/baseline_frcnn",
        },
        {
            "id": "b1",
            "name": "baseline_no_coco_det",
            "seed": 0,
            "no_pretrained": True,
            "val_each_epoch": _ve("b1"),
            "desc": "B1：--no-pretrained-detection（整模随机初始化）",
            "arch": "resnet50_6ch",
            "yolo_yaml": None,
            "project": "runs/baseline_frcnn",
        },
    ]
    if with_dual_deform:
        yl = str(ROOT / "improve_multimodal/yolo11/ablation/yolo11-rgbir-c3k2-wt-l2.yaml")
        phases.append(
            {
                "id": "dual_main",
                "name": "dual_deform_c3k2_wt_l2_s0",
                "seed": 0,
                "no_pretrained": False,
                "val_each_epoch": _ve("main"),
                "desc": "双支路+Deform+C3k2_WT_L2 FRCNN（与主 baseline 相同 epoch/batch/imgsz/workers/fraction/seed0 及 val-each 策略）",
                "arch": "dual_deform_c3k2_wt_l2",
                "yolo_yaml": yl,
                "project": "runs/baseline_frcnn",
            }
        )
    return phases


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
    ap.add_argument(
        "--with-dual-deform",
        action="store_true",
        help="在 4 阶段之后追加 dual_deform_c3k2_wt_l2（参数与主 baseline 一致，见模块文档）",
    )
    ap.add_argument(
        "--wait-min-free-vram-mib",
        type=int,
        default=0,
        help=">0 时每个阶段训练前等待 GPU 空闲显存不低于该值（MiB）；0 表示不等待",
    )
    ap.add_argument(
        "--vram-wait-poll-sec",
        type=int,
        default=60,
        help="与 --wait-min-free-vram-mib 配合的轮询间隔（秒）",
    )
    args = ap.parse_args()

    os.chdir(ROOT)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "").strip(":")

    full = not args.smoke
    epochs = 1 if args.smoke else args.epochs
    fraction = 0.02 if args.smoke else 1.0
    phases = _phases(
        full=full,
        val_each_main_only=args.val_each_main_only,
        with_dual_deform=bool(args.with_dual_deform),
    )

    log_path = ROOT / "runs" / "baseline_frcnn" / "automation.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(msg: str) -> None:
        line = msg.rstrip()
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    log(
        f"[automation] smoke={args.smoke} epochs={epochs} fraction={fraction} batch={args.batch} "
        f"val_each_main_only={args.val_each_main_only} with_dual_deform={args.with_dual_deform} "
        f"wait_min_free_vram_mib={args.wait_min_free_vram_mib}"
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
            arch=str(ph.get("arch", "resnet50_6ch")),
            yolo_yaml=ph.get("yolo_yaml"),
            project=str(ph.get("project", "runs/baseline_frcnn")),
        )
        log(f"[{i}/{len(phases)}] {ph['desc']} :: {' '.join(cmd)}")
        if args.dry_run:
            continue
        _wait_min_free_vram(int(args.wait_min_free_vram_mib), int(args.vram_wait_poll_sec), log)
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
