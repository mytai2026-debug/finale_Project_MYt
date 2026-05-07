#!/usr/bin/env python3
"""dual_deform_c3k2_wt_l2：排队等 GPU 空档后串行跑 seed 0 → 1 → 2（对齐 baseline B2 多 seed 叙事）。

默认行为（替代原 bash wait_peer）：
  1) 可选 ``--wait-peer``：轮询直至 **baseline_seed2（FRCNN）** 或 **wt_l2_neck_msb（run_signal_ablation）**
     任一类进程不再存在（与原先「任一训练结束再开 dual」一致），再开始 **s0（seed=0）**。
  2) s0 跑完后在同一进程内顺序启动 **s1、** **s2**（各 100 epoch 全量，参数一致）。
  3) 每阶段训练前可选 ``--wait-min-free-vram-mib`` 轮询空闲显存。

目录名：
  - ``dual_deform_c3k2_wt_l2_s0`` / ``_s1`` / ``_s2``（与 ``--seed`` 对应）。

日志：``runs/baseline_frcnn/dual_deform_seed012_queue.log``

用法示例：
  cd /path/to/yolo-multimodal_main
  PYTHONPATH=. python3 tools/run_dual_deform_seed012_queue.py --dry-run
  nohup env PYTHONPATH=. python3 tools/run_dual_deform_seed012_queue.py --wait-peer >> runs/baseline_frcnn/dual_deform_seed012_nohup.log 2>&1 &
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
YOLO_YAML = "improve_multimodal/yolo11/ablation/yolo11-rgbir-c3k2-wt-l2.yaml"
LOG_REL = Path("runs/baseline_frcnn/dual_deform_seed012_queue.log")


def _python() -> str:
    p = Path("/opt/py38/bin/python3")
    return str(p) if p.is_file() else sys.executable


def _pgrep_count(pattern: str) -> int:
    try:
        r = subprocess.run(
            ["pgrep", "-cf", pattern],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        out = (r.stdout or "").strip()
        if not out:
            return 0
        return int(out)
    except (ValueError, subprocess.TimeoutExpired, OSError):
        return 0


def _wait_peer(*, poll_sec: int, log) -> None:
    log(f"[dual012] wait-peer: 直到 baseline_seed2 或 wt_l2_neck_msb 无进程后再启动 s0（每 {poll_sec}s 轮询）")
    while True:
        b = _pgrep_count("faster_rcnn_multimodal.train.*baseline_seed2")
        y = _pgrep_count("run_signal_ablation.py --exp wt_l2_neck_msb")
        if b == 0 or y == 0:
            log(f"[dual012] wait-peer done: baseline_matches={b} yolo_matches={y}")
            return
        log(f"[dual012] wait-peer: baseline={b} yolo={y} sleep {poll_sec}s")
        time.sleep(poll_sec)


def _wait_min_free_vram(min_free_mib: int, poll_sec: int, log) -> None:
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
            log(f"[dual012] VRAM wait skipped: {e}")
            return
        if free_mib >= min_free_mib:
            log(f"[dual012] VRAM ok: free={free_mib} MiB >= {min_free_mib} MiB")
            return
        log(f"[dual012] VRAM wait: free={free_mib} MiB < {min_free_mib} MiB, sleep {poll_sec}s")
        time.sleep(poll_sec)


def _build_cmd(
    *,
    smoke: bool,
    epochs: int,
    batch: int,
    imgsz: int,
    workers: int,
    device: str,
    seed: int,
    name: str,
) -> list[str]:
    e = 1 if smoke else epochs
    frac = 0.02 if smoke else 1.0
    cmd: list[str] = [
        _python(),
        "-m",
        "faster_rcnn_multimodal.train",
        "--arch",
        "dual_deform_c3k2_wt_l2",
        "--yolo-yaml",
        YOLO_YAML,
        "--data",
        "data.yaml",
        "--epochs",
        str(e),
        "--batch",
        str(batch),
        "--imgsz",
        str(imgsz),
        "--workers",
        str(workers),
        "--seed",
        str(seed),
        "--project",
        "runs/baseline_frcnn",
        "--name",
        name,
        "--fraction",
        str(frac),
        "--exist-ok",
        "--val-each-epoch",
    ]
    if device:
        cmd.extend(["--device", device])
    return cmd


def main() -> int:
    ap = argparse.ArgumentParser(description="dual_deform：wait-peer + s0→s1→s2 串行")
    ap.add_argument(
        "--wait-peer",
        action="store_true",
        help="启动 s0 前等待 baseline_seed2 或 wt_l2_neck_msb 进程消失其一",
    )
    ap.add_argument("--peer-poll-sec", type=int, default=60)
    ap.add_argument("--wait-min-free-vram-mib", type=int, default=0)
    ap.add_argument("--vram-poll-sec", type=int, default=60)
    ap.add_argument("--smoke", action="store_true", help="各阶段 1 epoch + fraction=0.02")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--imgsz", type=int, default=512)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", type=str, default="", help="留空则 train 默认 cuda/cpu")
    args = ap.parse_args()

    os.chdir(ROOT)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "").strip(os.pathsep)

    log_path = ROOT / LOG_REL
    log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(msg: str) -> None:
        line = msg.rstrip()
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    log(
        f"[dual012] start smoke={args.smoke} dry_run={args.dry_run} wait_peer={args.wait_peer} "
        f"vram_mib={args.wait_min_free_vram_mib}"
    )

    if args.wait_peer:
        if args.dry_run:
            log("[dual012] dry-run: would wait-peer then run 3 phases")
        else:
            _wait_peer(poll_sec=int(args.peer_poll_sec), log=log)

    phases = [
        (0, "dual_deform_c3k2_wt_l2_s0", "seed=0"),
        (1, "dual_deform_c3k2_wt_l2_s1", "seed=1"),
        (2, "dual_deform_c3k2_wt_l2_s2", "seed=2"),
    ]

    for i, (seed, name, desc) in enumerate(phases, 1):
        cmd = _build_cmd(
            smoke=args.smoke,
            epochs=args.epochs,
            batch=args.batch,
            imgsz=args.imgsz,
            workers=args.workers,
            device=args.device,
            seed=seed,
            name=name,
        )
        log(f"[{i}/3] {name} ({desc}) :: {' '.join(cmd)}")
        if args.dry_run:
            continue
        _wait_min_free_vram(int(args.wait_min_free_vram_mib), int(args.vram_poll_sec), log)
        r = subprocess.run(cmd, cwd=str(ROOT), env=env)
        if r.returncode != 0:
            log(f"[dual012] FAILED phase={name} code={r.returncode}")
            return int(r.returncode or 1)

    if args.dry_run:
        print("(dry-run: no training executed)", flush=True)
        return 0

    log("[dual012] all phases finished OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
