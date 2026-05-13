#!/usr/bin/env python3
"""DroneVehicle Faster R-CNN：4 任务（每任务 冒烟→正式），数据集 ``data_dronevehicle.yaml``。

与 YOLO DroneVehicle 编排 **独立**：不写 ``manifest.json``；默认若主 YOLO 编排仍在跑则退出（``--force-start`` 跳过）。

任务顺序（理解 B）：
  1. baseline（seed0，COCO det 预训练）
  2. baseline_no_coco_det（seed0）
  3. baseline_seed1
  4. baseline_seed2

``--dual-gpu``：可见 GPU≥2 时，冒烟/正式均按 **每波 2 个任务** 并行（分别绑定 ``CUDA_VISIBLE_DEVICES=0`` 与 ``1``）；参数字段不变。
仅 1 张 GPU 时自动回退串行。

监控：写入 ``runs/DroneVehicle/automation/frcnn_monitor_tasks.json``；日志 ``frcnn_orchestration.log``。
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, TextIO, Tuple

ROOT = Path(__file__).resolve().parent.parent
RUNS_DV = ROOT / "runs" / "DroneVehicle"
AUTO = RUNS_DV / "automation"
FINISHED_FULL = AUTO / "finished_full"
MONITOR_JSON = AUTO / "frcnn_monitor_tasks.json"
LOG_FILE = AUTO / "frcnn_orchestration.log"

PY = sys.executable

DATA_YAML = "data_dronevehicle.yaml"
PROJECT_FULL = "runs/DroneVehicle/baseline_frcnn"
PROJECT_SMOKE = "runs/DroneVehicle/smoke/baseline_frcnn"

SMOKE_EPOCHS = 1
SMOKE_FRAC = 0.02
FULL_EPOCHS = 100
PATIENCE = 30
BATCH = 8
WORKERS = 2
IMGSZ = 512


FRCNN_QUEUE: List[Dict[str, Any]] = [
    {
        "task_id": "frcnn_dv__baseline",
        "kind": "frcnn",
        "source_rel": "baseline_frcnn/baseline",
        "project": PROJECT_FULL,
        "name": "baseline",
        "seed": 0,
        "no_pretrained": False,
        "target_epochs": FULL_EPOCHS,
        "early_stop_patience": PATIENCE,
    },
    {
        "task_id": "frcnn_dv__baseline_no_coco_det",
        "kind": "frcnn",
        "source_rel": "baseline_frcnn/baseline_no_coco_det",
        "project": PROJECT_FULL,
        "name": "baseline_no_coco_det",
        "seed": 0,
        "no_pretrained": True,
        "target_epochs": FULL_EPOCHS,
        "early_stop_patience": PATIENCE,
    },
    {
        "task_id": "frcnn_dv__baseline_seed1",
        "kind": "frcnn",
        "source_rel": "baseline_frcnn/baseline_seed1",
        "project": PROJECT_FULL,
        "name": "baseline_seed1",
        "seed": 1,
        "no_pretrained": False,
        "target_epochs": FULL_EPOCHS,
        "early_stop_patience": PATIENCE,
    },
    {
        "task_id": "frcnn_dv__baseline_seed2",
        "kind": "frcnn",
        "source_rel": "baseline_frcnn/baseline_seed2",
        "project": PROJECT_FULL,
        "name": "baseline_seed2",
        "seed": 2,
        "no_pretrained": False,
        "target_epochs": FULL_EPOCHS,
        "early_stop_patience": PATIENCE,
    },
]


def log(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    AUTO.mkdir(parents=True, exist_ok=True)
    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def _pgrep_lines(pattern: str) -> List[str]:
    try:
        out = subprocess.run(
            ["pgrep", "-af", pattern],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
    except OSError:
        return []
    if not out:
        return []
    return [x for x in out.splitlines() if x.strip()]


def _cuda_device_count() -> int:
    try:
        import torch

        return int(torch.cuda.device_count())
    except Exception:
        return 0


def yolo_main_orchestrator_running() -> bool:
    for line in _pgrep_lines("run_dronevehicle_full100_automation.py"):
        if "--verify-all-batch" in line:
            continue
        if "--run-task" in line:
            continue
        return True
    return False


def write_monitor_json() -> None:
    AUTO.mkdir(parents=True, exist_ok=True)
    MONITOR_JSON.write_text(json.dumps(FRCNN_QUEUE, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"[meta] wrote {MONITOR_JSON}")


def finished_marker(task_id: str) -> Path:
    return FINISHED_FULL / f"{task_id}.done"


def touch_finished(task_id: str) -> None:
    FINISHED_FULL.mkdir(parents=True, exist_ok=True)
    finished_marker(task_id).touch()


def is_full_done(task_id: str) -> bool:
    return finished_marker(task_id).exists()


def build_train_cmd(
    *,
    project: str,
    name: str,
    seed: int,
    epochs: int,
    fraction: float,
    no_pretrained: bool,
    patience: int,
) -> List[str]:
    cmd: List[str] = [
        PY,
        "-m",
        "faster_rcnn_multimodal.train",
        "--data",
        DATA_YAML,
        "--epochs",
        str(epochs),
        "--batch",
        str(BATCH),
        "--imgsz",
        str(IMGSZ),
        "--workers",
        str(WORKERS),
        "--project",
        project,
        "--name",
        name,
        "--seed",
        str(seed),
        "--fraction",
        str(fraction),
        "--patience",
        str(patience),
        "--exist-ok",
        "--arch",
        "resnet50_6ch",
    ]
    if no_pretrained:
        cmd.append("--no-pretrained-detection")
    return cmd


def _train_env(cuda_visible: Optional[str]) -> Dict[str, str]:
    prev_pp = os.environ.get("PYTHONPATH", "").strip()
    env = {
        **os.environ,
        "PYTHONPATH": str(ROOT) if not prev_pp else str(ROOT) + os.pathsep + prev_pp,
    }
    if cuda_visible is not None:
        env["CUDA_VISIBLE_DEVICES"] = cuda_visible
    return env


def run_cmd(
    cmd: List[str],
    tee_log: Path,
    dry_run: bool,
    cuda_visible: Optional[str] = None,
) -> int:
    suffix = f" CUDA_VISIBLE_DEVICES={cuda_visible}" if cuda_visible is not None else ""
    log(f"[cmd]{suffix} {' '.join(cmd)}")
    log(f"[cmd] log -> {tee_log}")
    if dry_run:
        return 0
    tee_log.parent.mkdir(parents=True, exist_ok=True)
    env = _train_env(cuda_visible)
    with tee_log.open("w", encoding="utf-8") as tf:
        p = subprocess.run(cmd, cwd=str(ROOT), stdout=tf, stderr=subprocess.STDOUT, env=env)
    return int(p.returncode)


def run_cmd_wave(
    jobs: List[Tuple[List[str], Path, str]],
    *,
    dual_gpu: bool,
    dry_run: bool,
    wave_tag: str,
) -> int:
    """jobs: (cmd, log_path, task_id)。dual_gpu 且 GPU≥2 时每波最多并行 len(jobs) 个（≤2），否则串行。"""
    ng = _cuda_device_count()
    use_parallel = dual_gpu and ng >= 2 and len(jobs) > 1
    if dual_gpu and ng < 2:
        log(f"[{wave_tag}] --dual-gpu 但可见 GPU={ng}，本波串行")

    if not use_parallel:
        for cmd, tee_log, tid in jobs:
            rc = run_cmd(cmd, tee_log, dry_run, cuda_visible=None)
            if rc != 0:
                log(f"[{wave_tag}] FAILED {tid} rc={rc}")
                return rc
        return 0

    log(f"[{wave_tag}] dual-GPU wave: {', '.join(tid for _, _, tid in jobs)}")
    if dry_run:
        return 0

    handles: List[Tuple[subprocess.Popen, str, Optional[TextIO]]] = []
    for slot, (cmd, tee_log, tid) in enumerate(jobs):
        cuda_vis = str(slot)
        log(f"[cmd] CUDA_VISIBLE_DEVICES={cuda_vis} {' '.join(cmd)}")
        log(f"[cmd] log -> {tee_log}")
        tee_log.parent.mkdir(parents=True, exist_ok=True)
        tf = tee_log.open("w", encoding="utf-8")
        env = _train_env(cuda_vis)
        proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=tf, stderr=subprocess.STDOUT, env=env)
        handles.append((proc, tid, tf))

    bad_rc = 0
    bad_tid = ""
    for proc, tid, tf in handles:
        rc = int(proc.wait())
        if tf is not None:
            tf.close()
        if rc != 0:
            bad_rc = rc
            bad_tid = tid
    if bad_rc != 0:
        log(f"[{wave_tag}] FAILED {bad_tid} rc={bad_rc} (同波其它进程可能仍在收尾)")
        return bad_rc
    return 0


def orchestrate(args: argparse.Namespace) -> int:
    AUTO.mkdir(parents=True, exist_ok=True)
    write_monitor_json()

    if not args.force_start and yolo_main_orchestrator_running():
        log("[abort] 检测到 run_dronevehicle_full100_automation.py 主进程仍在运行；为避免争用资源已退出。")
        log("[hint] 确认 6 个 YOLO 编排结束后再执行本脚本，或传入 --force-start")
        return 2

    log("===== DroneVehicle FRCNN automation started =====")
    log(f"dry_run={args.dry_run} force_start={args.force_start} dual_gpu={args.dual_gpu}")

    log("===== FRCNN SMOKE PHASE =====")
    for wi in range(0, len(FRCNN_QUEUE), 2):
        wave_tasks = FRCNN_QUEUE[wi : wi + 2]
        jobs: List[Tuple[List[str], Path, str]] = []
        for t in wave_tasks:
            tid = t["task_id"]
            cmd = build_train_cmd(
                project=PROJECT_SMOKE,
                name=str(t["name"]),
                seed=int(t["seed"]),
                epochs=SMOKE_EPOCHS,
                fraction=SMOKE_FRAC,
                no_pretrained=bool(t["no_pretrained"]),
                patience=100,
            )
            jobs.append((cmd, AUTO / f"frcnn_smoke__{tid}.log", tid))
        rc = run_cmd_wave(jobs, dual_gpu=args.dual_gpu, dry_run=args.dry_run, wave_tag="smoke")
        if rc != 0:
            return 3

    log("===== FRCNN FULL PHASE =====")

    idx = 0
    while idx < len(FRCNN_QUEUE):
        wave_tasks: List[Dict[str, Any]] = []
        while idx < len(FRCNN_QUEUE) and len(wave_tasks) < 2:
            t = FRCNN_QUEUE[idx]
            tid = t["task_id"]
            if is_full_done(tid) and not args.fresh_full:
                log(f"[full] skip {tid} (finished marker exists)")
                idx += 1
                continue
            wave_tasks.append(t)
            idx += 1

        if not wave_tasks:
            continue

        jobs = []
        for t in wave_tasks:
            tid = t["task_id"]
            cmd = build_train_cmd(
                project=str(t["project"]),
                name=str(t["name"]),
                seed=int(t["seed"]),
                epochs=FULL_EPOCHS,
                fraction=1.0,
                no_pretrained=bool(t["no_pretrained"]),
                patience=PATIENCE,
            )
            jobs.append((cmd, AUTO / f"frcnn_full__{tid}.log", tid))

        rc = run_cmd_wave(jobs, dual_gpu=args.dual_gpu, dry_run=args.dry_run, wave_tag="full")
        if rc != 0:
            return 4
        if not args.dry_run:
            for _, _, tid in jobs:
                touch_finished(tid)

    log("===== FRCNN automation ALL OK =====")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="DroneVehicle FRCNN 4 任务（冒烟→正式），可选双卡波次并行")
    ap.add_argument("--dry-run", action="store_true", help="只打印命令")
    ap.add_argument(
        "--force-start",
        action="store_true",
        help="仍在跑 YOLO 编排时也启动（可能争 GPU；默认禁止）",
    )
    ap.add_argument(
        "--dual-gpu",
        action="store_true",
        help="可见 GPU≥2 时每波并行 2 路训练（CUDA_VISIBLE_DEVICES=0,1）；batch/workers 等不变",
    )
    ap.add_argument(
        "--fresh-full",
        action="store_true",
        help="忽略 finished_full 标记重跑 full（不删目录；需自行清理或与 --exist-ok 叠加）",
    )
    args = ap.parse_args()
    return orchestrate(args)


if __name__ == "__main__":
    raise SystemExit(main())
