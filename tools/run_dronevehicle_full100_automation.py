#!/usr/bin/env python3
"""DroneVehicle YOLO-only 串行训练（当前阶段 6 个任务；不含 neck_msb_full100）。

1) 规整 runs：把现有 runs 顶层结果移动到 runs/RGBTDronePerson（可选）
2) 基于归档读取任务 args.yaml（RGBTDronePerson）
3) 冒烟（1 epoch + fraction 小样本）→ 正式训练（最多 100 epoch + patience 早停）
4) 默认 **单卡串行 YOLO**（同相位最多 1 个 YOLO）；``--dual-gpu`` 时 **full** 可同卡双进程；**smoke** 仍串行 YOLO（共用 ``labels/train.cache`` 避免并发 rename 竞态）。

本轮：**仅 YOLO**，不含 LWD/FRCNN；``amp=False``；full：``val=True`` + ``patience=30`` 启用早停。

5) ``--verify-all-batch N``：每个模型先试 batch=N，OOM 则自动降级直至成功；可写入 ``yolo_batch_per_task.json``（仅当 ``YOLO_FULL_START_BATCH is None`` 时 full 会读取）。
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = ROOT / "runs"
ARCHIVE_DIR = RUNS_DIR / "RGBTDronePerson"
TARGET_DIR = RUNS_DIR / "DroneVehicle"
SMOKE_ROOT = TARGET_DIR / "smoke"
PAUSED_CLEANUP_ROOT = TARGET_DIR / "_paused_cleanup"
AUTOMATION_DIR = TARGET_DIR / "automation"
FINISHED_FULL_DIR = AUTOMATION_DIR / "finished_full"
PROBE_JSON = AUTOMATION_DIR / "yolo_batch_probe.json"
PER_TASK_BATCH_JSON = AUTOMATION_DIR / "yolo_batch_per_task.json"
DATA_CFG = "data_dronevehicle.yaml"

# full 起始 batch：设为整数则强制所有 YOLO full 从该 batch 起跳（仍可 OOM 降级）；
# None 则遵守 yolo_batch_per_task.json（若存在），否则 max(归档 args, probe)。
YOLO_FULL_START_BATCH: Optional[int] = None

# 代表性最重 YAML（用于 batch 探测；与实际 WT_L2+MSB 任务一致）
PROBE_MODEL_YAML = ROOT / "improve_multimodal/yolo11/ablation/yolo11-rgbir-wt-l2-neck-msb.yaml"

PY = sys.executable
OOM_PATTERNS = (
    "out of memory",
    "cuda out of memory",
    "cublas_status_alloc_failed",
    "cuda error: out of memory",
)

EARLY_STOP_PATIENCE = 30
MAX_EPOCHS = 100
# verify 阶段：每模型 1 epoch，抽样比例覆盖足够多的 iteration（batch=16 下 Stress GPU）
VERIFY_EPOCHS = 1
VERIFY_FRACTION = 0.10
BATCH_VERIFY_ROOT = TARGET_DIR / "batch_verify"

# 本轮训练的 YOLO（不含 LWD；已移除 train_neck_msb/neck_msb_full100）
TARGET_YOLO_TASKS = [
    "ablation/c3k2_wt",
    "ablation/c3k2_wt_l2",
    "baseline/baseline",
    "train_wt_l2_msb/wt_l2_neck_msb",
    "train_wt_l2_msb/wt_l2_neck_msb_seed1",
    "train_wt_l2_msb/wt_l2_neck_msb_seed2",
]

# 本轮不训练：迁入 cleanup，避免干扰 phase_done / 目录混杂
EXCLUDED_MOVE_PREFIXES = [
    TARGET_DIR / "baseline_frcnn",
    TARGET_DIR / "iterate_frcnn",
    TARGET_DIR / "ablation" / "lwd_hf2",
    TARGET_DIR / "ablation" / "lwd_nohf_haar",
    TARGET_DIR / "ablation" / "lwd_p2",
    TARGET_DIR / "ablation" / "lwd_p2p3",
    TARGET_DIR / "ablation" / "lwd_p2p3_hf",
]


@dataclass
class ActiveProc:
    task_id: str
    attempt: int
    batch: int
    workers: int
    proc: subprocess.Popen
    log_path: Path


def log(msg: str, log_file: Path) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with log_file.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def safe_mkdirs() -> None:
    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    SMOKE_ROOT.mkdir(parents=True, exist_ok=True)
    PAUSED_CLEANUP_ROOT.mkdir(parents=True, exist_ok=True)
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    AUTOMATION_DIR.mkdir(parents=True, exist_ok=True)
    FINISHED_FULL_DIR.mkdir(parents=True, exist_ok=True)


def cleanup_excluded_experiments(log_file: Path, dry_run: bool) -> None:
    ts = time.strftime("%Y%m%d_%H%M%S")
    base = PAUSED_CLEANUP_ROOT / f"excluded_{ts}"
    for src in EXCLUDED_MOVE_PREFIXES:
        if not src.exists():
            continue
        rel = src.relative_to(TARGET_DIR)
        dst = base / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        log(f"[cleanup-excluded] move {src} -> {dst}", log_file)
        if not dry_run:
            if dst.exists():
                shutil.rmtree(dst, ignore_errors=True)
            shutil.move(str(src), str(dst))


def clear_smoke_for_current_targets(log_file: Path, dry_run: bool) -> None:
    """--fresh 时删掉本轮任务对应 smoke，避免旧冒烟结果被误判为已完成。"""
    for rel in TARGET_YOLO_TASKS:
        group, name = rel.split("/", 1)
        sd = SMOKE_ROOT / group / name
        if not sd.exists():
            continue
        log(f"[fresh-smoke] remove stale smoke dir {sd}", log_file)
        if not dry_run:
            shutil.rmtree(sd, ignore_errors=True)


def finished_marker_path(task_id: str) -> Path:
    return FINISHED_FULL_DIR / f"{task_id}.done"


def touch_finished(task_id: str) -> None:
    FINISHED_FULL_DIR.mkdir(parents=True, exist_ok=True)
    finished_marker_path(task_id).touch()


def is_finished_full(task_id: str) -> bool:
    return finished_marker_path(task_id).exists()


def probe_max_batch_6ch(imgsz: int = 512, mem_fraction: float = 0.88, default_batch: int = 8) -> int:
    """用 6 通道张量 + Ultralytics profile 估计 batch（近似训练峰值显存）。"""
    try:
        import torch
        from ultralytics import YOLO
        from ultralytics.utils.torch_utils import profile
    except Exception:
        return default_batch

    if not torch.cuda.is_available():
        return default_batch

    prev_bm = torch.backends.cudnn.benchmark
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda")
    try:
        props = torch.cuda.get_device_properties(device)
        t = props.total_memory / (1 << 30)
        r = torch.cuda.memory_reserved(device) / (1 << 30)
        a = torch.cuda.memory_allocated(device) / (1 << 30)
        free_gb = t - (r + a)

        model = YOLO(str(PROBE_MODEL_YAML)).model
        model = deepcopy(model).train().to(device)

        batch_sizes = [1, 2, 4, 8, 12, 16, 20, 24]
        if t >= 40:
            batch_sizes += [28, 32]
        img_list = [torch.empty(b, 6, imgsz, imgsz) for b in batch_sizes]
        results = profile(img_list, model, n=1, device=device)
        y = [x[2] for x in results if x]
        if len(y) < 2:
            return default_batch
        bs_fit = batch_sizes[: len(y)]
        p = np.polyfit(bs_fit, y, deg=1)
        b = int((free_gb * mem_fraction - p[1]) / p[0])
        if None in results:
            i = results.index(None)
            if b >= bs_fit[i]:
                b = bs_fit[max(i - 1, 0)]
        if b < 1:
            b = 1
        if b > 64:
            b = 64
        return max(2, b)
    except Exception:
        return default_batch
    finally:
        torch.backends.cudnn.benchmark = prev_bm
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:
            pass


def ensure_yolo_batch_probe(log_file: Path, imgsz: int, reprobe: bool) -> int:
    if PROBE_JSON.exists() and not reprobe:
        data = json.loads(PROBE_JSON.read_text(encoding="utf-8"))
        b = int(data.get("batch", 8))
        log(f"[probe] reuse batch={b} from {PROBE_JSON}", log_file)
        return b
    b = probe_max_batch_6ch(imgsz=imgsz, mem_fraction=0.88, default_batch=8)
    PROBE_JSON.write_text(json.dumps({"batch": b, "imgsz": imgsz, "yaml": str(PROBE_MODEL_YAML)}, indent=2), encoding="utf-8")
    log(f"[probe] computed YOLO batch={b} -> {PROBE_JSON}", log_file)
    return b


def reorganize_runs(log_file: Path, dry_run: bool) -> None:
    safe_mkdirs()
    for p in sorted(RUNS_DIR.iterdir()):
        if p.name in {"RGBTDronePerson", "DroneVehicle"}:
            continue
        dest = ARCHIVE_DIR / p.name
        if dest.exists():
            log(f"[reorg] skip existing {dest}", log_file)
            continue
        log(f"[reorg] move {p} -> {dest}", log_file)
        if not dry_run:
            shutil.move(str(p), str(dest))


def read_yaml(path: Path) -> Dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def rows_in_results(results_csv: Path) -> int:
    if not results_csv.exists():
        return 0
    lines = results_csv.read_text(encoding="utf-8", errors="ignore").strip().splitlines()
    if not lines:
        return 0
    return max(0, len(lines) - 1)


def detect_kind(run_dir: Path) -> str:
    w = run_dir / "weights"
    if (w / "best.pt").exists() or (w / "last.pt").exists():
        return "yolo"
    if (w / "best.pth").exists() or (w / "last.pth").exists():
        return "frcnn"
    args = read_yaml(run_dir / "args.yaml")
    model = str(args.get("model", ""))
    if "faster_rcnn" in model or "resnet50_fpn_6ch" in model:
        return "frcnn"
    return "yolo"


def build_manifest(log_file: Path) -> List[Dict]:
    tasks: List[Dict] = []
    for rel in TARGET_YOLO_TASKS:
        src = ARCHIVE_DIR / rel
        args_path = src / "args.yaml"
        res_path = src / "results.csv"
        if not args_path.exists():
            raise FileNotFoundError(f"missing args.yaml: {args_path}")
        if rows_in_results(res_path) < 100:
            raise RuntimeError(f"results rows <100: {res_path}")
        src_args = read_yaml(args_path)
        kind = detect_kind(src)
        if kind != "yolo":
            raise RuntimeError(f"expected yolo in archive {rel}, got {kind}")
        group, name = rel.split("/", 1)
        project = f"runs/DroneVehicle/{group}"
        task = {
            "task_id": rel.replace("/", "__"),
            "kind": kind,
            "source_rel": rel,
            "source_dir": str(src),
            "source_args": src_args,
            "project": project,
            "name": name,
            "epochs": MAX_EPOCHS,
            "target_epochs": MAX_EPOCHS,
            "early_stop_patience": EARLY_STOP_PATIENCE,
        }
        tasks.append(task)
    manifest_path = AUTOMATION_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(tasks, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"[manifest] wrote {manifest_path} (tasks={len(tasks)})", log_file)
    return tasks


def run_dir_for_phase(task: Dict, phase: str) -> Path:
    if phase == "smoke":
        proj_tail = Path(task["project"]).parts[-1]
        return SMOKE_ROOT / proj_tail / task["name"]
    return ROOT / task["project"] / task["name"]


def migrate_existing_nonfull_to_smoke(tasks: List[Dict], log_file: Path, dry_run: bool) -> None:
    for task in tasks:
        formal_dir = ROOT / task["project"] / task["name"]
        if not formal_dir.exists():
            continue
        if is_finished_full(task["task_id"]):
            continue
        rows = rows_in_results(formal_dir / "results.csv")
        if rows >= 100:
            continue
        smoke_dir = run_dir_for_phase(task, "smoke")
        smoke_dir.parent.mkdir(parents=True, exist_ok=True)
        if smoke_dir.exists():
            bak = smoke_dir.parent / f"{smoke_dir.name}__bak_{int(time.time())}"
            log(f"[smoke-migrate] backup existing smoke dir {smoke_dir} -> {bak}", log_file)
            if not dry_run:
                shutil.move(str(smoke_dir), str(bak))
        log(f"[smoke-migrate] move {formal_dir} -> {smoke_dir}", log_file)
        if not dry_run:
            shutil.move(str(formal_dir), str(smoke_dir))


def move_partial_full_runs_to_cleanup(tasks: List[Dict], log_file: Path, dry_run: bool) -> None:
    ts = time.strftime("%Y%m%d_%H%M%S")
    cleanup_base = PAUSED_CLEANUP_ROOT / ts
    for task in tasks:
        full_dir = run_dir_for_phase(task, "full")
        if not full_dir.exists():
            continue
        if is_finished_full(task["task_id"]):
            continue
        rows = rows_in_results(full_dir / "results.csv")
        if rows >= 100:
            continue
        rel = full_dir.relative_to(TARGET_DIR)
        dst = cleanup_base / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        log(f"[full-clean] move partial full run {full_dir} -> {dst}", log_file)
        if not dry_run:
            shutil.move(str(full_dir), str(dst))


def batch_ladder(start: int) -> List[int]:
    start = max(1, int(start))
    cands = [start, max(1, start - 2), max(1, start // 2), 2, 1]
    out: List[int] = []
    for x in cands:
        if x not in out:
            out.append(x)
    return out


def load_per_task_batch() -> Dict[str, int]:
    if not PER_TASK_BATCH_JSON.exists():
        return {}
    try:
        return {str(k): int(v) for k, v in json.loads(PER_TASK_BATCH_JSON.read_text(encoding="utf-8")).get("tasks", {}).items()}
    except Exception:
        return {}


def batch_fallback_ladder(target: int) -> List[int]:
    """从 target 向下尝试，直至极小 batch（verify OOM 时逐级降级）。"""
    target = max(1, int(target))
    cands = [target, target - 2, target - 4, 12, 10, 8, 6, 4, 2, 1]
    out: List[int] = []
    for x in cands:
        x = max(1, int(x))
        if x not in out:
            out.append(x)
    return out


def cpu_workers_cap() -> int:
    n = os.cpu_count() or 8
    return max(4, min(12, n - 1))


def make_attempts(
    task: Dict,
    phase: str,
    max_parallel: int,
    probed_batch: int,
    multi_gpu_yolo: bool,
) -> List[Tuple[int, int]]:
    src = task["source_args"]
    base_batch = int(src.get("batch", 8))
    base_workers = int(src.get("workers", 2))

    per_tb = load_per_task_batch()
    if task["kind"] == "yolo" and phase == "full":
        tid = task["task_id"]
        if YOLO_FULL_START_BATCH is not None:
            base_batch = int(YOLO_FULL_START_BATCH)
        elif tid in per_tb:
            base_batch = per_tb[tid]
        else:
            base_batch = max(base_batch, probed_batch)

    if phase == "smoke":
        base_batch = min(base_batch, 4 if task["kind"] == "yolo" else 2)
        base_workers = min(base_workers, 1)
    elif max_parallel >= 2 and not multi_gpu_yolo:
        # 多 YOLO 挤在同一张卡且无 CUDA 隔离时保守降载；--multi-gpu-yolo（含同卡双进程）则与单卡串行同款 batch/workers
        base_batch = min(base_batch, 8 if task["kind"] == "yolo" else 4)
        base_workers = min(base_workers, 4)
    else:
        base_workers = max(base_workers, cpu_workers_cap())

    attempts = [(b, base_workers) for b in batch_ladder(base_batch)]
    if (1, 0) not in attempts:
        attempts.append((1, 0))
    return attempts


def launch_task(
    task: Dict,
    attempt_idx: int,
    attempts: List[Tuple[int, int]],
    phase: str,
    manifest_path: Path,
    log_file: Path,
    dry_run: bool,
    cuda_visible_devices: Optional[str] = None,
) -> ActiveProc:
    batch, workers = attempts[attempt_idx]
    gpu_tag = f"_gpu{cuda_visible_devices}" if cuda_visible_devices is not None else ""
    task_log = AUTOMATION_DIR / f"{phase}__{task['task_id']}__b{batch}_w{workers}{gpu_tag}.log"
    cmd = [
        PY,
        str(Path(__file__).resolve()),
        "--run-task",
        "--manifest",
        str(manifest_path),
        "--task-id",
        task["task_id"],
        "--phase",
        phase,
        "--batch",
        str(batch),
        "--workers",
        str(workers),
    ]
    env_note = f" CUDA_VISIBLE_DEVICES={cuda_visible_devices}" if cuda_visible_devices is not None else ""
    log(f"[{phase}] launch {task['task_id']} attempt={attempt_idx + 1}/{len(attempts)}{env_note} cmd={' '.join(cmd)}", log_file)
    if dry_run:
        proc = subprocess.Popen([PY, "-c", "import time; time.sleep(0.1)"])
    else:
        env = os.environ.copy()
        if cuda_visible_devices is not None:
            env["CUDA_VISIBLE_DEVICES"] = cuda_visible_devices
        with task_log.open("w", encoding="utf-8") as f:
            proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=f, stderr=subprocess.STDOUT, env=env)
    return ActiveProc(task_id=task["task_id"], attempt=attempt_idx, batch=batch, workers=workers, proc=proc, log_path=task_log)


def read_small_log(path: Path) -> str:
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8", errors="ignore")[-8000:].lower()


def is_oom_failure(path: Path) -> bool:
    txt = read_small_log(path)
    return any(pat in txt for pat in OOM_PATTERNS)


def _cuda_device_count() -> int:
    try:
        import torch

        return int(torch.cuda.device_count())
    except Exception:
        return 0


def run_phase(
    tasks: List[Dict],
    phase: str,
    max_parallel: int,
    manifest_path: Path,
    log_file: Path,
    dry_run: bool,
    probed_batch: int,
    multi_gpu_yolo: bool,
) -> Dict[str, str]:
    status: Dict[str, str] = {}
    plan: Dict[str, List[Tuple[int, int]]] = {
        t["task_id"]: make_attempts(t, phase, max_parallel, probed_batch, multi_gpu_yolo) for t in tasks
    }
    task_map: Dict[str, Dict] = {t["task_id"]: t for t in tasks}
    pending = [t["task_id"] for t in tasks]
    active: List[ActiveProc] = []
    attempt_idx: Dict[str, int] = {t["task_id"]: 0 for t in tasks}

    parallel_yolo_cap = 1
    ng = 0
    if multi_gpu_yolo and max_parallel >= 2:
        ng = _cuda_device_count()
        if ng >= 2:
            parallel_yolo_cap = min(max_parallel, ng)
        elif ng == 1:
            parallel_yolo_cap = min(max_parallel, 2)
        else:
            parallel_yolo_cap = 1
        if parallel_yolo_cap >= 2:
            if ng >= 2:
                log(
                    f"[{phase}] multi-gpu-yolo: up to {parallel_yolo_cap} concurrent YOLO "
                    f"(CUDA_VISIBLE_DEVICES per slot)",
                    log_file,
                )
            elif ng == 1:
                log(
                    f"[{phase}] multi-gpu-yolo: visible GPUs=1, up to {parallel_yolo_cap} concurrent YOLO "
                    f"on same device (CUDA_VISIBLE_DEVICES=0)",
                    log_file,
                )
        elif multi_gpu_yolo and ng == 0:
            log(f"[{phase}] multi-gpu-yolo: no visible CUDA device, serial YOLO only", log_file)

    # Smoke 共用同一数据集缓存路径（Ultralytics 写 labels/*.cache）；并行 YOLO 会触发 rename 竞态 → FileNotFoundError
    effective_yolo_cap = parallel_yolo_cap
    if phase == "smoke" and parallel_yolo_cap >= 2:
        effective_yolo_cap = 1
        log(
            f"[{phase}] serial YOLO only (avoid shared dataset cache races); "
            f"full phase keeps up to {parallel_yolo_cap} concurrent",
            log_file,
        )

    while pending or active:
        while len(active) < max_parallel and pending:
            kind_counts = {"yolo": 0, "frcnn": 0}
            for ap in active:
                k = task_map[ap.task_id]["kind"]
                kind_counts[k] = kind_counts.get(k, 0) + 1

            pick_idx = -1
            for i, tid in enumerate(pending):
                k = task_map[tid]["kind"]
                if k == "yolo" and kind_counts.get("yolo", 0) >= effective_yolo_cap:
                    continue
                if k == "frcnn" and kind_counts.get("frcnn", 0) >= 1:
                    continue
                pick_idx = i
                break

            if pick_idx < 0:
                break

            task_id = pending.pop(pick_idx)
            task = task_map[task_id]
            cuda_vis: Optional[str] = None
            if effective_yolo_cap >= 2 and task["kind"] == "yolo":
                if ng >= 2:
                    cuda_vis = str(kind_counts.get("yolo", 0))
                elif ng == 1:
                    cuda_vis = "0"

            proc = launch_task(
                task=task,
                attempt_idx=attempt_idx[task_id],
                attempts=plan[task_id],
                phase=phase,
                manifest_path=manifest_path,
                log_file=log_file,
                dry_run=dry_run,
                cuda_visible_devices=cuda_vis,
            )
            active.append(proc)

        time.sleep(3)
        remain: List[ActiveProc] = []
        for ap in active:
            rc = ap.proc.poll()
            if rc is None:
                remain.append(ap)
                continue

            task_id = ap.task_id
            if rc == 0:
                status[task_id] = "ok"
                if phase == "full" and not dry_run:
                    touch_finished(task_id)
                log(f"[{phase}] done {task_id} (batch={ap.batch}, workers={ap.workers})", log_file)
                continue

            if is_oom_failure(ap.log_path):
                attempt_idx[task_id] += 1
                if attempt_idx[task_id] < len(plan[task_id]):
                    log(f"[{phase}] OOM {task_id}, retry with smaller batch", log_file)
                    pending.insert(0, task_id)
                else:
                    status[task_id] = "failed_oom"
                    log(f"[{phase}] FAILED_OOM {task_id}", log_file)
            else:
                status[task_id] = f"failed_rc_{rc}"
                log(f"[{phase}] FAILED {task_id} rc={rc}", log_file)
        active = remain

    return status


def run_single_task(task: Dict, phase: str, batch: int, workers: int) -> int:
    os.chdir(ROOT)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    src = task["source_args"]
    kind = task["kind"]

    if phase == "smoke":
        epochs = 1
        fraction = 0.01
        proj_tail = Path(task["project"]).parts[-1]
        project = str(Path("runs") / "DroneVehicle" / "smoke" / proj_tail)
        name = task["name"]
    elif phase == "verify":
        epochs = VERIFY_EPOCHS
        fraction = VERIFY_FRACTION
        project = str(BATCH_VERIFY_ROOT)
        name = task["task_id"]
    elif phase == "full":
        epochs = MAX_EPOCHS
        fraction = 1.0
        project = task["project"]
        name = task["name"]
    else:
        raise ValueError(f"unknown phase: {phase}")

    if kind == "frcnn":
        raise RuntimeError("FRCNN disabled in YOLO-only orchestrator")

    from ultralytics import YOLO
    from tools.signal_trainer import SignalAblationTrainer

    model = YOLO(str(src["model"]))
    if phase == "full":
        val_es = True
        patience_use = EARLY_STOP_PATIENCE
        save_ok = bool(src.get("save", False))
    elif phase == "verify":
        val_es = False
        patience_use = int(src.get("patience", 100))
        save_ok = False
    else:
        val_es = False
        patience_use = int(src.get("patience", 100))
        save_ok = False

    train_kw = dict(
        trainer=SignalAblationTrainer,
        data=DATA_CFG,
        epochs=epochs,
        imgsz=int(src.get("imgsz", 512)),
        batch=batch,
        workers=workers,
        device=str(src.get("device", "0")),
        amp=False,
        project=project,
        name=name,
        exist_ok=True,
        seed=int(src.get("seed", 0)),
        deterministic=bool(src.get("deterministic", True)),
        optimizer=str(src.get("optimizer", "auto")),
        lr0=float(src.get("lr0", 0.01)),
        lrf=float(src.get("lrf", 0.01)),
        warmup_epochs=float(src.get("warmup_epochs", 3.0)),
        warmup_momentum=float(src.get("warmup_momentum", 0.8)),
        warmup_bias_lr=float(src.get("warmup_bias_lr", 0.1)),
        close_mosaic=int(src.get("close_mosaic", 0)),
        fraction=fraction,
        cos_lr=bool(src.get("cos_lr", False)),
        save_period=int(src.get("save_period", -1)),
        patience=patience_use,
        label_smoothing=float(src.get("label_smoothing", 0.0)),
        val=val_es,
        save=save_ok,
        degrees=0.0,
    )
    model.train(**train_kw)
    return 0


def run_verify_all_batch(batch: int, dry_run: bool) -> int:
    """逐个模型 verify：先试目标 batch，OOM 则沿 ladder 降级直至成功或用尽。"""
    safe_mkdirs()
    BATCH_VERIFY_ROOT.mkdir(parents=True, exist_ok=True)
    log_file = AUTOMATION_DIR / "verify_batch.log"
    log(f"===== VERIFY ALL MODELS target_batch={batch}, fraction={VERIFY_FRACTION} =====", log_file)
    tasks = build_manifest(log_file)
    manifest_path = AUTOMATION_DIR / "manifest.json"

    if not dry_run and BATCH_VERIFY_ROOT.exists():
        shutil.rmtree(BATCH_VERIFY_ROOT, ignore_errors=True)
        BATCH_VERIFY_ROOT.mkdir(parents=True, exist_ok=True)

    workers = cpu_workers_cap()
    ladder = batch_fallback_ladder(batch)
    script_path = Path(__file__).resolve()
    per_task: Dict[str, int] = {}
    ok_all = True
    all_at_target = True

    for t in tasks:
        tid = t["task_id"]
        success_b: Optional[int] = None
        last_log: Optional[Path] = None
        last_rc = -1
        for B in ladder:
            task_log = AUTOMATION_DIR / f"verify__{tid}__b{B}_w{workers}.log"
            cmd = [
                PY,
                str(script_path),
                "--run-task",
                "--manifest",
                str(manifest_path),
                "--task-id",
                tid,
                "--phase",
                "verify",
                "--batch",
                str(B),
                "--workers",
                str(workers),
            ]
            log(f"[verify] START {tid} batch={B} -> {task_log}", log_file)
            if dry_run:
                success_b = B
                break
            with task_log.open("w", encoding="utf-8") as f:
                last_rc = subprocess.run(cmd, cwd=str(ROOT), stdout=f, stderr=subprocess.STDOUT).returncode
            last_log = task_log
            if last_rc == 0:
                success_b = B
                log(f"[verify] OK {tid} batch={B}", log_file)
                if B != batch:
                    all_at_target = False
                    log(f"[verify] NOTE {tid} used batch={B} < target={batch} (likely OOM at larger batch)", log_file)
                break
            if is_oom_failure(task_log):
                log(f"[verify] OOM {tid} batch={B}, trying smaller...", log_file)
                continue
            ok_all = False
            log(f"[verify] FAIL {tid} batch={B} rc={last_rc} (non-OOM) see {task_log}", log_file)
            break

        if success_b is None:
            ok_all = False
            log(f"[verify] FAIL {tid} exhausted ladder (last_rc={last_rc}) last_log={last_log}", log_file)

        else:
            per_task[tid] = success_b

    if dry_run:
        return 0
    if ok_all:
        imgsz_first = int(tasks[0]["source_args"].get("imgsz", 512)) if tasks else 512
        PER_TASK_BATCH_JSON.write_text(
            json.dumps({"target": batch, "tasks": per_task, "all_at_target": all_at_target}, indent=2),
            encoding="utf-8",
        )
        PROBE_JSON.write_text(
            json.dumps(
                {
                    "batch": batch,
                    "imgsz": imgsz_first,
                    "yaml": str(PROBE_MODEL_YAML),
                    "verified": True,
                    "all_at_target": all_at_target,
                    "per_task_batch_file": str(PER_TASK_BATCH_JSON.name),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        log(f"[verify] all tasks runnable -> {PER_TASK_BATCH_JSON} + {PROBE_JSON} all_at_target={all_at_target}", log_file)
        return 0
    log("===== VERIFY FAILED (some task never succeeded on ladder; probe/per-task json not updated) =====", log_file)
    return 4


def phase_done(task: Dict, phase: str) -> bool:
    if phase == "full":
        if is_finished_full(task["task_id"]):
            return True
        rows = rows_in_results(run_dir_for_phase(task, "full") / "results.csv")
        return rows >= MAX_EPOCHS
    run_dir = run_dir_for_phase(task, phase)
    rows = rows_in_results(run_dir / "results.csv")
    if phase == "smoke":
        return rows >= 1
    return False


def orchestrate(args: argparse.Namespace) -> int:
    safe_mkdirs()
    log_file = AUTOMATION_DIR / "orchestration.log"
    log("===== DroneVehicle YOLO-only automation started =====", log_file)
    log(
        f"config: max_parallel={args.max_parallel}, multi_gpu_yolo={args.multi_gpu_yolo}, "
        f"dual_gpu={getattr(args, 'dual_gpu', False)}, dry_run={args.dry_run}, fresh={args.fresh}",
        log_file,
    )

    if args.fresh:
        if FINISHED_FULL_DIR.exists():
            log("[fresh] clear finished markers", log_file)
            if not args.dry_run:
                shutil.rmtree(FINISHED_FULL_DIR, ignore_errors=True)
                FINISHED_FULL_DIR.mkdir(parents=True, exist_ok=True)
        if PROBE_JSON.exists():
            log("[fresh] remove batch probe cache for reprobe", log_file)
            if not args.dry_run:
                PROBE_JSON.unlink(missing_ok=True)
        if PER_TASK_BATCH_JSON.exists():
            log("[fresh] remove per-task batch verify cache", log_file)
            if not args.dry_run:
                PER_TASK_BATCH_JSON.unlink(missing_ok=True)
        cleanup_excluded_experiments(log_file=log_file, dry_run=args.dry_run)
        clear_smoke_for_current_targets(log_file=log_file, dry_run=args.dry_run)

    if not args.skip_reorg:
        reorganize_runs(log_file=log_file, dry_run=args.dry_run)

    imgsz_first = 512
    try:
        first_args = read_yaml(ARCHIVE_DIR / TARGET_YOLO_TASKS[0] / "args.yaml")
        imgsz_first = int(first_args.get("imgsz", 512))
    except Exception:
        pass

    probed = ensure_yolo_batch_probe(log_file=log_file, imgsz=imgsz_first, reprobe=args.reprobe)

    tasks = build_manifest(log_file=log_file)
    manifest_path = AUTOMATION_DIR / "manifest.json"
    migrate_existing_nonfull_to_smoke(tasks=tasks, log_file=log_file, dry_run=args.dry_run)
    move_partial_full_runs_to_cleanup(tasks=tasks, log_file=log_file, dry_run=args.dry_run)

    log("===== SMOKE PHASE START =====", log_file)
    smoke_pending = [t for t in tasks if not phase_done(t, "smoke")]
    smoke_skipped = [t["task_id"] for t in tasks if phase_done(t, "smoke")]
    if smoke_skipped:
        log(f"[smoke] skip already-done tasks: {len(smoke_skipped)}", log_file)
    if not smoke_pending:
        log("[smoke] all tasks already done, skip phase", log_file)
        smoke_status: Dict[str, str] = {t["task_id"]: "ok" for t in tasks}
    else:
        smoke_status = run_phase(
            tasks=smoke_pending,
            phase="smoke",
            max_parallel=max(1, args.max_parallel),
            manifest_path=manifest_path,
            log_file=log_file,
            dry_run=args.dry_run,
            probed_batch=probed,
            multi_gpu_yolo=args.multi_gpu_yolo,
        )
        for task_id in smoke_skipped:
            smoke_status[task_id] = "ok"
    failed_smoke = [k for k, v in smoke_status.items() if v != "ok"]
    if failed_smoke:
        log(f"[smoke] failed tasks: {failed_smoke}", log_file)
        log("===== STOP: smoke has failures, no full training =====", log_file)
        return 2

    log(f"===== FULL PHASE START (epochs<={MAX_EPOCHS}, patience={EARLY_STOP_PATIENCE}) =====", log_file)
    full_pending = [t for t in tasks if not phase_done(t, "full")]
    full_skipped = [t["task_id"] for t in tasks if phase_done(t, "full")]
    if full_skipped:
        log(f"[full] skip already-done tasks: {len(full_skipped)}", log_file)
    if not full_pending:
        log("[full] all tasks already done, skip phase", log_file)
        full_status: Dict[str, str] = {t["task_id"]: "ok" for t in tasks}
    else:
        full_status = run_phase(
            tasks=full_pending,
            phase="full",
            max_parallel=max(1, args.max_parallel),
            manifest_path=manifest_path,
            log_file=log_file,
            dry_run=args.dry_run,
            probed_batch=probed,
            multi_gpu_yolo=args.multi_gpu_yolo,
        )
        for task_id in full_skipped:
            full_status[task_id] = "ok"
    failed_full = {k: v for k, v in full_status.items() if v != "ok"}
    if failed_full:
        log(f"[full] failed tasks: {failed_full}", log_file)
        log("===== FULL PHASE FINISHED WITH FAILURES =====", log_file)
        return 3

    log("===== FULL PHASE FINISHED ALL OK =====", log_file)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="DroneVehicle YOLO-only 串行自动化（6 任务，无 neck_msb_full100）")
    ap.add_argument("--max-parallel", type=int, default=1,
                    help="并行槽位数；单卡 YOLO 仍默认只占 1 槽。双卡可加 --multi-gpu-yolo --max-parallel 2")
    ap.add_argument("--multi-gpu-yolo", action="store_true",
                    help="并行 YOLO 子进程设置 CUDA_VISIBLE_DEVICES；多卡时每槽一卡，单卡时多路均绑 GPU0")
    ap.add_argument(
        "--dual-gpu",
        action="store_true",
        help="两路并行训练：等价于 --max-parallel 2 --multi-gpu-yolo；多卡时每槽一块 GPU，单卡时两路同绑 GPU0（batch/workers 与其它参数不变）",
    )
    ap.add_argument("--dry-run", action="store_true", help="仅打印流程，不执行训练")
    ap.add_argument("--fresh", action="store_true", help="清理 finished 标记、迁走不含任务目录（见 EXCLUDED）")
    ap.add_argument("--skip-reorg", action="store_true", help="跳过顶层 runs 规整到 RGBTDronePerson")
    ap.add_argument("--reprobe", action="store_true", help="强制重新跑 6 通道 batch 探测（覆盖 probe JSON）")
    ap.add_argument("--verify-all-batch", type=int, default=None, metavar="N",
                    help="顺序验证各模型：先试 batch=N，OOM 则自动降级；通过后写入 yolo_batch_per_task.json 与 probe JSON")

    ap.add_argument("--run-task", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--manifest", type=str, default="", help=argparse.SUPPRESS)
    ap.add_argument("--task-id", type=str, default="", help=argparse.SUPPRESS)
    ap.add_argument("--phase", type=str, default="smoke", help=argparse.SUPPRESS)
    ap.add_argument("--batch", type=int, default=1, help=argparse.SUPPRESS)
    ap.add_argument("--workers", type=int, default=0, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if getattr(args, "dual_gpu", False):
        args.max_parallel = max(int(args.max_parallel), 2)
        args.multi_gpu_yolo = True

    if args.verify_all_batch is not None:
        if args.verify_all_batch < 1:
            raise SystemExit("--verify-all-batch must be >= 1")
        return run_verify_all_batch(int(args.verify_all_batch), args.dry_run)

    if args.run_task:
        manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
        task = next((x for x in manifest if x["task_id"] == args.task_id), None)
        if task is None:
            raise KeyError(f"task_id not found: {args.task_id}")
        return run_single_task(task, phase=args.phase, batch=int(args.batch), workers=int(args.workers))

    return orchestrate(args)


if __name__ == "__main__":
    raise SystemExit(main())
