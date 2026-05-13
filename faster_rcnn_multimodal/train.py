#!/usr/bin/env python3
"""训练双模态 6 通道 Faster R-CNN，并写出与 Ultralytics YOLO 对齐的 runs 产物。"""
from __future__ import annotations

import os

# 须在 import torch / 首次 CUDA 初始化之前：减轻显存碎片与多进程共卡时的峰值 OOM
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import csv
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from faster_rcnn_multimodal.data_yaml import load_data_yaml, resolve_split_paths
from faster_rcnn_multimodal.dataset import MultimodalSixChannelDataset, collate_fn
from faster_rcnn_multimodal.map_metrics import evaluate_dataset_map
from faster_rcnn_multimodal.dual_deform_backbone import build_faster_rcnn_dual_deform_c3k2_wt_l2
from faster_rcnn_multimodal.model_builder import build_faster_rcnn_resnet50_fpn_6ch


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _loss_dict_to_yolo_row(loss_dict: Dict[str, torch.Tensor]) -> tuple:
    """映射到 results.csv 的 train/box_loss, train/cls_loss, train/dfl_loss。"""
    box = 0.0
    cls = 0.0
    for k, v in loss_dict.items():
        val = float(v.detach().cpu())
        if "box" in k:
            box += val
        elif "objectness" in k or "classifier" in k:
            cls += val
    return box, cls, 0.0


def _write_args_yaml(save_dir: Path, args_ns: argparse.Namespace, data_cfg: Dict[str, Any], save_dir_str: str) -> None:
    """字段尽量与 runs/baseline/baseline/args.yaml 对齐，便于对比。"""
    d: Dict[str, Any] = {
        "ch": 6,
        "task": "detect",
        "mode": "train",
        "model": getattr(args_ns, "arch", "resnet50_6ch"),
        "detector": (
            "faster_rcnn_dual_deform_c3k2_wt_l2"
            if getattr(args_ns, "arch", "") == "dual_deform_c3k2_wt_l2"
            else "faster_rcnn_resnet50_fpn"
        ),
        "yolo_yaml": str(getattr(args_ns, "yolo_yaml", "")),
        "data": str(getattr(args_ns, "data", "data.yaml")),
        "epochs": args_ns.epochs,
        "time": None,
        "patience": args_ns.patience,
        "batch": args_ns.batch,
        "imgsz": args_ns.imgsz,
        "save": True,
        "save_period": -1,
        "cache": False,
        "device": args_ns.device,
        "workers": args_ns.workers,
        "project": args_ns.project,
        "name": args_ns.name,
        "exist_ok": args_ns.exist_ok,
        "pretrained": (
            False
            if getattr(args_ns, "arch", "") == "dual_deform_c3k2_wt_l2"
            else (not getattr(args_ns, "no_pretrained_detection", False))
        ),
        "optimizer": "SGD",
        "verbose": True,
        "seed": args_ns.seed,
        "deterministic": True,
        "single_cls": False,
        "val": args_ns.val_each_epoch,
        "split": "val",
        "lr0": args_ns.lr0,
        "lrf": args_ns.lrf,
        "momentum": args_ns.momentum,
        "weight_decay": args_ns.weight_decay,
        "warmup_epochs": args_ns.warmup_epochs,
        "warmup_momentum": 0.8,
        "warmup_bias_lr": 0.1,
        "amp": args_ns.amp,
        "fraction": 1.0,
        "save_dir": save_dir_str,
        "nc": data_cfg.get("nc", 0),
        "names": data_cfg.get("names", []),
        "frcnn_notes": (
            "dual_deform: 双支路+C3k2_WT_L2+四层Deform 与 yolo_yaml 骨干 0–24 一致，再接 torchvision FPN+FRCNN；"
            "resnet50_6ch: 标准 6ch early fusion。"
            " train/cls_loss = loss_objectness + loss_classifier；"
            "train/box_loss = loss_rpn_box_reg + loss_box_reg；train/dfl_loss = 0。"
        ),
    }
    with open(save_dir / "args.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(d, f, sort_keys=False, allow_unicode=True)


def _append_train_log(save_dir: Path, line: str) -> None:
    with open(save_dir / "train.log", "a", encoding="utf-8") as f:
        f.write(line.rstrip() + "\n")


def _write_results_header(csv_path: Path) -> None:
    header = (
        "epoch,time,train/box_loss,train/cls_loss,train/dfl_loss,"
        "metrics/precision(B),metrics/recall(B),metrics/mAP50(B),metrics/mAP50-95(B),"
        "val/box_loss,val/cls_loss,val/dfl_loss,lr/pg0,lr/pg1,lr/pg2\n"
    )
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write(header)


def _read_last_epoch_time_from_csv(csv_path: Path) -> Tuple[int, float]:
    """CSV 最后一行数据：epoch 与 time 列；无数据则 (0, 0.0)。"""
    if not csv_path.exists():
        return 0, 0.0
    lines = csv_path.read_text(encoding="utf-8").strip().splitlines()
    if len(lines) < 2:
        return 0, 0.0
    parts = lines[-1].split(",")
    try:
        ep = int(float(parts[0]))
        t_accum = float(parts[1])
    except (IndexError, ValueError):
        return 0, 0.0
    return ep, t_accum


def _best_map50_from_csv(csv_path: Path) -> float:
    """扫描已有 results.csv 中 metrics/mAP50(B) 最大值（第 8 列，0-based index 7）。"""
    if not csv_path.exists():
        return -1.0
    best = -1.0
    with open(csv_path, newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            try:
                v = float(row.get("metrics/mAP50(B)", "") or -1.0)
            except ValueError:
                continue
            if v > best:
                best = v
    return best


def _append_results_row(
    csv_path: Path,
    epoch: int,
    t_accum: float,
    tr_box: float,
    tr_cls: float,
    tr_dfl: float,
    p: float,
    r: float,
    m50: float,
    m5095: float,
    vb: float,
    vc: float,
    vd: float,
    lr: float,
) -> None:
    def _5(x: float) -> str:
        return f"{float(x):.5f}"

    row = [
        epoch,
        f"{t_accum:.3f}",
        _5(tr_box),
        _5(tr_cls),
        _5(tr_dfl),
        _5(p),
        _5(r),
        _5(m50),
        _5(m5095),
        _5(vb),
        _5(vc),
        _5(vd),
        _5(lr),
        _5(lr),
        _5(lr),
    ]
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(row)


def _write_architecture_doc(
    save_dir: Path,
    data_cfg: Dict[str, Any],
    args_ns: argparse.Namespace,
) -> None:
    docs_dir = save_dir / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    name = args_ns.name.replace("/", "_")
    path = docs_dir / f"{name}_architecture_and_config.md"
    names = data_cfg.get("names", [])
    lines = [
        f"# Faster R-CNN（6 通道 RGB-IR）架构与训练参数",
        "",
        "> 与 `runs/baseline/baseline` 的 `results.csv` / `args.yaml` 列对齐，便于与 YOLO 对比。",
        "",
        "## 一、模型",
        "",
        "- **检测器**：Faster R-CNN，ResNet50-FPN backbone",
        "- **输入**：6 通道（IR RGB + Visible RGB，与 `ultralytics/data/base.py` 拼接顺序一致）",
        f"- **类别数 nc**：{data_cfg.get('nc', '?')}，前景标签 1..K（torchvision 约定）",
        f"- **类名**：{', '.join(names) if names else '（见 data.yaml）'}",
        "",
        "## 二、训练参数摘要",
        "",
        "| 参数 | 值 |",
        "|------|-----|",
        f"| data | {args_ns.data} |",
        f"| epochs | {args_ns.epochs} |",
        f"| batch | {args_ns.batch} |",
        f"| imgsz (min/max transform) | {args_ns.imgsz} |",
        f"| lr0 | {args_ns.lr0} |",
        f"| momentum | {args_ns.momentum} |",
        f"| weight_decay | {args_ns.weight_decay} |",
        f"| workers | {args_ns.workers} |",
        f"| seed | {args_ns.seed} |",
        f"| val_each_epoch | {args_ns.val_each_epoch} |",
        "",
        "## 三、启动命令",
        "",
        "```bash",
        "cd /root/yolo-multimodal_main",
        "export PYTHONPATH=/root/yolo-multimodal_main",
        f"/opt/py38/bin/python3 -m faster_rcnn_multimodal.train \\",
        f"  --data {args_ns.data} --epochs {args_ns.epochs} --batch {args_ns.batch} \\",
        f"  --imgsz {args_ns.imgsz} --project {args_ns.project} --name {args_ns.name}",
        "```",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def train_one_epoch(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    loader: DataLoader,
    device: torch.device,
    scaler: Optional[torch.cuda.amp.GradScaler],
) -> Dict[str, float]:
    model.train()
    acc = {k: 0.0 for k in ("box", "cls", "dfl", "n")}
    for images, targets in loader:
        images = [im.to(device) for im in images]
        targets = [{k: v.to(device) for k, v in t.items() if k != "image_id"} for t in targets]

        optimizer.zero_grad(set_to_none=True)
        if scaler is not None:
            with torch.cuda.amp.autocast():
                loss_dict = model(images, targets)
                losses = sum(loss_dict.values())
            scaler.scale(losses).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss_dict = model(images, targets)
            losses = sum(loss_dict.values())
            losses.backward()
            optimizer.step()

        b, c, d = _loss_dict_to_yolo_row(loss_dict)
        acc["box"] += b
        acc["cls"] += c
        acc["dfl"] += d
        acc["n"] += 1.0

    n = max(acc["n"], 1.0)
    return {"train/box_loss": acc["box"] / n, "train/cls_loss": acc["cls"] / n, "train/dfl_loss": acc["dfl"] / n}


def validate_losses(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> Dict[str, float]:
    model.train()
    acc = {"box": 0.0, "cls": 0.0, "n": 0.0}
    with torch.no_grad():
        for images, targets in loader:
            images = [im.to(device) for im in images]
            targets = [{k: v.to(device) for k, v in t.items() if k != "image_id"} for t in targets]
            loss_dict = model(images, targets)
            b, c, _ = _loss_dict_to_yolo_row(loss_dict)
            acc["box"] += b
            acc["cls"] += c
            acc["n"] += 1.0
    n = max(acc["n"], 1.0)
    return {"val/box_loss": acc["box"] / n, "val/cls_loss": acc["cls"] / n, "val/dfl_loss": 0.0}


def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Faster R-CNN 6ch 训练（runs 对齐输出）")
    p.add_argument("--data", type=str, default="data.yaml")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--imgsz", type=int, default=512, help="GeneralizedRCNNTransform min_size / max_size")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--project", type=str, default="runs/baseline_frcnn")
    p.add_argument("--name", type=str, default="frcnn_rgbir")
    p.add_argument("--exist-ok", action="store_true")
    p.add_argument("--lr0", type=float, default=0.005)
    p.add_argument("--lrf", type=float, default=0.01, help="末段 LR = lr0 * lrf（与 YOLO args 字段对齐）")
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--warmup_epochs", type=int, default=3)
    p.add_argument(
        "--patience",
        type=int,
        default=100,
        help="若满足 0 < patience < epochs：按 metrics/mAP50(B) 早停（每 epoch 验证）；否则不占位早停（默认仍只在最后一轮验证，除非 --val-each-epoch）",
    )
    p.add_argument(
        "--no-pretrained-detection",
        action="store_true",
        help="不从 COCO 预训练加载 RPN/ROI 头（仅随机初始化检测头；backbone 仍可用 ImageNet）",
    )
    p.add_argument("--val-each-epoch", action="store_true", help="每轮算 mAP（慢）；默认仅最后一轮验证（对齐 baseline CSV 形态）")
    p.add_argument("--amp", action="store_true")
    p.add_argument("--fraction", type=float, default=1.0, help="仅用部分训练图（0~1），用于冒烟测试")
    p.add_argument(
        "--arch",
        type=str,
        default="resnet50_6ch",
        choices=("resnet50_6ch", "dual_deform_c3k2_wt_l2"),
        help="resnet50_6ch: 单骨干 6 通道 early fusion；dual_deform_c3k2_wt_l2: 与 c3k2_wt_l2 yaml 一致的双支路+Deform+FPN+FRCNN",
    )
    p.add_argument(
        "--yolo-yaml",
        type=str,
        default="improve_multimodal/yolo11/ablation/yolo11-rgbir-c3k2-wt-l2.yaml",
        help="仅 arch=dual_deform_c3k2_wt_l2 时使用（相对项目根或绝对路径）",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="从 save_dir/weights/last.pth 与 results.csv 末行继续（不覆盖 CSV 表头与历史行；优化器重新创建）",
    )
    return p.parse_args(argv)


def main(argv: List[str] | None = None) -> int:
    args = parse_args(argv)
    _set_seed(args.seed)

    data_path = (_ROOT / args.data).resolve() if not Path(args.data).is_absolute() else Path(args.data)
    data_cfg, root = load_data_yaml(data_path)
    nc = int(data_cfg.get("nc", 0))
    if nc <= 0:
        raise ValueError("data.yaml 需要有效 nc")

    train_im, train_lb = resolve_split_paths(data_cfg, root, "train")
    val_im, val_lb = resolve_split_paths(data_cfg, root, "val")
    if args.fraction < 1.0:
        n = max(1, int(len(train_im) * args.fraction))
        train_im, train_lb = train_im[:n], train_lb[:n]
        n_val = max(1, int(len(val_im) * args.fraction))
        val_im, val_lb = val_im[:n_val], val_lb[:n_val]

    save_dir = _ROOT / args.project / args.name
    if save_dir.exists() and not args.exist_ok:
        raise FileExistsError(f"{save_dir} 已存在，请加 --exist-ok")
    save_dir.mkdir(parents=True, exist_ok=True)
    weights_dir = save_dir / "weights"
    weights_dir.mkdir(exist_ok=True)
    try:
        save_dir_str = str(save_dir.relative_to(_ROOT))
    except ValueError:
        save_dir_str = str(save_dir)

    _write_args_yaml(save_dir, args, data_cfg, save_dir_str)
    csv_path = save_dir / "results.csv"
    tag = "[FRCNN-dual-deform]" if args.arch == "dual_deform_c3k2_wt_l2" else "[FRCNN]"
    last_ckpt = weights_dir / "last.pth"
    start_epoch = 1
    t_prev = 0.0
    if getattr(args, "resume", False):
        if not last_ckpt.exists():
            raise FileNotFoundError(f"--resume 需要 {last_ckpt}")
        last_ep, t_prev = _read_last_epoch_time_from_csv(csv_path)
        start_epoch = last_ep + 1
        if start_epoch > args.epochs:
            print(f"[resume] 已完成 {last_ep}/{args.epochs}，无需继续。")
            return 0
        _append_train_log(
            save_dir,
            f"{tag} RESUME from epoch {start_epoch} (csv last={last_ep}) save_dir={save_dir} arch={args.arch}",
        )
    else:
        _write_results_header(csv_path)
        _append_train_log(save_dir, f"{tag} save_dir={save_dir} nc={nc} arch={args.arch} epochs={args.epochs} batch={args.batch}")

    device = torch.device(args.device)
    if args.arch == "dual_deform_c3k2_wt_l2":
        yp = Path(args.yolo_yaml)
        if not yp.is_absolute():
            yp = _ROOT / yp
        model = build_faster_rcnn_dual_deform_c3k2_wt_l2(nc, yaml_path=yp, min_size=args.imgsz, max_size=args.imgsz)
    else:
        pretrained_det = not getattr(args, "no_pretrained_detection", False)
        model = build_faster_rcnn_resnet50_fpn_6ch(
            nc,
            pretrained_detection=pretrained_det,
            min_size=args.imgsz,
            max_size=args.imgsz,
        )
    model.to(device)
    if getattr(args, "resume", False):
        state = torch.load(last_ckpt, map_location=device)
        model.load_state_dict(state)

    ds_tr = MultimodalSixChannelDataset(train_im, train_lb, augment_hflip=True, seed=args.seed)
    ds_va = MultimodalSixChannelDataset(val_im, val_lb, augment_hflip=False, seed=args.seed)
    dl_tr = DataLoader(
        ds_tr,
        batch_size=args.batch,
        shuffle=True,
        num_workers=args.workers,
        collate_fn=collate_fn,
        pin_memory=device.type == "cuda",
    )
    dl_va = DataLoader(
        ds_va,
        batch_size=1,
        shuffle=False,
        num_workers=args.workers,
        collate_fn=collate_fn,
        pin_memory=device.type == "cuda",
    )

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=args.lr0, momentum=args.momentum, weight_decay=args.weight_decay)
    scaler = torch.cuda.amp.GradScaler() if args.amp and device.type == "cuda" else None

    t0 = time.time() - (t_prev if getattr(args, "resume", False) else 0.0)
    best_map = _best_map50_from_csv(csv_path) if getattr(args, "resume", False) else -1.0
    early_stop = 0 < int(args.patience) < int(args.epochs)
    epochs_no_improve = 0
    for epoch in range(start_epoch, args.epochs + 1):
        if epoch <= args.warmup_epochs:
            lr = args.lr0 * float(epoch) / float(max(args.warmup_epochs, 1))
        else:
            denom = max(args.epochs - args.warmup_epochs, 1)
            t = float(epoch - args.warmup_epochs) / float(denom)
            lr = args.lr0 * ((1.0 - t) + t * float(args.lrf))
        for g in optimizer.param_groups:
            g["lr"] = lr

        tr = train_one_epoch(model, optimizer, dl_tr, device, scaler)
        lr = optimizer.param_groups[0]["lr"]

        is_last = epoch == args.epochs
        run_val = bool(args.val_each_epoch or is_last or early_stop)
        if run_val:
            vloss = validate_losses(model, dl_va, device)
            m50, m5095, prec, rec = evaluate_dataset_map(model, dl_va, device, nc)
            if m50 > best_map:
                best_map = m50
                epochs_no_improve = 0
                torch.save(model.state_dict(), weights_dir / "best.pth")
            else:
                epochs_no_improve += 1
            torch.save(model.state_dict(), weights_dir / "last.pth")
        else:
            vloss = {"val/box_loss": 0.0, "val/cls_loss": 0.0, "val/dfl_loss": 0.0}
            m50 = m5095 = prec = rec = 0.0

        t_accum = time.time() - t0
        _append_results_row(
            csv_path,
            epoch,
            t_accum,
            tr["train/box_loss"],
            tr["train/cls_loss"],
            tr["train/dfl_loss"],
            prec,
            rec,
            m50,
            m5095,
            vloss["val/box_loss"],
            vloss["val/cls_loss"],
            vloss["val/dfl_loss"],
            lr,
        )
        _append_train_log(
            save_dir,
            f"epoch={epoch} train_box={tr['train/box_loss']:.4f} train_cls={tr['train/cls_loss']:.4f} "
            f"mAP50={m50:.4f} mAP50-95={m5095:.4f} lr={lr:.6g}",
        )
        if early_stop and run_val and epochs_no_improve >= int(args.patience):
            _append_train_log(
                save_dir,
                f"{tag} early_stop epoch={epoch} patience={args.patience} epochs_no_improve={epochs_no_improve} "
                f"best_metrics/mAP50(B)={best_map:.5f}",
            )
            print(f"Early stop at epoch {epoch} (patience={args.patience}) best mAP50={best_map:.5f}")
            break
        if device.type == "cuda":
            torch.cuda.empty_cache()

    _write_architecture_doc(save_dir, data_cfg, args)
    _append_train_log(save_dir, f"{tag} done.")
    print(f"Finished. Artifacts under {save_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
