#!/usr/bin/env python3
"""Run signal-vision ablation experiments with unified settings.

Per design doc (deep_signal_vision_hybrid_scheme_zh.md):
- Signal modules use 0.1x Base LR (SignalAblationTrainer)
- degrees=0.0 to avoid rotation sensitivity in frequency domain

On macOS Apple Silicon: auto-uses MPS for faster training.
Example:
  ./.venv/bin/python tools/run_signal_ablation.py \
      --exp baseline lwd lwd_sgu full \
      --data data.yaml --epochs 100 --imgsz 512 --batch 8
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# MPS fallback for deformable fusion (grid_sample backward)
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

# Ensure project root is on path when run as script
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ultralytics import YOLO

from tools.signal_trainer import SignalAblationTrainer


EXPERIMENTS = {
    "baseline": "improve_multimodal/yolo11/ablation/yolo11-rgbir-baseline.yaml",
    # Neck：Concat 后 C3k2 → MixStructureBlock（MS-YOLOv11 MSB）
    "neck_msb": "improve_multimodal/yolo11/yolo11-rgbir-neck-msb.yaml",
    # 6 通道标准 YOLO11：单 Backbone、无自定义融合模块、Detect 仅 P3-P5（无 P2 头）
    "baseline_6ch": "improve_multimodal/yolo11/ablation/yolo11-rgbir-baseline-6ch-vanilla.yaml",
    "fft": "improve_multimodal/yolo11/ablation/yolo11-rgbir-fft.yaml",
    "c3k2_wt": "improve_multimodal/yolo11/ablation/yolo11-rgbir-c3k2-wt.yaml",
    "c3k2_wt_l2": "improve_multimodal/yolo11/ablation/yolo11-rgbir-c3k2-wt-l2.yaml",
    # 骨干 C3k2_WT_L2 + Neck MixStructureBlock（WT L2 与 MSB 同时启用）
    "wt_l2_neck_msb": "improve_multimodal/yolo11/ablation/yolo11-rgbir-wt-l2-neck-msb.yaml",
    "lwd": "improve_multimodal/yolo11/ablation/yolo11-rgbir-lwd.yaml",
    "lwd_hf": "improve_multimodal/yolo11/ablation/yolo11-rgbir-lwd-hf.yaml",
    "lwd_p2p3": "improve_multimodal/yolo11/ablation/yolo11-rgbir-lwd-p2p3.yaml",
    "lwd_p2p3_hf": "improve_multimodal/yolo11/ablation/yolo11-rgbir-lwd-p2p3-hf.yaml",
    # LWD 仅 P2：A 高频不并进 P2 头；B 高频并进 P2 头（配合 --lwd-ortho 启用 P/U 正则）
    "lwd_p2_nohf": "improve_multimodal/yolo11/ablation/yolo11-rgbir-lwd-p2-nohf.yaml",
    "lwd_p2_hfp2": "improve_multimodal/yolo11/ablation/yolo11-rgbir-lwd-p2-hfp2.yaml",
    "lwd_sgu": "improve_multimodal/yolo11/ablation/yolo11-rgbir-lwd-sgu.yaml",
    "full": "improve_multimodal/yolo11/mid-p2-G1-TAE.yaml",
    # 分阶段消融：单模块与两模块组合
    "phase_only": "improve_multimodal/yolo11/ablation/yolo11-rgbir-phase-only.yaml",
    "sgu_only": "improve_multimodal/yolo11/ablation/yolo11-rgbir-sgu-only.yaml",
    "hf_only": "improve_multimodal/yolo11/ablation/yolo11-rgbir-hf-only.yaml",
    "phase_sgu": "improve_multimodal/yolo11/ablation/yolo11-rgbir-phase-sgu.yaml",
    "lwd_phase": "improve_multimodal/yolo11/ablation/yolo11-rgbir-lwd-phase.yaml",
    # 单模态 baseline：纯 YOLO11 仅 RGB 3 通道，待确认后再训练
    "unimodal": "improve_multimodal/yolo11/ablation/yolo11-unimodal-rgb.yaml",
}


def run_one(exp: str, cfg: str, args: argparse.Namespace) -> None:
    save_name = f"{exp}_{args.tag}" if args.tag else exp
    model = YOLO(cfg)
    # 单模态 baseline：仅 RGB 3 通道，结果存到 runs/unimodal_baseline
    train_kw = dict(
        trainer=SignalAblationTrainer,
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        amp=args.amp,
        project=args.project,
        name=save_name,
        exist_ok=args.exist_ok,
        seed=args.seed,
        deterministic=args.deterministic,
        optimizer=args.optimizer,
        lr0=args.lr0,
        lrf=args.lrf,
        warmup_epochs=args.warmup_epochs,
        warmup_momentum=args.warmup_momentum,
        warmup_bias_lr=args.warmup_bias_lr,
        close_mosaic=args.close_mosaic,
        fraction=args.fraction,
        cos_lr=args.cos_lr,
        save_period=args.save_period,
        patience=args.patience if args.patience > 0 else 100,
        label_smoothing=args.label_smoothing,
        val=args.val,
        save=args.save,
        degrees=0.0,  # 频域对旋转敏感，按设计建议禁用旋转增强
        lwd_ortho=args.lwd_ortho,
    )
    if exp == "unimodal":
        train_kw["project"] = "runs/unimodal_baseline"
        train_kw["ch"] = 3  # 仅 RGB，数据加载不合并 IR
    model.train(**train_kw)


def main() -> int:
    parser = argparse.ArgumentParser(description="Unified runner for signal-vision ablations.")
    parser.add_argument("--exp", nargs="+", choices=sorted(EXPERIMENTS), required=True)
    parser.add_argument("--data", default="data.yaml")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=512)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default="", help="auto=mps/cuda/cpu, or specify e.g. mps, 0, cpu")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--project", default="runs/ablation_phased")
    parser.add_argument("--tag", default="")
    parser.add_argument("--exist-ok", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--deterministic", dest="deterministic", action="store_true")
    parser.add_argument("--no-deterministic", dest="deterministic", action="store_false")
    parser.set_defaults(deterministic=True)
    parser.add_argument("--optimizer", default="auto")
    parser.add_argument("--lr0", type=float, default=0.01)
    parser.add_argument("--lrf", type=float, default=0.01)
    parser.add_argument("--warmup-epochs", type=float, default=3.0)
    parser.add_argument("--warmup-momentum", type=float, default=0.8)
    parser.add_argument("--warmup-bias-lr", type=float, default=0.1)
    parser.add_argument("--close-mosaic", type=int, default=0)
    parser.add_argument("--fraction", type=float, default=1.0)
    parser.add_argument("--cos-lr", dest="cos_lr", action="store_true", help="use cosine LR schedule")
    parser.add_argument("--no-cos-lr", dest="cos_lr", action="store_false")
    parser.set_defaults(cos_lr=False)
    parser.add_argument("--save-period", type=int, default=-1, help="save checkpoint every N epochs (-1=only best/last)")
    parser.add_argument("--patience", type=int, default=0, help="early stopping patience (0=disable)")
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--val", action="store_true")
    parser.add_argument("--save", action="store_true")
    parser.add_argument(
        "--lwd-ortho",
        type=float,
        default=0.0,
        help="LWD: weight for soft P·U orthogonality penalty on LiftingScheme2D (0=disabled). Try 1e-4~1e-3.",
    )
    ns = parser.parse_args()

    # Guard data/config existence before training starts.
    data_cfg = Path(ns.data)
    if not data_cfg.exists():
        raise FileNotFoundError(f"missing data config: {data_cfg}")

    for exp in ns.exp:
        cfg = Path(EXPERIMENTS[exp])
        if not cfg.exists():
            raise FileNotFoundError(f"{exp}: missing config {cfg}")

    # Auto device: MPS (Apple Silicon) > CUDA > CPU
    if not ns.device:
        try:
            import torch
            if torch.backends.mps.is_available():
                ns.device = "mps"
            elif torch.cuda.is_available():
                ns.device = "0"
            else:
                ns.device = "cpu"
        except Exception:
            ns.device = "cpu"
        print(f"[DEVICE] {ns.device}")

    for exp in ns.exp:
        cfg = EXPERIMENTS[exp]
        print(f"[RUN] {exp} -> {cfg}")
        run_one(exp, cfg, ns)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
