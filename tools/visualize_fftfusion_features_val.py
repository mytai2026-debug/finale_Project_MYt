#!/usr/bin/env python3
"""
Visualize feature maps after FFTFusion layers using YOLO val dataloader.

This script runs a few batches from the validation split and saves:
- input RGB and IR images
- per-FFTFusion output activation heatmaps (channel-reduced)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch


def _to_uint8_img(x01: np.ndarray) -> np.ndarray:
    x01 = np.clip(x01, 0.0, 1.0)
    return (x01 * 255.0 + 0.5).astype(np.uint8)


def _reduce_feature_map(feat: torch.Tensor, reduce: str) -> torch.Tensor:
    # feat: (B, C, H, W) -> (B, H, W)
    if reduce == "mean":
        return feat.mean(dim=1)
    if reduce == "max":
        return feat.amax(dim=1)
    raise ValueError(f"Unsupported reduce='{reduce}', expected 'mean' or 'max'.")


def _norm_per_image(m: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    # m: (B, H, W) -> (B, H, W) normalized to 0..1 per image
    b = m.shape[0]
    m2 = m.view(b, -1)
    mn = m2.min(dim=1).values.view(b, 1, 1)
    mx = m2.max(dim=1).values.view(b, 1, 1)
    return (m - mn) / (mx - mn + eps)


def main() -> int:
    parser = argparse.ArgumentParser(description="Visualize FFTFusion feature maps in val mode.")
    parser.add_argument("--weights", default="runs/ablation/fft/weights/best.pt")
    parser.add_argument("--data", default="data.yaml")
    parser.add_argument("--imgsz", type=int, default=512)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--max-batches", type=int, default=3)
    parser.add_argument("--reduce", choices=("mean", "max"), default="mean")
    parser.add_argument("--upscale", type=int, default=512, help="Resize heatmaps to this size (square).")
    parser.add_argument("--outdir", default="runs/ablation/fft/fftfusion_feature_vis")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    import cv2  # local import: avoid hard-failing if environment differs
    from ultralytics import YOLO
    from ultralytics.data.utils import check_det_dataset
    from ultralytics.models.yolo.detect.val import DetectionValidator
    from ultralytics.nn.AddModules.FFTFusion import FFTFusion
    from ultralytics.utils.torch_utils import select_device

    device = select_device(args.device, args.batch)

    yolo = YOLO(args.weights)
    model = yolo.model
    model.to(device).eval()

    # Build val dataloader (same as val mode)
    data_dict = check_det_dataset(args.data)
    v = DetectionValidator(
        args=dict(
            data=args.data,
            split="val",
            imgsz=args.imgsz,
            batch=args.batch,
            workers=args.workers,
            device=str(args.device),
            half=False,
            rect=False,
            cache=False,
            fraction=1.0,
            task="detect",
            ch=6,  # critical for RGB-IR (dataset merges IR when ch>3)
            plots=False,
        )
    )
    v.data = data_dict
    v.device = device
    v.stride = int(getattr(model, "stride", torch.tensor([32])).max().item())
    dataloader = v.get_dataloader(v.data.get("val"), args.batch)

    # Register hooks on FFTFusion modules
    captured: dict[str, torch.Tensor] = {}
    hooks = []
    for name, m in model.named_modules():
        if isinstance(m, FFTFusion):
            def _make_hook(layer_name: str):
                def _hook(_module, _inputs, output):
                    # output: (B,C,H,W)
                    captured[layer_name] = output.detach()
                return _hook
            hooks.append(m.register_forward_hook(_make_hook(name)))

    if not hooks:
        raise RuntimeError("No FFTFusion modules found in the loaded model.")

    with torch.inference_mode():
        for bi, batch in enumerate(dataloader):
            if bi >= args.max_batches:
                break

            batch = v.preprocess(batch)
            imgs = batch["img"]  # (B, 6, H, W) float 0..1

            captured.clear()
            _ = model(imgs)

            bdir = outdir / f"batch_{bi:03d}"
            bdir.mkdir(parents=True, exist_ok=True)

            # Save input RGB/IR (first image in batch)
            rgb = imgs[0, :3].detach().cpu().numpy().transpose(1, 2, 0)  # HWC
            ir = imgs[0, 3:6].detach().cpu().numpy().transpose(1, 2, 0)
            cv2.imwrite(str(bdir / "input_rgb.png"), _to_uint8_img(rgb))  # BGR as loaded by cv2 pipeline
            if imgs.shape[1] > 3:
                cv2.imwrite(str(bdir / "input_ir.png"), _to_uint8_img(ir))

            # Save FFTFusion feature maps
            for li, (lname, feat) in enumerate(sorted(captured.items(), key=lambda x: x[0])):
                # (B,C,H,W) -> (B,H,W) -> normalize -> uint8
                m = _reduce_feature_map(feat, args.reduce)
                m = _norm_per_image(m)[0].cpu().numpy()  # first image
                m8 = (m * 255.0 + 0.5).astype(np.uint8)
                heat = cv2.applyColorMap(m8, cv2.COLORMAP_JET)
                if args.upscale and args.upscale > 0 and (heat.shape[0] != args.upscale or heat.shape[1] != args.upscale):
                    heat = cv2.resize(heat, (args.upscale, args.upscale), interpolation=cv2.INTER_NEAREST)
                cv2.imwrite(str(bdir / f"fftfusion_{li:02d}_{lname.replace('.', '_')}_{args.reduce}.png"), heat)

            # Also dump layer list for traceability
            (bdir / "layers.txt").write_text("\n".join(sorted(captured.keys())) + "\n", encoding="utf-8")

    for h in hooks:
        h.remove()

    print(f"[OK] Saved FFTFusion feature visualizations to: {outdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

