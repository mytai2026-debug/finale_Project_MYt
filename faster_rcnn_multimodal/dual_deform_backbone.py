# Dual-branch RGB/IR backbone + Deform fusion (layers 0–24 of yolo11-rgbir-c3k2-wt-l2.yaml)
# for Faster R-CNN FPN. Same modules / graph as Ultralytics DetectionModel up to four fusion outputs.
from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import List, Set

import torch
import torch.nn as nn

from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.faster_rcnn import FasterRCNN
from torchvision.models.detection.transform import GeneralizedRCNNTransform
from torchvision.ops.feature_pyramid_network import FeaturePyramidNetwork


def _forward_yolo_graph(layers: nn.ModuleList, save: Set[int], x: torch.Tensor) -> List:
    """Mirror BaseModel._predict_once through first ``len(layers)`` modules."""
    y: List = []
    for m in layers:
        if m.f != -1:
            x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
        x = m(x)
        y.append(x if m.i in save else None)
    return y


class DualDeformC3k2WTL2Inner(nn.Module):
    """
    YOLO yaml backbone through four ``DeformScaledDotTransformerFusionBlockLocal`` outputs.
    Forward: [B,6,H,W] (IR first 3ch, RGB last 3ch, same as ``MultimodalSixChannelDataset``).
    Returns OrderedDict stride 4/8/16/32 features with keys '0'..'3' and channels 64,128,128,256 (scale n).
    """

    def __init__(self, yaml_path: str | Path, *, ch: int = 6, nc: int = 3, verbose: bool = False):
        super().__init__()
        from ultralytics.nn.tasks import DetectionModel

        det = DetectionModel(str(yaml_path), ch=ch, nc=nc, verbose=verbose)
        self.layers = nn.ModuleList([det.model[i] for i in range(25)])
        self.save: Set[int] = set(det.save)

    def forward(self, x: torch.Tensor) -> OrderedDict[str, torch.Tensor]:
        y = _forward_yolo_graph(self.layers, self.save, x)
        return OrderedDict(
            [
                ("0", y[21]),
                ("1", y[22]),
                ("2", y[23]),
                ("3", y[24]),
            ]
        )


class DualDeformFPNBackbone(nn.Module):
    """Inner dual-branch + Deform features, then torchvision ``FeaturePyramidNetwork`` to 256-D levels."""

    def __init__(
        self,
        yaml_path: str | Path,
        *,
        ch: int = 6,
        nc: int = 3,
        in_channels_list=None,
        out_channels: int = 256,
        verbose: bool = False,
    ):
        super().__init__()
        self.body = DualDeformC3k2WTL2Inner(yaml_path, ch=ch, nc=nc, verbose=verbose)
        if in_channels_list is None:
            in_channels_list = [64, 128, 128, 256]
        self.fpn = FeaturePyramidNetwork(in_channels_list, out_channels)
        self.out_channels = out_channels

    def forward(self, x: torch.Tensor) -> OrderedDict[str, torch.Tensor]:
        return self.fpn(self.body(x))


def build_faster_rcnn_dual_deform_c3k2_wt_l2(
    num_foreground_classes: int,
    *,
    yaml_path: str | Path | None = None,
    min_size: int = 512,
    max_size: int = 512,
    ch: int = 6,
) -> nn.Module:
    """Faster R-CNN with dual-branch + Deform fusion backbone (no COCO detection pretrain on custom body)."""
    _root = Path(__file__).resolve().parents[1]
    if yaml_path is None:
        yaml_path = _root / "improve_multimodal/yolo11/ablation/yolo11-rgbir-c3k2-wt-l2.yaml"
    nc_yaml = num_foreground_classes
    backbone = DualDeformFPNBackbone(yaml_path, ch=ch, nc=nc_yaml, verbose=False)
    num_classes = num_foreground_classes + 1

    image_mean = [0.485, 0.456, 0.406] * 2
    image_std = [0.229, 0.224, 0.225] * 2

    # Four FPN levels (no extra maxpool level): RPN anchors must match feature map count.
    anchor_generator = AnchorGenerator(
        sizes=((32,), (64,), (128,), (256,)),
        aspect_ratios=((0.5, 1.0, 2.0),) * 4,
    )
    # 较 torchvision 默认更小的 RPN/ROI 批采样，降低显存峰值（多任务共卡时预防 OOM）
    model = FasterRCNN(
        backbone,
        num_classes=num_classes,
        min_size=min_size,
        max_size=max_size,
        image_mean=image_mean,
        image_std=image_std,
        rpn_anchor_generator=anchor_generator,
        rpn_batch_size_per_image=128,
        box_batch_size_per_image=256,
    )
    model.transform = GeneralizedRCNNTransform(
        min_size=min_size,
        max_size=max_size,
        image_mean=image_mean,
        image_std=image_std,
    )
    return model
