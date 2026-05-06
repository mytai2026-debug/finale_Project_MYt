from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models.detection import fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.transform import GeneralizedRCNNTransform


def _patch_resnet_conv1_to_6ch(backbone: nn.Module) -> None:
    body = getattr(backbone, "body", None)
    if body is None or not hasattr(body, "conv1"):
        raise AttributeError("Expected backbone.body.conv1 on ResNet-FPN backbone")
    old: nn.Conv2d = body.conv1
    new = nn.Conv2d(
        6,
        old.out_channels,
        kernel_size=old.kernel_size,
        stride=old.stride,
        padding=old.padding,
        bias=old.bias is not None,
    )
    with torch.no_grad():
        w = old.weight.data
        new.weight[:, :3] = w
        new.weight[:, 3:] = w
        if old.bias is not None:
            new.bias.copy_(old.bias)
    body.conv1 = new


def build_faster_rcnn_resnet50_fpn_6ch(
    num_foreground_classes: int,
    *,
    pretrained_detection: bool = True,
    min_size: int = 512,
    max_size: int = 512,
) -> nn.Module:
    """num_foreground_classes 为不含背景的类别数（与 data.yaml 的 nc 一致）。"""
    num_classes = num_foreground_classes + 1
    if pretrained_detection:
        model = fasterrcnn_resnet50_fpn(weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT)
    else:
        model = fasterrcnn_resnet50_fpn(weights=None)

    _patch_resnet_conv1_to_6ch(model.backbone)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    mean = [0.485, 0.456, 0.406] * 2
    std = [0.229, 0.224, 0.225] * 2
    model.transform = GeneralizedRCNNTransform(
        min_size=min_size,
        max_size=max_size,
        image_mean=mean,
        image_std=std,
    )
    return model
