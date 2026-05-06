from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from faster_rcnn_multimodal.data_yaml import ir_path_from_rgb


def _yolo_to_xyxy(
    labels: np.ndarray, w: int, h: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """YOLO 归一化 cxcywh -> xyxy 像素坐标；labels 列为 [cls, cx, cy, bw, bh]。"""
    if labels.size == 0:
        return torch.zeros((0, 4), dtype=torch.float32), torch.zeros((0,), dtype=torch.int64)
    cls = labels[:, 0].astype(np.int64)
    cx, cy, bw, bh = labels[:, 1], labels[:, 2], labels[:, 3], labels[:, 4]
    x1 = (cx - bw / 2.0) * w
    y1 = (cy - bh / 2.0) * h
    x2 = (cx + bw / 2.0) * w
    y2 = (cy + bh / 2.0) * h
    x1 = np.clip(x1, 0, w - 1)
    y1 = np.clip(y1, 0, h - 1)
    x2 = np.clip(x2, 0, w - 1)
    y2 = np.clip(y2, 0, h - 1)
    boxes = np.stack([x1, y1, x2, y2], axis=1).astype(np.float32)
    # torchvision FasterRCNN: 前景类为 1..K
    t_labels = torch.from_numpy(cls + 1).to(torch.int64)
    t_boxes = torch.from_numpy(boxes)
    return t_boxes, t_labels


class MultimodalSixChannelDataset(Dataset):
    """RGB 在 data.yaml 的 images/{split}，IR 在 image/{split}（与 Ultralytics 一致）。"""

    def __init__(
        self,
        rgb_paths: List[Path],
        label_paths: List[Path],
        augment_hflip: bool = False,
        seed: int = 0,
    ):
        assert len(rgb_paths) == len(label_paths)
        self.rgb_paths = rgb_paths
        self.label_paths = label_paths
        self.augment_hflip = augment_hflip
        self._rng = np.random.RandomState(seed)

    def __len__(self) -> int:
        return len(self.rgb_paths)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        rgb_p = self.rgb_paths[index]
        ir_p = ir_path_from_rgb(rgb_p)
        lb_p = self.label_paths[index]

        vis_bgr = cv2.imread(str(rgb_p), cv2.IMREAD_COLOR)
        ir_bgr = cv2.imread(str(ir_p), cv2.IMREAD_COLOR)
        if vis_bgr is None:
            raise FileNotFoundError(rgb_p)
        if ir_bgr is None:
            raise FileNotFoundError(ir_p)
        if ir_bgr.shape[:2] != vis_bgr.shape[:2]:
            ir_bgr = cv2.resize(ir_bgr, (vis_bgr.shape[1], vis_bgr.shape[0]), interpolation=cv2.INTER_LINEAR)

        h, w = vis_bgr.shape[:2]
        ir_rgb = cv2.cvtColor(ir_bgr, cv2.COLOR_BGR2RGB)
        vis_rgb = cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2RGB)
        # 与 base.py merge((ir, vis)) 的通道顺序一致：先 IR 三通道，后可见光三通道
        hwc = np.concatenate([ir_rgb, vis_rgb], axis=-1)

        if self.augment_hflip and self._rng.rand() < 0.5:
            hwc = np.ascontiguousarray(hwc[:, ::-1, :])
            flip_w = True
        else:
            flip_w = False

        img = torch.from_numpy(hwc).permute(2, 0, 1).float() / 255.0

        raw = np.loadtxt(str(lb_p), ndmin=2)
        if raw.size == 0:
            labels = np.zeros((0, 5), dtype=np.float32)
        else:
            labels = raw.reshape(-1, 5).astype(np.float32)

        boxes, t_labels = _yolo_to_xyxy(labels, w, h)
        if flip_w:
            x1, y1, x2, y2 = boxes.unbind(dim=1)
            boxes = torch.stack([w - 1.0 - x2, y1, w - 1.0 - x1, y2], dim=1)

        if boxes.numel() > 0:
            boxes[:, 0::2] = boxes[:, 0::2].clamp(0.0, float(w - 1))
            boxes[:, 1::2] = boxes[:, 1::2].clamp(0.0, float(h - 1))
            boxes[:, 2] = torch.maximum(boxes[:, 2], boxes[:, 0] + 1.0)
            boxes[:, 3] = torch.maximum(boxes[:, 3], boxes[:, 1] + 1.0)

        target = {"boxes": boxes, "labels": t_labels, "image_id": torch.tensor([index])}
        return img, target


def collate_fn(batch: List[Tuple[torch.Tensor, Dict[str, torch.Tensor]]]):
    images = [b[0] for b in batch]
    targets = [b[1] for b in batch]
    return images, targets
