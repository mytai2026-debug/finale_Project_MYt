"""与 COCO 风格一致的 mAP50 / mAP50-95（无 pycocotools 依赖）。"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch import Tensor


def box_iou_xyxy(boxes1: Tensor, boxes2: Tensor) -> Tensor:
    """boxes1: [N,4], boxes2: [M,4] -> [N,M] IoU."""
    if boxes1.numel() == 0 or boxes2.numel() == 0:
        return boxes1.new_zeros((boxes1.shape[0], boxes2.shape[0]))
    x11, y11, x12, y12 = boxes1.unbind(dim=1)
    x21, y21, x22, y22 = boxes2.unbind(dim=1)
    inter_x1 = torch.maximum(x11[:, None], x21[None, :])
    inter_y1 = torch.maximum(y11[:, None], y21[None, :])
    inter_x2 = torch.minimum(x12[:, None], x22[None, :])
    inter_y2 = torch.minimum(y12[:, None], y22[None, :])
    inter_w = (inter_x2 - inter_x1).clamp(min=0)
    inter_h = (inter_y2 - inter_y1).clamp(min=0)
    inter = inter_w * inter_h
    a1 = (x12 - x11).clamp(min=0) * (y12 - y11).clamp(min=0)
    a2 = (x22 - x21).clamp(min=0) * (y22 - y21).clamp(min=0)
    union = a1[:, None] + a2[None, :] - inter
    return inter / union.clamp(min=1e-6)


def _ap_from_pr(rec: np.ndarray, prec: np.ndarray) -> float:
    """COCO 101 点插值 AP。"""
    if rec.size == 0:
        return 0.0
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([0.0], prec, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    ap = 0.0
    for t in np.linspace(0, 1, 101):
        mask = mrec >= t
        if np.any(mask):
            ap += np.max(mpre[mask]) / 101.0
    return float(ap)


def _ap50_for_class(
    detections: List[Tuple[int, float, np.ndarray]],
    gt_by_img: Dict[int, np.ndarray],
    iou_thr: float,
) -> Tuple[float, int, int, int]:
    """
    单类、单 IoU 阈值 AP。
    同时返回 (tp25, pred25, total_gt) 用于在 conf>=0.25 下估计 P/R。
    """
    total_gt = sum(g.shape[0] for g in gt_by_img.values())
    dets = sorted(detections, key=lambda x: -x[1])
    if total_gt == 0:
        return 0.0, 0, len(dets), 0

    tp = np.zeros(len(dets))
    fp = np.zeros(len(dets))
    matched: Dict[int, List[bool]] = {iid: [False] * gt_by_img[iid].shape[0] for iid in gt_by_img}

    for i, (img_id, _score, box) in enumerate(dets):
        if img_id not in gt_by_img or gt_by_img[img_id].shape[0] == 0:
            fp[i] = 1
            continue
        gt_boxes = torch.from_numpy(gt_by_img[img_id]).float()
        b = torch.from_numpy(box[None, :]).float()
        ious = box_iou_xyxy(b, gt_boxes)[0].numpy()
        j = int(np.argmax(ious))
        if ious[j] >= iou_thr and not matched[img_id][j]:
            tp[i] = 1
            matched[img_id][j] = True
        else:
            fp[i] = 1

    tp_c = np.cumsum(tp)
    fp_c = np.cumsum(fp)
    rec = tp_c / total_gt
    prec = tp_c / np.maximum(tp_c + fp_c, 1e-9)
    ap = _ap_from_pr(rec, prec)

    scores = np.array([d[1] for d in dets])
    mask25 = scores >= 0.25
    tp25 = int(tp[mask25].sum())
    pred25 = int(mask25.sum())
    return ap, tp25, pred25, total_gt


def evaluate_dataset_map(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    num_foreground_classes: int,
) -> Tuple[float, float, float, float]:
    """
    返回 (mAP50, mAP50_95, precision, recall)。
    P/R：各类在 IoU=0.5、score>=0.25 下宏平均。
    """
    model.eval()
    iou_thresholds = np.arange(0.5, 1.0, 0.05)

    dets_by_class: Dict[int, List[Tuple[int, float, np.ndarray]]] = defaultdict(list)
    gt_by_class_img: Dict[int, Dict[int, List[np.ndarray]]] = defaultdict(lambda: defaultdict(list))

    with torch.no_grad():
        for images, targets in loader:
            images = [im.to(device) for im in images]
            outs = model(images)
            for tgt, det in zip(targets, outs):
                img_id = int(tgt["image_id"][0].item())
                boxes = det["boxes"].cpu()
                scores = det["scores"].cpu().numpy()
                labels = det["labels"].cpu().numpy()
                for k in range(len(labels)):
                    c = int(labels[k])
                    if 1 <= c <= num_foreground_classes:
                        dets_by_class[c].append((img_id, float(scores[k]), boxes[k].numpy()))

                gboxes = tgt["boxes"].cpu().numpy()
                glabels = tgt["labels"].cpu().numpy()
                for j in range(gboxes.shape[0]):
                    c = int(glabels[j])
                    if 1 <= c <= num_foreground_classes:
                        gt_by_class_img[c][img_id].append(gboxes[j])

    aps50: List[float] = []
    aps5095: List[float] = []
    precs: List[float] = []
    recs: List[float] = []

    for c in range(1, num_foreground_classes + 1):
        dets_c = dets_by_class[c]
        gt_img_lists = gt_by_class_img[c]
        gt_by_img: Dict[int, np.ndarray] = {}
        for iid, lst in gt_img_lists.items():
            gt_by_img[iid] = np.stack(lst, axis=0).astype(np.float32)

        ap50, tp25, pred25, tgt_n = _ap50_for_class(dets_c, gt_by_img, 0.5)
        aps50.append(ap50)
        ap_thr_vals = []
        for thr in iou_thresholds:
            ap_t, _, _, _ = _ap50_for_class(dets_c, gt_by_img, float(thr))
            ap_thr_vals.append(ap_t)
        aps5095.append(float(np.mean(ap_thr_vals)))

        precs.append((tp25 / pred25) if pred25 > 0 else 0.0)
        recs.append((tp25 / tgt_n) if tgt_n > 0 else 0.0)

    map50 = float(np.mean(aps50)) if aps50 else 0.0
    map5095 = float(np.mean(aps5095)) if aps5095 else 0.0
    prec = float(np.mean(precs)) if precs else 0.0
    rec = float(np.mean(recs)) if recs else 0.0
    return map50, map5095, prec, rec
