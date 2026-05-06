#!/usr/bin/env bash
# 双支路 + Deform 融合（与 yolo11-rgbir-c3k2-wt-l2 骨干 0–24 一致）+ Faster R-CNN
# 阶段：显存排队 -> 冒烟 -> 再排队 -> 全量（与 c3k2_wt_l2 对齐的 data/imgsz/seed/无 AMP；batch 略小以控显存）
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT"

MIN_FREE_MIB="${MIN_FREE_MIB:-10000}"
POLL_SEC="${POLL_SEC:-60}"
DEVICE="${DEVICE:-cuda}"
YOLO_YAML="${YOLO_YAML:-improve_multimodal/yolo11/ablation/yolo11-rgbir-c3k2-wt-l2.yaml}"
# 双支路+Deform+WT 显存显著高于 6ch ResNet；默认可用环境变量覆盖
SMOKE_BATCH="${SMOKE_BATCH:-1}"
FULL_BATCH="${FULL_BATCH:-2}"

wait_for_gpu() {
  echo "[iterate] 等待 GPU 空闲显存 >= ${MIN_FREE_MIB} MiB（每 ${POLL_SEC}s 检测）..."
  while true; do
    if ! command -v nvidia-smi &>/dev/null; then
      echo "[iterate] 无 nvidia-smi，直接继续。"
      return 0
    fi
    free_mib="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')"
    if [[ "${free_mib}" =~ ^[0-9]+$ ]] && [[ "${free_mib}" -ge "${MIN_FREE_MIB}" ]]; then
      echo "[iterate] 当前空闲显存 ${free_mib} MiB，满足阈值。"
      return 0
    fi
    echo "[iterate] 当前空闲显存 ${free_mib:-?} MiB，${POLL_SEC}s 后再试..."
    sleep "${POLL_SEC}"
  done
}

run_smoke() {
  echo "========== Phase 1: SMOKE（dual_deform_c3k2_wt_l2, fraction=0.05, epochs=1）=========="
  python3 -m faster_rcnn_multimodal.train \
    --arch dual_deform_c3k2_wt_l2 \
    --yolo-yaml "${YOLO_YAML}" \
    --data data.yaml \
    --epochs 1 \
    --fraction 0.05 \
    --batch "${SMOKE_BATCH}" \
    --imgsz 512 \
    --workers 2 \
    --device "${DEVICE}" \
    --seed 0 \
    --project runs/iterate_frcnn_dual_deform \
    --name smoke_c3k2_wt_l2_align \
    --exist-ok \
    --val-each-epoch
}

run_full() {
  echo "========== Phase 2: FULL（100 ep, batch=${FULL_BATCH}, 对齐 c3k2_wt_l2 协议）=========="
  python3 -m faster_rcnn_multimodal.train \
    --arch dual_deform_c3k2_wt_l2 \
    --yolo-yaml "${YOLO_YAML}" \
    --data data.yaml \
    --epochs 100 \
    --fraction 1.0 \
    --batch "${FULL_BATCH}" \
    --imgsz 512 \
    --workers 2 \
    --device "${DEVICE}" \
    --seed 0 \
    --project runs/iterate_frcnn_dual_deform \
    --name full_c3k2_wt_l2_align \
    --exist-ok \
    --val-each-epoch
}

phase="${1:-all}"
case "${phase}" in
  smoke)
    wait_for_gpu
    run_smoke
    ;;
  full)
    wait_for_gpu
    run_full
    ;;
  all)
    wait_for_gpu
    run_smoke
    wait_for_gpu
    run_full
    ;;
  *)
    echo "Usage: $0 [smoke|full|all]"
    echo "环境变量: MIN_FREE_MIB POLL_SEC DEVICE YOLO_YAML SMOKE_BATCH FULL_BATCH"
    exit 2
    ;;
esac

echo "[iterate] 完成。"
