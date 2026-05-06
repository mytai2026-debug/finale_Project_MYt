#!/usr/bin/env bash
# 双支路 + Deform + C3k2_WT_L2 FRCNN：与 tools/run_frcnn_automation.py / c3k2_wt_l2 对齐
# - data.yaml, imgsz=512, workers=2, seed=0, batch=8（与 baseline 自动化及 c3k2_wt_l2 args 一致）
# - smoke：epochs=1, fraction=0.02（与 run_frcnn_automation --smoke 一致）
# - full：epochs=100, fraction=1.0
# 每阶段前可等待空闲显存（默认不等待；设 MIN_FREE_MIB>0 即排队）
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT"

MIN_FREE_MIB="${MIN_FREE_MIB:-0}"
POLL_SEC="${POLL_SEC:-60}"
DEVICE="${DEVICE:-cuda}"
YOLO_YAML="${YOLO_YAML:-improve_multimodal/yolo11/ablation/yolo11-rgbir-c3k2-wt-l2.yaml}"
# 与 run_frcnn_automation 默认一致
BATCH="${BATCH:-8}"

wait_for_gpu() {
  if [[ "${MIN_FREE_MIB}" -le 0 ]]; then
    return 0
  fi
  echo "[iterate] 等待 GPU 空闲显存 >= ${MIN_FREE_MIB} MiB（每 ${POLL_SEC}s）..."
  while true; do
    if ! command -v nvidia-smi &>/dev/null; then
      echo "[iterate] 无 nvidia-smi，跳过等待。"
      return 0
    fi
    free_mib="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')"
    if [[ "${free_mib}" =~ ^[0-9]+$ ]] && [[ "${free_mib}" -ge "${MIN_FREE_MIB}" ]]; then
      echo "[iterate] 空闲显存 ${free_mib} MiB，满足阈值。"
      return 0
    fi
    echo "[iterate] 空闲显存 ${free_mib:-?} MiB，${POLL_SEC}s 后再试..."
    sleep "${POLL_SEC}"
  done
}

run_smoke() {
  echo "========== Phase 1: SMOKE（dual_deform, fraction=0.02, epochs=1, batch=${BATCH}）=========="
  python3 -m faster_rcnn_multimodal.train \
    --arch dual_deform_c3k2_wt_l2 \
    --yolo-yaml "${YOLO_YAML}" \
    --data data.yaml \
    --epochs 1 \
    --fraction 0.02 \
    --batch "${BATCH}" \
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
  echo "========== Phase 2: FULL（100 ep, batch=${BATCH}, 与 automation/c3k2_wt_l2 对齐）=========="
  python3 -m faster_rcnn_multimodal.train \
    --arch dual_deform_c3k2_wt_l2 \
    --yolo-yaml "${YOLO_YAML}" \
    --data data.yaml \
    --epochs 100 \
    --fraction 1.0 \
    --batch "${BATCH}" \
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
    echo "环境变量: MIN_FREE_MIB POLL_SEC DEVICE YOLO_YAML BATCH（默认 8，与 run_frcnn_automation 一致）"
    exit 2
    ;;
esac

echo "[iterate] 完成。"
