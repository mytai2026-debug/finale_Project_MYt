#!/usr/bin/env bash
# 迭代：先 FRCNN 冒烟，显存满足后再全量训练；双支路 FRCNN 尚未接库时可仅跑本脚本（现有 faster_rcnn_multimodal）。
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT"

# 排队：仅当空闲显存 >= 阈值 (MiB) 才启动训练，避免与占用 GPU 的其他任务冲突
MIN_FREE_MIB="${MIN_FREE_MIB:-8000}"
POLL_SEC="${POLL_SEC:-60}"
DEVICE="${DEVICE:-cuda}"

wait_for_gpu() {
  echo "[iterate] Waiting until free GPU memory >= ${MIN_FREE_MIB} MiB (poll ${POLL_SEC}s)..."
  while true; do
    if ! command -v nvidia-smi &>/dev/null; then
      echo "[iterate] nvidia-smi not found; proceeding without wait."
      return 0
    fi
    free_mib="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')"
    if [[ "${free_mib}" =~ ^[0-9]+$ ]] && [[ "${free_mib}" -ge "${MIN_FREE_MIB}" ]]; then
      echo "[iterate] GPU free memory ${free_mib} MiB >= ${MIN_FREE_MIB}; starting."
      return 0
    fi
    echo "[iterate] GPU free memory now ${free_mib:-?} MiB; sleep ${POLL_SEC}s..."
    sleep "${POLL_SEC}"
  done
}

run_smoke() {
  echo "========== Phase 1: SMOKE (fraction 0.05, epochs 1, batch 2) =========="
  python3 -m faster_rcnn_multimodal.train \
    --data data.yaml \
    --epochs 1 \
    --fraction 0.05 \
    --batch 2 \
    --imgsz 512 \
    --workers 2 \
    --device "${DEVICE}" \
    --seed 0 \
    --project runs/iterate_frcnn \
    --name smoke_c3k2_align \
    --exist-ok \
    --val-each-epoch
}

run_full() {
  echo "========== Phase 2: FULL (align c3k2_wt_l2: 100 ep, batch 8, seed 0, no AMP) =========="
  python3 -m faster_rcnn_multimodal.train \
    --data data.yaml \
    --epochs 100 \
    --fraction 1.0 \
    --batch 8 \
    --imgsz 512 \
    --workers 2 \
    --device "${DEVICE}" \
    --seed 0 \
    --project runs/iterate_frcnn \
    --name full_c3k2_align \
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
    exit 2
    ;;
esac

echo "[iterate] Done."
