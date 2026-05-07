#!/usr/bin/env bash
set -euo pipefail

# Usage examples:
#   CUDA_VISIBLE_DEVICES=0 bash run_few_shot.sh ETTh1 /data/wanganna/NIPS/datasets cuda:0
#   CUDA_VISIBLE_DEVICES=0 bash run_few_shot.sh Weather /data/wanganna/NIPS/datasets cuda:0

DATASET=${1:-Electricity}
DATA_ROOT=${2:-/data/wanganna/NIPS/datasets}
DEVICE=${3:-cuda:0}
SAVE_DIR=${4:-./outputs_few_shot}

python main.py \
  --data_root "${DATA_ROOT}" \
  --dataset "${DATASET}" \
  --lookback 96 \
  --batch_size 32 \
  --epochs 120 \
  --lr 2e-4 \
  --weight_decay 1e-4 \
  --device "${DEVICE}" \
  --save_dir "${SAVE_DIR}/${DATASET}" \
  --few_shot_ratio 0.10 \
  --few_shot_method front
