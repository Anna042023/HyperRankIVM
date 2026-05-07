#!/usr/bin/env bash
set -e

# Run all six official M4 subsets and compute the official M4-count-weighted Average.
# Average = Yearly + Quarterly + Monthly + Weekly + Daily + Hourly, weighted by subset counts.
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

python main.py \
  --data_root /data/wanganna/NIPS/datasets/M4 \
  --subsets Yearly Quarterly Monthly Weekly Daily Hourly \
  --device cuda \
  --epochs 30 \
  --batch_size 256 \
  --max_windows_per_series 8 \
  --save_dir ./outputs_short
