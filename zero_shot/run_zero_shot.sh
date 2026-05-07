#!/usr/bin/env bash
set -e

# Example 1: one zero-shot task, all four horizons.
CUDA_VISIBLE_DEVICES=0 python main.py \
  --data_root /data/wanganna/NIPS/datasets \
  --source_dataset ETTh1 \
  --target_dataset ETTm2 \
  --device cuda:0 \
  --run_all_horizons \
  --save_dir ./outputs_zero_shot/ETTh1_to_ETTh2

# Example 2: reproduce the paper-style 8 zero-shot ETT transfer tasks.
# Uncomment to run all tasks. This will train one source model per task and horizon.
# CUDA_VISIBLE_DEVICES=0 python main.py \
#   --data_root /data/wanganna/NIPS/datasets \
#   --device cuda:0 \
#   --run_all_tasks \
#   --save_dir ./outputs_zero_shot/all_tasks
