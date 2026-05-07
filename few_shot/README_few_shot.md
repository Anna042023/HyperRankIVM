# CHRONOS Few-shot Forecasting

This folder is the complete `few_shot` version of the uploaded CHRONOS code.

## What changed

1. Uses only 10% of the original training windows for training.
2. Validation and test splits are unchanged.
3. The scaler is fitted only on the selected few-shot training subset.
4. Runs four horizons by default: 96, 192, 336, 720.
5. Prints MAE/MSE immediately after each horizon finishes.
6. Prints a final all-horizon summary and average MAE/MSE.

## Run one dataset

```bash
cd few_shot
CUDA_VISIBLE_DEVICES=0 bash run_few_shot.sh ETTh1 /data/wanganna/NIPS/datasets cuda:0
```

## Direct Python command

```bash
cd few_shot
CUDA_VISIBLE_DEVICES=0 python main.py \
  --data_root /data/wanganna/NIPS/datasets \
  --dataset ETTh1 \
  --lookback 96 \
  --batch_size 32 \
  --epochs 120 \
  --device cuda:0 \
  --save_dir ./outputs_few_shot/ETTh1 \
  --few_shot_ratio 0.10
```

By default, `main.py` runs all four horizons. To run only one horizon:

```bash
python main.py --data_root /data/wanganna/NIPS/datasets --dataset ETTh1 --horizon 96 --single_horizon
```

## 2026-05-06 指标优化版说明

本版针对 few-shot 指标过差做了两点修复：

1. `few_shot_scaler_source=full_train`：训练仍只用 10% 样本，但标准化默认使用完整训练划分的统计量，避免只用前 10% 前缀拟合 scaler 导致验证/测试集分布偏移过大。
2. 验证集校准从单一 `model + repeat-last` 扩展为验证集选择的稳定 ensemble：CHRONOS、repeat-last、seasonal-naive、linear-trend 及其小规模凸组合。该步骤只使用验证集选择权重，不使用测试标签。

如需恢复严格只用 10% 样本拟合 scaler，可加：

```bash
--few_shot_scaler_source few_shot
```
