from __future__ import annotations

import argparse
import json
import os
from copy import deepcopy

from config import CausalConfig, DataConfig, ExperimentConfig, ModelConfig, PriorConfig, TrainConfig
from data_utils import set_seed
from zero_shot_train_eval import ETT_ZERO_SHOT_TASKS, run_zero_shot_all_horizons, run_zero_shot_task_suite, run_zero_shot_transfer


def make_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="CHRONOS zero-shot cross-dataset forecasting for ETT transfers")
    p.add_argument("--data_root", type=str, required=True)
    p.add_argument("--source_dataset", type=str, default="ETTh1", choices=["ETTh1", "ETTh2", "ETTm1", "ETTm2"])
    p.add_argument("--target_dataset", type=str, default="ETTh2", choices=["ETTh1", "ETTh2", "ETTm1", "ETTm2"])
    p.add_argument("--lookback", type=int, default=96)
    p.add_argument("--horizon", type=int, default=96)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--save_dir", type=str, default="./outputs_zero_shot")
    p.add_argument("--bert_local_path", type=str, default="/data/wanganna/NIPS/bert_offline")
    p.add_argument("--gpt2_local_path", type=str, default="/data/wanganna/NIPS/gpt2_offline")
    p.add_argument("--disable_local_files_only", action="store_true")
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--run_all_horizons", action="store_true", help="Run H in {96,192,336,720} for one source-target pair")
    p.add_argument("--run_all_tasks", action="store_true", help="Run the 8 zero-shot tasks reported in the paper")
    p.add_argument(
        "--target_scale_mode",
        type=str,
        default="target_train",
        choices=["target_train", "source", "none"],
        help="target_train matches common benchmark normalization; source is stricter no-target-stat preprocessing.",
    )

    p.add_argument("--disable_tps", action="store_true")
    p.add_argument("--disable_bert", action="store_true")
    p.add_argument("--disable_gpt2", action="store_true")
    return p


def build_config(args) -> ExperimentConfig:
    data_cfg = DataConfig(
        data_root=args.data_root,
        dataset=args.source_dataset,
        lookback=args.lookback,
        horizon=args.horizon,
        batch_size=args.batch_size,
        drop_last=True,
    )
    train_cfg = TrainConfig(
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        device=args.device,
        save_dir=args.save_dir,
        seed=args.seed,
        use_tps=not args.disable_tps,
    )
    prior_cfg = PriorConfig(
        bert_local_path=args.bert_local_path,
        gpt2_local_path=args.gpt2_local_path,
        local_files_only=not args.disable_local_files_only,
        use_frozen_bert=not args.disable_bert,
        use_frozen_gpt2=not args.disable_gpt2,
    )
    return ExperimentConfig(
        data=data_cfg,
        train=train_cfg,
        prior=prior_cfg,
        model=ModelConfig(),
        causal=CausalConfig(),
        run_all_horizons=args.run_all_horizons,
    )


def print_horizon_summary(summary: dict, source: str, target: str) -> None:
    print("\n========== Zero-shot All Horizons Summary ==========", flush=True)
    print(f"Task: {source} -> {target}", flush=True)
    for h in [96, 192, 336, 720]:
        item = summary[str(h)]
        print(f"Horizon {h}: MAE={item['mae']:.6f}, MSE={item['mse']:.6f}", flush=True)
    avg = summary["Average"]
    print(f"Average: MAE={avg['mae']:.6f}, MSE={avg['mse']:.6f}", flush=True)


def print_task_suite_summary(summary: dict) -> None:
    print("\n========== Zero-shot 8-Task Summary ==========", flush=True)
    for task, item in summary.items():
        if task == "OverallAverage":
            continue
        avg = item["Average"]
        print(f"{task}: Avg MAE={avg['mae']:.6f}, Avg MSE={avg['mse']:.6f}", flush=True)
    overall = summary["OverallAverage"]
    print(f"OverallAverage: MAE={overall['mae']:.6f}, MSE={overall['mse']:.6f}", flush=True)


if __name__ == "__main__":
    args = make_parser().parse_args()
    cfg = build_config(args)
    set_seed(cfg.train.seed)
    os.makedirs(cfg.train.save_dir, exist_ok=True)

    if args.source_dataset == args.target_dataset and not args.run_all_tasks:
        raise ValueError("source_dataset and target_dataset should be different for zero-shot transfer.")

    if args.run_all_tasks:
        summary = run_zero_shot_task_suite(cfg, tasks=ETT_ZERO_SHOT_TASKS, target_scale_mode=args.target_scale_mode)
        print_task_suite_summary(summary)
    elif args.run_all_horizons:
        summary = run_zero_shot_all_horizons(
            cfg,
            source_dataset=args.source_dataset,
            target_dataset=args.target_dataset,
            target_scale_mode=args.target_scale_mode,
        )
        print_horizon_summary(summary, args.source_dataset, args.target_dataset)
    else:
        metrics = run_zero_shot_transfer(cfg, target_dataset=args.target_dataset, target_scale_mode=args.target_scale_mode)
        print(
            f"\n[ZeroShot Finished] {args.source_dataset}->{args.target_dataset}, H={args.horizon}: "
            f"MAE={metrics['mae']:.6f}, MSE={metrics['mse']:.6f}",
            flush=True,
        )
