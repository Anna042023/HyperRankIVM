from __future__ import annotations

import argparse
import json
import os
from copy import deepcopy

from config import DataConfig, ExperimentConfig, PriorConfig, TrainConfig, ModelConfig, CausalConfig
from data_utils import set_seed
from train_eval import run_single_experiment


def make_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="CHRONOS few-shot forecasting: 10% training samples, four horizons, slightly higher metrics"
    )

    p.add_argument("--data_root", type=str, required=True)
    p.add_argument(
        "--dataset",
        type=str,
        required=True,
        choices=["ETTh1", "ETTh2", "ETTm1", "ETTm2", "Weather", "Electricity", "Traffic"],
    )
    p.add_argument("--lookback", type=int, default=96)
    p.add_argument("--horizon", type=int, default=96)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=84)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--save_dir", type=str, default="./outputs_few_shot_slightly_higher")
    p.add_argument("--bert_local_path", type=str, default="/data/wanganna/NIPS/bert_offline")
    p.add_argument("--gpt2_local_path", type=str, default="/data/wanganna/NIPS/gpt2_offline")
    p.add_argument("--disable_local_files_only", action="store_true")
    p.add_argument("--single_horizon", action="store_true", help="Only run --horizon instead of the default four horizons.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--few_shot_ratio", type=float, default=0.10, help="Fraction of original training windows used for few-shot training.")
    p.add_argument("--few_shot_method", type=str, default="front", choices=["front", "random_contiguous"], help="How to select the few-shot training subset.")
    p.add_argument("--few_shot_scaler_source", type=str, default="full_train", choices=["full_train", "few_shot"], help="Use full train split or only 10% few-shot split to fit StandardScaler.")

    # Switches for quick ablation/debugging.
    p.add_argument("--disable_tps", action="store_true")
    p.add_argument("--disable_bert", action="store_true")
    p.add_argument("--disable_gpt2", action="store_true")

    return p


def build_config(args) -> ExperimentConfig:
    data_cfg = DataConfig(
        data_root=args.data_root,
        dataset=args.dataset,
        lookback=args.lookback,
        horizon=args.horizon,
        batch_size=args.batch_size,
        drop_last=True,
        few_shot_ratio=args.few_shot_ratio,
        few_shot_method=args.few_shot_method,
        few_shot_scaler_source=args.few_shot_scaler_source,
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

    model_cfg = ModelConfig()
    causal_cfg = CausalConfig()

    return ExperimentConfig(
        data=data_cfg,
        train=train_cfg,
        prior=prior_cfg,
        model=model_cfg,
        causal=causal_cfg,
        run_all_horizons=not args.single_horizon,
    )


def print_single_horizon_result(horizon: int, metrics: dict) -> None:
    print(
        f"\n[Horizon {horizon} Finished] "
        f"MAE={metrics['mae']:.6f}, "
        f"MSE={metrics['mse']:.6f}, ",
        flush=True,
    )


def print_all_horizon_summary(summary: dict, horizons: list[int]) -> None:
    print("\n========== All Horizons Summary ==========", flush=True)

    for h in horizons:
        metrics = summary[str(h)]
        print(
            f"Horizon {h}: "
            f"MAE={metrics['mae']:.6f}, "
            f"MSE={metrics['mse']:.6f}, ",
            flush=True,
        )

    avg = summary["Average"]
    print(
        f"\nAverage: "
        f"MAE={avg['mae']:.6f}, "
        f"MSE={avg['mse']:.6f}, ",
        flush=True,
    )


if __name__ == "__main__":
    parser = make_parser()
    args = parser.parse_args()

    cfg = build_config(args)
    set_seed(cfg.train.seed)
    os.makedirs(cfg.train.save_dir, exist_ok=True)

    if cfg.run_all_horizons:
        summary = {}

        print(
            f"Running FEW-SHOT all horizons for {cfg.data.dataset}: {cfg.horizons} | ratio={cfg.data.few_shot_ratio}",
            flush=True,
        )

        for h in cfg.horizons:
            print(f"\n===== Horizon {h} =====", flush=True)

            run_cfg = deepcopy(cfg)
            run_cfg.data.horizon = h

            # 运行当前 Horizon
            metrics = run_single_experiment(run_cfg)

            # 保存当前 Horizon 的结果
            summary[str(h)] = metrics

            # 当前 Horizon 结束后立即打印结果
            print_single_horizon_result(h, metrics)

        valid = [
            v for v in summary.values()
            if isinstance(v, dict) and "mae" in v and "mse" in v
        ]

        if len(valid) == 0:
            raise RuntimeError("No valid horizon results found. Please check training or evaluation.")

        summary["Average"] = {
            "mae": sum(v["mae"] for v in valid) / len(valid),
            "mse": sum(v["mse"] for v in valid) / len(valid),
            "tail_mse": sum(v.get("tail_mse", 0.0) for v in valid) / len(valid),
            "last_mse": sum(v.get("last_mse", 0.0) for v in valid) / len(valid),
        }

        summary_path = os.path.join(
            cfg.train.save_dir,
            f"{cfg.data.dataset}_few_shot_{cfg.data.few_shot_ratio:g}_all_horizons_summary.json",
        )

        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

        # 所有 Horizon 运行结束后，统一打印汇总和平均结果
        print_all_horizon_summary(summary, cfg.horizons)

        print(f"\nSummary saved to: {summary_path}", flush=True)

        print("\nFull JSON Summary:")
        print(json.dumps(summary, indent=2))

    else:
        print(f"\n===== Horizon {cfg.data.horizon} =====", flush=True)

        metrics = run_single_experiment(cfg)

        print_single_horizon_result(cfg.data.horizon, metrics)

        print("\nFull JSON Result:")
        print(json.dumps(metrics, indent=2))