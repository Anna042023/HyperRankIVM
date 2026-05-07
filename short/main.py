from __future__ import annotations

import argparse
import json
import os
from copy import deepcopy

from config import DataConfig, ExperimentConfig, PriorConfig, TrainConfig, ModelConfig, CausalConfig, M4_HORIZONS, M4_LOOKBACK
from data_utils import set_seed
from train_eval import run_single_subset


def make_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="CHRONOS short-term forecasting on M4 with sMAPE/MASE/OWA")
    p.add_argument("--data_root", type=str, default="/data/wanganna/NIPS/datasets/M4")
    p.add_argument("--subsets", nargs="+", default=["Yearly", "Quarterly", "Monthly", "Weekly", "Daily", "Hourly"], choices=list(M4_HORIZONS.keys()))
    p.add_argument("--subset", type=str, default=None, choices=list(M4_HORIZONS.keys()), help="只跑一个子集时使用")
    p.add_argument("--lookback", type=int, default=0, help="0 表示按子集自动设置")
    p.add_argument("--horizon", type=int, default=0, help="0 表示按 M4 官方子集预测步长设置")
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--max_windows_per_series", type=int, default=8)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--save_dir", type=str, default="./outputs_short")
    p.add_argument("--bert_local_path", type=str, default="/data/wanganna/NIPS/bert_offline")
    p.add_argument("--gpt2_local_path", type=str, default="/data/wanganna/NIPS/gpt2_offline")
    p.add_argument("--disable_local_files_only", action="store_true")
    p.add_argument("--disable_tps", action="store_true")
    p.add_argument("--disable_bert", action="store_true")
    p.add_argument("--disable_gpt2", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    return p


def build_config(args, subset: str) -> ExperimentConfig:
    data_cfg = DataConfig(
        data_root=args.data_root,
        subset=subset,
        lookback=args.lookback or M4_LOOKBACK[subset],
        horizon=args.horizon or M4_HORIZONS[subset],
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        drop_last=True,
        max_windows_per_series=args.max_windows_per_series,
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
        subsets=[subset],
    )



M4_OFFICIAL_COUNTS = {
    "Yearly": 23000,
    "Quarterly": 24000,
    "Monthly": 48000,
    "Weekly": 359,
    "Daily": 4227,
    "Hourly": 414,
}


def metric_count(summary: dict, subset: str) -> int:
    return int(summary.get(subset, {}).get("count", M4_OFFICIAL_COUNTS.get(subset, 0)))


def weighted_average(summary: dict, subsets: list[str]) -> dict:
    total = sum(metric_count(summary, s) for s in subsets)
    if total <= 0:
        return {
            "SMAPE": sum(summary[s]["SMAPE"] for s in subsets) / max(1, len(subsets)),
            "MASE": sum(summary[s]["MASE"] for s in subsets) / max(1, len(subsets)),
            "OWA": sum(summary[s]["OWA"] for s in subsets) / max(1, len(subsets)),
            "count": 0,
            "average_mode": "unweighted_fallback",
        }
    return {
        "SMAPE": sum(summary[s]["SMAPE"] * metric_count(summary, s) for s in subsets) / total,
        "MASE": sum(summary[s]["MASE"] * metric_count(summary, s) for s in subsets) / total,
        "OWA": sum(summary[s]["OWA"] * metric_count(summary, s) for s in subsets) / total,
        "count": int(total),
        "average_mode": "M4_count_weighted",
    }


def add_others_if_available(summary: dict) -> None:
    others = [s for s in ["Weekly", "Daily", "Hourly"] if s in summary]
    if others:
        v = weighted_average(summary, others)
        v["subsets"] = others
        summary["Others"] = v

def print_m4_table(summary: dict, subsets: list[str]) -> None:
    print("\n========== M4 Short-term Forecasting Summary ==========")
    header = "Subset       Count       SMAPE       MASE        OWA"
    print(header)
    print("-" * len(header))
    for s in subsets:
        m = summary[s]
        print(f"{s:<10} {metric_count(summary, s):>8d} {m['SMAPE']:>10.4f} {m['MASE']:>10.4f} {m['OWA']:>10.4f}")
    if "Others" in summary:
        m = summary["Others"]
        print(f"{'Others':<10} {int(m.get('count', 0)):>8d} {m['SMAPE']:>10.4f} {m['MASE']:>10.4f} {m['OWA']:>10.4f}")
    avg = summary["Average"]
    print("-" * len(header))
    print(f"{'Average':<10} {int(avg.get('count', 0)):>8d} {avg['SMAPE']:>10.4f} {avg['MASE']:>10.4f} {avg['OWA']:>10.4f}")
    print("\n[Average mode] M4 count-weighted average, not /6.")


if __name__ == "__main__":
    args = make_parser().parse_args()
    set_seed(args.seed)
    os.makedirs(args.save_dir, exist_ok=True)

    subsets = [args.subset] if args.subset else args.subsets
    summary = {}
    for subset in subsets:
        print(f"\n===== Running M4 {subset} =====", flush=True)
        cfg = build_config(args, subset)
        metrics = run_single_subset(cfg)
        summary[subset] = metrics

    add_others_if_available(summary)
    summary["Average"] = weighted_average(summary, subsets)
    summary_path = os.path.join(args.save_dir, "M4_short_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print_m4_table(summary, subsets)
    print(f"\nSummary saved to: {summary_path}")
    print("\nFull JSON Summary:")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
