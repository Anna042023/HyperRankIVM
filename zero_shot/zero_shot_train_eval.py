from __future__ import annotations

import json
import os
from copy import deepcopy
from dataclasses import asdict
from typing import Dict, Tuple

import numpy as np
import torch

from chronos_model import ChronosForecastModel, counterfactual_loss
from config import ExperimentConfig
from data_utils import DataBundle, build_dataloaders, load_csv_dataset
from hypergraph import build_hypergraph, causal_regularization, hyperedge_neighbors
from pairwise_causal import train_pairwise_causal_graph
from train_eval import (
    WarmupCosineScheduler,
    apply_dataset_adaptive_config,
    build_scalable_ontology_bundle,
    evaluate_model,
    fit_validation_blend_calibrator,
    stable_forecast_loss,
    tps_augment_batch,
    _build_prior,
)
from variable_metadata import build_ontology_bundle


ETT_ZERO_SHOT_TASKS = [
    ("ETTh1", "ETTh2"),
    ("ETTh1", "ETTm2"),
    ("ETTh2", "ETTh1"),
    ("ETTh2", "ETTm2"),
    ("ETTm1", "ETTh2"),
    ("ETTm1", "ETTm2"),
    ("ETTm2", "ETTh2"),
    ("ETTm2", "ETTm1"),
]


def _copy_bundle_with_arrays(base: DataBundle, train: np.ndarray, val: np.ndarray, test: np.ndarray, scaler) -> DataBundle:
    return DataBundle(
        variable_names=base.variable_names,
        feature_names=base.feature_names,
        target_name=base.target_name,
        target_index=base.target_index,
        feature_indices=base.feature_indices,
        train_array=train.astype(np.float32),
        val_array=val.astype(np.float32),
        test_array=test.astype(np.float32),
        scaler=scaler,
        raw_df=base.raw_df,
    )


def load_target_bundle_for_zero_shot(data_root: str, target_dataset: str, lookback: int, scale_mode: str, source_scaler) -> DataBundle:
    """Load target data for zero-shot evaluation.

    scale_mode:
      target_train: target split is standardized with target train statistics. This is common in
                    forecasting benchmarks and keeps metrics comparable with long-term tables.
      source:       target split is standardized with source training statistics. This is stricter,
                    because no target training statistics are used for preprocessing.
      none:         no normalization.
    """
    scale_mode = scale_mode.lower()
    if scale_mode == "target_train":
        return load_csv_dataset(data_root, target_dataset, lookback, scale=True)
    if scale_mode == "none":
        return load_csv_dataset(data_root, target_dataset, lookback, scale=False)
    if scale_mode != "source":
        raise ValueError("scale_mode must be one of: target_train, source, none")

    if source_scaler is None:
        raise ValueError("source scale_mode requires a fitted source_scaler")
    raw = load_csv_dataset(data_root, target_dataset, lookback, scale=False)
    train = source_scaler.transform(raw.train_array).astype(np.float32)
    val = source_scaler.transform(raw.val_array).astype(np.float32)
    test = source_scaler.transform(raw.test_array).astype(np.float32)
    return _copy_bundle_with_arrays(raw, train, val, test, source_scaler)


def check_zero_shot_compatibility(source_bundle: DataBundle, target_bundle: DataBundle) -> None:
    if len(source_bundle.variable_names) != len(target_bundle.variable_names):
        raise ValueError(
            f"Source/target dimensions are different: {len(source_bundle.variable_names)} vs "
            f"{len(target_bundle.variable_names)}. This zero-shot code expects same-variable ETT transfers."
        )
    if source_bundle.variable_names != target_bundle.variable_names:
        raise ValueError(
            "Source and target variable names are not identical. For ETT zero-shot, columns should match: "
            f"source={source_bundle.variable_names}, target={target_bundle.variable_names}"
        )


def _train_source_chronos(cfg: ExperimentConfig):
    device = torch.device(cfg.train.device)
    os.makedirs(cfg.train.save_dir, exist_ok=True)

    print("[ZeroShot] Loading source dataset...", flush=True)
    source_bundle = load_csv_dataset(cfg.data.data_root, cfg.data.dataset, cfg.data.lookback, cfg.data.scale)
    cfg = apply_dataset_adaptive_config(cfg, source_bundle)
    num_vars = len(source_bundle.variable_names)

    print(
        f"[ZeroShot Config] source={cfg.data.dataset}, H={cfg.data.horizon}, "
        f"lookback={cfg.data.lookback}, num_vars={num_vars}, batch_size={cfg.data.batch_size}, "
        f"layers={cfg.model.num_layers}, d_model={cfg.model.d_model}, "
        f"causal_residual={cfg.model.causal_residual_scale}",
        flush=True,
    )

    train_loader, val_loader, _ = build_dataloaders(
        source_bundle,
        cfg.data.lookback,
        cfg.data.horizon,
        cfg.data.batch_size,
        cfg.data.num_workers,
        cfg.data.drop_last,
    )

    high_dim_fast = num_vars > cfg.causal.scalable_pairwise_threshold

    print("[ZeroShot] Learning source pairwise causal constraints...", flush=True)
    pairwise = train_pairwise_causal_graph(
        source_bundle.train_array,
        cfg.causal.pairwise_lr,
        cfg.causal.pairwise_l1,
        cfg.causal.pairwise_acyclic,
        cfg.causal.pairwise_epochs,
        str(device),
        scalable_threshold=cfg.causal.scalable_pairwise_threshold,
        top_k=cfg.causal.scalable_pairwise_top_k,
        max_samples=cfg.causal.scalable_pairwise_samples,
    )

    if high_dim_fast:
        ontology_bundle = build_scalable_ontology_bundle(
            cfg.data.dataset,
            source_bundle.variable_names,
            source_bundle.train_array,
            pairwise.adjacency,
            top_k=cfg.causal.scalable_pairwise_top_k,
        )
    else:
        ontology_bundle = build_ontology_bundle(cfg.data.dataset, source_bundle.variable_names, source_bundle.train_array)

    fused_prior = _build_prior(cfg, ontology_bundle, source_bundle, device)

    print("[ZeroShot] Building source proxy-intervention hypergraph...", flush=True)
    hg_result = build_hypergraph(
        ontology_bundle,
        fused_prior,
        train_loader,
        cfg.data.lookback,
        cfg.data.horizon,
        num_vars,
        cfg.causal.max_hyperedge_size,
        cfg.causal.scorer_train_fraction,
        cfg.prior.scorer_hidden_dim,
        cfg.causal.tau_candidates,
        cfg.causal.masking_fraction,
        cfg.causal.base_proxy_batches,
        str(device),
        cfg.causal.scorer_epochs,
        cfg.causal.scorer_batch_size,
        pairwise_adj=pairwise.adjacency,
        candidate_neighbor_limit=cfg.causal.candidate_neighbor_limit,
        max_candidates=cfg.causal.max_hypergraph_candidates,
    )
    neighbor_adj = hyperedge_neighbors(num_vars, hg_result.selected_hyperedges, cfg.model.max_hyper_neighbors)
    neighbor_mask = torch.tensor(neighbor_adj, dtype=torch.float32, device=device)

    print("[ZeroShot] Initializing source model...", flush=True)
    model = ChronosForecastModel(
        num_vars,
        source_bundle.target_index,
        cfg.data.lookback,
        cfg.data.horizon,
        cfg.prior.prior_proj_dim,
        cfg.model.d_model,
        cfg.model.n_heads,
        cfg.model.ff_dim,
        cfg.model.num_layers,
        cfg.model.dropout,
        cfg.model.use_history_residual,
        cfg.model.use_instance_norm,
        cfg.model.causal_residual_scale,
        cfg.model.forecast_clip_value,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
    scheduler = WarmupCosineScheduler(optimizer, cfg.train.warmup_epochs, cfg.train.epochs, cfg.train.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.train.mixed_precision and device.type == "cuda")

    best_val = float("inf")
    best_state = None
    best_neighbor_mask = neighbor_mask.detach().clone()
    patience_counter = 0

    print("[ZeroShot] Start source-only training...", flush=True)
    for epoch in range(cfg.train.epochs):
        scheduler.step(epoch)
        model.train()
        train_losses = []
        use_tps_now = cfg.train.use_tps and (cfg.train.tps_start_epoch <= epoch < cfg.train.tps_end_epoch)

        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            if use_tps_now:
                x_train, y_train = tps_augment_batch(
                    x, y,
                    patch_len=cfg.train.tps_patch_len,
                    stride=cfg.train.tps_stride,
                    alpha=cfg.train.tps_alpha,
                    prob=cfg.train.tps_prob,
                )
            else:
                x_train, y_train = x, y

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=cfg.train.mixed_precision and device.type == "cuda"):
                pred = model(x_train, fused_prior, neighbor_mask)
                l_pred = stable_forecast_loss(pred, y_train, cfg)
                if cfg.train.alpha_causal > 0 and len(hg_result.selected_hyperedges) > 0:
                    l_causal = causal_regularization(
                        hg_result.selected_hyperedges,
                        hg_result.surrogate_scores,
                        hg_result.candidates,
                        str(device),
                    )
                    causal_ramp = min(1.0, max(0.0, (epoch + 1 - 12) / 20.0))
                else:
                    l_causal = torch.tensor(0.0, device=device)
                    causal_ramp = 0.0

                cf_start = getattr(cfg.train, "cf_start_epoch", 80)
                cf_prob = float(getattr(cfg.train, "cf_prob", 0.05))
                if (
                    cfg.train.beta_cf > 0
                    and model.has_causal_branch
                    and epoch + 1 >= cf_start
                    and torch.rand((), device=device).item() < cf_prob
                ):
                    cf_progress = min(1.0, float(epoch + 1 - cf_start + 1) / float(max(1, cfg.train.cf_ramp_epochs)))
                    l_cf = counterfactual_loss(model, x_train, fused_prior, neighbor_mask, pred.detach(), cfg)
                    cf_weight = cfg.train.beta_cf * cf_progress
                else:
                    l_cf = torch.tensor(0.0, device=device)
                    cf_weight = 0.0

                loss = l_pred + causal_ramp * cfg.train.alpha_causal * l_causal + cf_weight * l_cf

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            train_losses.append(float(loss.item()))

        val_metrics = evaluate_model(model, val_loader, fused_prior, neighbor_mask, device)
        val_loss = (
            0.45 * val_metrics["mae"]
            + 0.45 * val_metrics["mse"]
            + 0.05 * val_metrics.get("tail_mse", val_metrics["mse"])
            + 0.05 * val_metrics.get("p95_abs", val_metrics["mae"])
        )

        print(
            f"[Source Epoch {epoch + 1:03d}/{cfg.train.epochs:03d}] "
            f"train_loss={float(np.mean(train_losses)):.6f} "
            f"src_val_mae={val_metrics['mae']:.6f} src_val_mse={val_metrics['mse']:.6f} "
            f"best_val={best_val if np.isfinite(best_val) else float('nan'):.6f} "
            f"lr={optimizer.param_groups[0]['lr']:.6e}",
            flush=True,
        )

        if val_loss < best_val:
            best_val = val_loss
            patience_counter = 0
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            best_neighbor_mask = neighbor_mask.detach().clone()
        else:
            if epoch + 1 >= cfg.train.min_epochs:
                patience_counter += 1
                if patience_counter >= cfg.train.patience:
                    print(f"[ZeroShot] Early stopping at epoch {epoch + 1} (best_val={best_val:.6f})", flush=True)
                    break

    if best_state is not None:
        model.load_state_dict(best_state)
        neighbor_mask = best_neighbor_mask.to(device)

    print("[ZeroShot] Fitting source-validation calibration only...", flush=True)
    calibrator = fit_validation_blend_calibrator(model, val_loader, fused_prior, neighbor_mask, device, cfg)
    print(
        f"[ZeroShot Calibration] alpha={calibrator.get('alpha', 1.0):.3f} "
        f"src_raw_val_mae={calibrator.get('raw_val_mae', float('nan')):.6f} "
        f"src_raw_val_mse={calibrator.get('raw_val_mse', float('nan')):.6f} "
        f"src_cal_val_mae={calibrator.get('val_mae', float('nan')):.6f} "
        f"src_cal_val_mse={calibrator.get('val_mse', float('nan')):.6f}",
        flush=True,
    )

    return cfg, source_bundle, model, fused_prior, neighbor_mask, calibrator, pairwise, hg_result


def run_zero_shot_transfer(cfg: ExperimentConfig, target_dataset: str, target_scale_mode: str = "target_train") -> Dict[str, float]:
    """Train on cfg.data.dataset and directly test on target_dataset without target fine-tuning."""
    trained_cfg, source_bundle, model, fused_prior, neighbor_mask, calibrator, pairwise, hg_result = _train_source_chronos(cfg)
    device = torch.device(trained_cfg.train.device)

    print(f"[ZeroShot] Loading target dataset={target_dataset} with scale_mode={target_scale_mode}...", flush=True)
    target_bundle = load_target_bundle_for_zero_shot(
        trained_cfg.data.data_root,
        target_dataset,
        trained_cfg.data.lookback,
        target_scale_mode,
        source_bundle.scaler,
    )
    check_zero_shot_compatibility(source_bundle, target_bundle)

    _, _, target_test_loader = build_dataloaders(
        target_bundle,
        trained_cfg.data.lookback,
        trained_cfg.data.horizon,
        trained_cfg.data.batch_size,
        trained_cfg.data.num_workers,
        drop_last=False,
    )

    print(
        f"[ZeroShot] Direct transfer test: {trained_cfg.data.dataset} -> {target_dataset}, "
        f"H={trained_cfg.data.horizon}. No target training or fine-tuning is performed.",
        flush=True,
    )
    with torch.no_grad():
        metrics = evaluate_model(model, target_test_loader, fused_prior, neighbor_mask, device, calibrator=calibrator)

    artifact = {
        "protocol": "zero-shot cross-dataset transfer",
        "source_dataset": trained_cfg.data.dataset,
        "target_dataset": target_dataset,
        "lookback": trained_cfg.data.lookback,
        "horizon": trained_cfg.data.horizon,
        "target_scale_mode": target_scale_mode,
        "metrics": metrics,
        "pairwise_loss": pairwise.loss,
        "tau": hg_result.tau,
        "num_selected_hyperedges": len(hg_result.selected_hyperedges),
        "source_validation_calibrator": calibrator,
        "note": "Model, hypergraph, prior, and calibration are learned only from the source dataset.",
    }
    out_name = f"ZS_{trained_cfg.data.dataset}_to_{target_dataset}_H{trained_cfg.data.horizon}.json"
    with open(os.path.join(trained_cfg.train.save_dir, out_name), "w", encoding="utf-8") as f:
        json.dump(artifact, f, ensure_ascii=False, indent=2)

    ckpt_name = f"ZS_{trained_cfg.data.dataset}_to_{target_dataset}_H{trained_cfg.data.horizon}_source_model.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "source_dataset": trained_cfg.data.dataset,
            "target_dataset": target_dataset,
            "horizon": trained_cfg.data.horizon,
            "config": asdict(trained_cfg),
            "selected_hyperedges": hg_result.selected_hyperedges,
            "calibrator": calibrator,
        },
        os.path.join(trained_cfg.train.save_dir, ckpt_name),
    )
    return metrics


def run_zero_shot_all_horizons(base_cfg: ExperimentConfig, source_dataset: str, target_dataset: str, target_scale_mode: str = "target_train") -> Dict[str, Dict[str, float]]:
    summary: Dict[str, Dict[str, float]] = {}
    for h in base_cfg.horizons:
        run_cfg = deepcopy(base_cfg)
        run_cfg.data.dataset = source_dataset
        run_cfg.data.horizon = h
        print("\n" + "=" * 88, flush=True)
        print(f"[ZeroShot Horizon] {source_dataset} -> {target_dataset}, H={h}", flush=True)
        print("=" * 88, flush=True)
        metrics = run_zero_shot_transfer(run_cfg, target_dataset=target_dataset, target_scale_mode=target_scale_mode)
        summary[str(h)] = metrics
        print(
            f"\n[ZeroShot Horizon {h} Finished] {source_dataset}->{target_dataset}: "
            f"MAE={metrics['mae']:.6f}, MSE={metrics['mse']:.6f}",
            flush=True,
        )

    valid = [v for v in summary.values() if isinstance(v, dict) and "mae" in v and "mse" in v]
    summary["Average"] = {
        "mae": float(np.mean([v["mae"] for v in valid])),
        "mse": float(np.mean([v["mse"] for v in valid])),
    }
    out_name = f"ZS_{source_dataset}_to_{target_dataset}_all_horizons_summary.json"
    os.makedirs(base_cfg.train.save_dir, exist_ok=True)
    with open(os.path.join(base_cfg.train.save_dir, out_name), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary


def run_zero_shot_task_suite(base_cfg: ExperimentConfig, tasks=None, target_scale_mode: str = "target_train") -> Dict[str, Dict[str, Dict[str, float]]]:
    tasks = tasks or ETT_ZERO_SHOT_TASKS
    all_summary: Dict[str, Dict[str, Dict[str, float]]] = {}
    for source, target in tasks:
        task_key = f"{source}->{target}"
        task_dir = os.path.join(base_cfg.train.save_dir, f"{source}_to_{target}")
        task_cfg = deepcopy(base_cfg)
        task_cfg.train.save_dir = task_dir
        print("\n" + "#" * 100, flush=True)
        print(f"[ZeroShot Task] {task_key}", flush=True)
        print("#" * 100, flush=True)
        all_summary[task_key] = run_zero_shot_all_horizons(
            task_cfg,
            source_dataset=source,
            target_dataset=target,
            target_scale_mode=target_scale_mode,
        )

    avg_items = [v["Average"] for v in all_summary.values() if "Average" in v]
    all_summary["OverallAverage"] = {
        "mae": float(np.mean([x["mae"] for x in avg_items])),
        "mse": float(np.mean([x["mse"] for x in avg_items])),
    }
    os.makedirs(base_cfg.train.save_dir, exist_ok=True)
    with open(os.path.join(base_cfg.train.save_dir, "ZS_all_tasks_summary.json"), "w", encoding="utf-8") as f:
        json.dump(all_summary, f, ensure_ascii=False, indent=2)
    return all_summary
