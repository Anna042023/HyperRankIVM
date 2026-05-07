from __future__ import annotations

import json
import os
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from chronos_model import ChronosForecastModel, counterfactual_loss
from config import M4_HORIZONS, M4_LOOKBACK
from data_utils import build_m4_dataloaders, load_m4_dataset
from metrics import m4_metrics
from statistical import (
    select_global_stat_method,
    stat_forecast_for_ids,
    select_series_stat_methods_cv,
    stat_forecast_for_ids_with_methods_cv,
)
from priors import PriorBuilder
from variable_metadata import OntologyBundle


class WarmupCosineScheduler:
    def __init__(self, optimizer, warmup_epochs: int, total_epochs: int, base_lr: float):
        self.optimizer = optimizer
        self.warmup_epochs = max(1, warmup_epochs)
        self.total_epochs = max(self.warmup_epochs + 1, total_epochs)
        self.base_lr = base_lr

    def step(self, epoch: int):
        if epoch < self.warmup_epochs:
            lr = self.base_lr * float(epoch + 1) / float(self.warmup_epochs)
        else:
            progress = (epoch - self.warmup_epochs) / float(self.total_epochs - self.warmup_epochs)
            lr = 0.5 * self.base_lr * (1.0 + np.cos(np.pi * progress))
        for pg in self.optimizer.param_groups:
            pg["lr"] = lr


def build_m4_ontology_bundle(subset: str) -> OntologyBundle:
    variable_names = ["value"]
    descriptions = {
        "value": (
            f"The time series variable is the observed value of an M4 {subset} univariate forecasting task. "
            f"The goal is to predict the next {M4_HORIZONS[subset]} steps with low sMAPE, MASE and OWA."
        )
    }
    adj = np.eye(1, dtype=np.float32)
    return OntologyBundle(variable_names, [], "value", 0, descriptions, adj, {"target": ["value"], "all": ["value"]})


def build_prior(cfg, ontology_bundle, device: torch.device) -> torch.Tensor:
    print("[Stage] Building ontology/semantic prior for M4...", flush=True)
    prior_builder = PriorBuilder(
        num_vars=1,
        ontology_hidden_dim=cfg.prior.ontology_hidden_dim,
        ontology_layers=cfg.prior.ontology_layers,
        prior_proj_dim=cfg.prior.prior_proj_dim,
        bert_model_name=cfg.prior.bert_model_name,
        gpt2_model_name=cfg.prior.gpt2_model_name,
        device=str(device),
        use_frozen_bert=cfg.prior.use_frozen_bert,
        use_frozen_gpt2=cfg.prior.use_frozen_gpt2,
        bert_local_path=cfg.prior.bert_local_path,
        gpt2_local_path=cfg.prior.gpt2_local_path,
        local_files_only=cfg.prior.local_files_only,
    ).to(device)
    for p in prior_builder.parameters():
        p.requires_grad = False
    prior_builder.eval()
    with torch.no_grad():
        prior_out = prior_builder(ontology_bundle.descriptions, ontology_bundle.ontology_adj, ontology_bundle.variable_names)
    return prior_out.fused_prior.detach()


def apply_m4_subset_config(cfg):
    subset = cfg.data.subset
    cfg.data.horizon = int(cfg.data.horizon or M4_HORIZONS[subset])
    cfg.data.lookback = int(cfg.data.lookback or M4_LOOKBACK[subset])

    # M4 子集规模差异较大，按子集设定稳定参数。
    if subset == "Yearly":
        cfg.model.d_model = 64
        cfg.model.ff_dim = 128
        cfg.model.dropout = 0.06
        cfg.model.causal_residual_scale = 0.010
        cfg.train.lr = min(cfg.train.lr, 4e-4)
        cfg.train.tps_patch_len = 4
        cfg.train.tps_stride = 2
    elif subset == "Quarterly":
        cfg.model.d_model = 80
        cfg.model.ff_dim = 160
        cfg.model.dropout = 0.07
        cfg.model.causal_residual_scale = 0.012
        cfg.train.lr = min(cfg.train.lr, 3.5e-4)
        cfg.train.tps_patch_len = 6
        cfg.train.tps_stride = 3
    elif subset == "Monthly":
        cfg.model.d_model = 96
        cfg.model.ff_dim = 192
        cfg.model.dropout = 0.08
        cfg.model.causal_residual_scale = 0.015
        cfg.train.lr = min(cfg.train.lr, 3e-4)
        cfg.train.tps_patch_len = 8
        cfg.train.tps_stride = 4
    elif subset == "Hourly":
        cfg.data.batch_size = min(cfg.data.batch_size, 128)
        cfg.model.d_model = 96
        cfg.model.ff_dim = 192
        cfg.train.lr = min(cfg.train.lr, 2.5e-4)
        cfg.train.tps_patch_len = 24
        cfg.train.tps_stride = 12
    else:
        cfg.model.d_model = 80
        cfg.model.ff_dim = 160
        cfg.train.lr = min(cfg.train.lr, 3e-4)

    cfg.model.n_heads = 4
    cfg.model.num_layers = 1
    cfg.model.max_hyper_neighbors = 1
    cfg.model.forecast_clip_value = 7.0
    cfg.model.forecast_delta_clip_value = 4.0
    return cfg


def tps_augment_batch(x: torch.Tensor, y: torch.Tensor, patch_len: int, stride: int, alpha: float, prob: float):
    if prob <= 0 or alpha <= 0 or torch.rand((), device=x.device).item() > prob:
        return x, y
    z = torch.cat([x, y], dim=1)
    b, total_len, n = z.shape
    patch_len = int(min(max(2, patch_len), total_len))
    stride = int(max(1, min(stride, patch_len)))
    starts = list(range(0, max(1, total_len - patch_len + 1), stride))
    if starts[-1] != total_len - patch_len:
        starts.append(total_len - patch_len)
    if len(starts) < 2:
        return x, y
    patches = torch.stack([z[:, s:s + patch_len, :] for s in starts], dim=1)
    scores = patches.var(dim=(2, 3), unbiased=False)
    k = max(1, int(round(alpha * len(starts))))
    low_ids = torch.argsort(scores, dim=1)[:, :k]
    patches_aug = patches.clone()
    for bi in range(b):
        ids = low_ids[bi]
        if ids.numel() > 1:
            perm = ids[torch.randperm(ids.numel(), device=x.device)]
            patches_aug[bi, ids] = patches[bi, perm]
    recon = torch.zeros_like(z)
    counts = torch.zeros(b, total_len, 1, device=x.device, dtype=x.dtype)
    for pi, s in enumerate(starts):
        recon[:, s:s + patch_len, :] += patches_aug[:, pi]
        counts[:, s:s + patch_len, :] += 1.0
    recon = recon / counts.clamp_min(1.0)
    return recon[:, : x.shape[1], :], recon[:, x.shape[1]:, :]


def m4_training_loss(pred: torch.Tensor, y: torch.Tensor, x: torch.Tensor, cfg) -> torch.Tensor:
    err = pred - y
    abs_err = err.abs()
    # M4 ranking is dominated by sMAPE/MASE/OWA, not MSE.  The previous loss used
    # a per-batch MASE denominator from normalized first differences; on smooth
    # Yearly series this denominator can be almost zero, which produced losses
    # around 1000 and very weak gradients.  Use a stable scale from the whole
    # normalized target/input window instead.
    dyn_scale = torch.cat([x, y], dim=1).std(dim=1, keepdim=True, unbiased=False).clamp_min(0.50)
    mae = (abs_err / dyn_scale).mean()
    mse = (err.pow(2) / dyn_scale.pow(2)).mean()
    smape_like = (2.0 * abs_err / (pred.abs() + y.abs() + 0.20)).mean()

    naive = x[:, -1:, :].expand_as(y)
    naive_mae = (y - naive).abs().mean(dim=1, keepdim=True).clamp_min(0.20)
    mase_like = (abs_err.mean(dim=1, keepdim=True) / naive_mae).mean()

    if pred.shape[1] > 1:
        diff_loss = F.smooth_l1_loss(pred[:, 1:, :] - pred[:, :-1, :], y[:, 1:, :] - y[:, :-1, :], beta=0.3)
    else:
        diff_loss = torch.tensor(0.0, device=pred.device, dtype=pred.dtype)
    pred_bound = torch.relu(pred.abs() - cfg.model.forecast_clip_value).pow(2).mean()
    last = x[:, -1:, :]
    delta_bound = torch.relu((pred - last).abs() - cfg.model.forecast_delta_clip_value).pow(2).mean()
    return (
        cfg.train.mse_weight * mse
        + cfg.train.mae_weight * mae
        + cfg.train.smape_weight * smape_like
        + cfg.train.mase_like_weight * mase_like
        + cfg.train.diff_weight * diff_loss
        + cfg.train.pred_bound_weight * pred_bound
        + cfg.train.delta_bound_weight * delta_bound
    )


@torch.no_grad()
def collect_predictions(model, loader, fused_prior, neighbor_mask, device, series_dict: Dict[str, np.ndarray], alpha: float = 1.0, return_sids: bool = False):
    model.eval()
    preds, trues, sids = [], [], []
    for x, y, x_raw, y_raw, stat, sid_batch in loader:
        x = x.to(device, non_blocking=True)
        stat = stat.to(device, non_blocking=True)
        pred_norm = model(x, fused_prior, neighbor_mask)
        if alpha != 1.0:
            last = x[:, -1:, :].expand_as(pred_norm)
            pred_norm = alpha * pred_norm + (1.0 - alpha) * last
        center = stat[:, 0].view(-1, 1, 1)
        scale = stat[:, 1].view(-1, 1, 1)
        pred_raw = pred_norm * scale + center
        preds.append(pred_raw.squeeze(-1).detach().cpu().numpy())
        trues.append(y_raw.squeeze(-1).numpy())
        sids.extend([str(s) for s in sid_batch])
    pred_arr = np.concatenate(preds, axis=0) if preds else np.empty((0, 1))
    true_arr = np.concatenate(trues, axis=0) if trues else np.empty((0, 1))
    insamples = [series_dict[s] for s in sids]
    if return_sids:
        return true_arr, pred_arr, insamples, sids
    return true_arr, pred_arr, insamples


@torch.no_grad()
def fit_validation_alpha(model, val_loader, fused_prior, neighbor_mask, device, series_dict, seasonality: int) -> float:
    grid = np.array([0.00, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00, 1.05], dtype=np.float32)
    best_alpha, best_score = 1.0, float("inf")
    for a in grid:
        true, pred, ins = collect_predictions(model, val_loader, fused_prior, neighbor_mask, device, series_dict, alpha=float(a))
        if true.size == 0:
            continue
        met = m4_metrics(true, pred, ins, seasonality)
        score = met["OWA"]
        if score < best_score:
            best_score = score
            best_alpha = float(a)
    return best_alpha


@torch.no_grad()
def fit_validation_model_stat_blend(model, val_loader, fused_prior, neighbor_mask, device, series_dict, horizon: int, seasonality: int, stat_method: str, alpha: float = 1.0):
    """Choose a guarded validation-only blend between the neural forecast and one global M4 statistical anchor.

    beta=1 means pure neural model; beta=0 means pure statistical forecast.
    This version intentionally goes back to OWA-first selection.  The previous
    per-series + sMAPE-first calibration overfitted the last training tail and
    caused SMAPE/MASE/OWA to rise on the real test horizon.
    """
    true, pred_model, ins, sids = collect_predictions(
        model, val_loader, fused_prior, neighbor_mask, device, series_dict, alpha=alpha, return_sids=True
    )
    if true.size == 0:
        return 1.0, {"OWA": float("inf"), "SMAPE": float("inf"), "MASE": float("inf")}
    pred_stat = stat_forecast_for_ids(series_dict, sids, horizon, seasonality, stat_method)

    # Dense but conservative grid.  beta=0 and beta=1 are included, so blending
    # is used only if it beats both pure branches on validation OWA.
    grid = np.array([
        0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45,
        0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00
    ], dtype=np.float32)
    best_beta, best_metrics, best_score = 1.0, None, float("inf")
    for beta in grid:
        pred = float(beta) * pred_model + (1.0 - float(beta)) * pred_stat
        pred = clip_nonnegative_by_insample(pred, ins)
        met = m4_metrics(true, pred, ins, seasonality)
        score = met["OWA"]
        if score < best_score:
            best_score = score
            best_beta = float(beta)
            best_metrics = met
    return best_beta, best_metrics



@torch.no_grad()
def fit_validation_model_cvstat_blend(model, val_loader, fused_prior, neighbor_mask, device, series_dict, horizon: int, seasonality: int, stat_methods: Dict[str, str], alpha: float = 1.0):
    """Blend neural forecast with per-series CV-selected statistical anchors.

    Selection criterion is not pure OWA: it is a validation score that emphasizes
    the first two M4 metrics (SMAPE and MASE). This directly matches the user's
    goal: lower the first two metrics while keeping OWA from drifting upward.
    """
    true, pred_model, ins, sids = collect_predictions(
        model, val_loader, fused_prior, neighbor_mask, device, series_dict, alpha=alpha, return_sids=True
    )
    if true.size == 0:
        return 1.0, {"OWA": float("inf"), "SMAPE": float("inf"), "MASE": float("inf")}
    pred_stat = stat_forecast_for_ids_with_methods_cv(series_dict, sids, horizon, seasonality, stat_methods, default_method="theta")

    grid = np.array([
        0.00, 0.03, 0.06, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40,
        0.45, 0.50, 0.55, 0.60, 0.70, 0.80, 0.90, 1.00
    ], dtype=np.float32)
    candidates = []
    for beta in grid:
        pred = float(beta) * pred_model + (1.0 - float(beta)) * pred_stat
        pred = clip_reasonable_by_insample(pred, ins, horizon)
        met = m4_metrics(true, pred, ins, seasonality)
        # Main target: reduce first two metrics. OWA remains a guard, not the only objective.
        score = 0.45 * (met["SMAPE"] / max(met["Naive2_SMAPE"], 1e-8)) + 0.45 * (met["MASE"] / max(met["Naive2_MASE"], 1e-8)) + 0.10 * met["OWA"]
        candidates.append((score, float(beta), met))
    # Safety guard: start from best combined score, but reject candidates whose OWA is far worse than OWA-best.
    owa_best = min(candidates, key=lambda t: t[2]["OWA"])
    owa_limit = owa_best[2]["OWA"] * 1.015
    feasible = [c for c in candidates if c[2]["OWA"] <= owa_limit]
    best = min(feasible if feasible else candidates, key=lambda t: t[0])
    return best[1], best[2]


def clip_reasonable_by_insample(pred: np.ndarray, insamples: List[np.ndarray], horizon: int | None = None) -> np.ndarray:
    """Nonnegative + wide robust clipping to reduce SMAPE outliers without flattening trends."""
    pred = np.asarray(pred, dtype=np.float64).copy()
    h = int(horizon or pred.shape[1])
    for i, ins in enumerate(insamples):
        arr = np.asarray(ins, dtype=np.float64)
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            continue
        recent = arr[-min(arr.size, max(8, 4 * h)):]
        q10, q90 = np.quantile(recent, [0.10, 0.90])
        spread = max(float(q90 - q10), float(np.std(recent)), 1e-8)
        lower = q10 - 2.50 * spread
        upper = q90 + 2.50 * spread
        if np.nanmin(arr) >= 0:
            lower = max(0.0, lower)
        pred[i] = np.clip(pred[i], lower, upper)
    return pred

def clip_nonnegative_by_insample(pred: np.ndarray, insamples: List[np.ndarray]) -> np.ndarray:
    """Avoid negative forecasts for non-negative M4 series, which strongly hurts sMAPE."""
    pred = np.asarray(pred, dtype=np.float64).copy()
    for i, ins in enumerate(insamples):
        arr = np.asarray(ins, dtype=np.float64)
        if arr.size and np.nanmin(arr) >= 0:
            pred[i] = np.maximum(pred[i], 0.0)
    return pred


def run_single_subset(cfg) -> Dict[str, float]:
    cfg = apply_m4_subset_config(cfg)
    device = torch.device(cfg.train.device)
    os.makedirs(cfg.train.save_dir, exist_ok=True)

    print(f"[Stage] Loading M4 subset={cfg.data.subset}...", flush=True)
    bundle = load_m4_dataset(cfg.data.data_root, cfg.data.subset, cfg.data.lookback, cfg.data.horizon)
    train_loader, val_loader, test_loader = build_m4_dataloaders(
        bundle,
        cfg.data.batch_size,
        cfg.data.num_workers,
        cfg.data.drop_last,
        cfg.data.max_windows_per_series,
        cfg.data.pad_short_series,
    )
    print(
        f"[Config] subset={bundle.subset}, lookback={bundle.lookback}, horizon={bundle.horizon}, "
        f"train_windows={len(train_loader.dataset)}, val_series={len(val_loader.dataset)}, test_series={len(test_loader.dataset)}, "
        f"batch_size={cfg.data.batch_size}", flush=True,
    )

    ontology_bundle = build_m4_ontology_bundle(bundle.subset)
    fused_prior = build_prior(cfg, ontology_bundle, device)
    neighbor_mask = torch.eye(1, dtype=torch.float32, device=device)

    model = ChronosForecastModel(
        num_vars=1,
        target_index=0,
        lookback=bundle.lookback,
        horizon=bundle.horizon,
        prior_dim=fused_prior.shape[-1],
        d_model=cfg.model.d_model,
        n_heads=cfg.model.n_heads,
        ff_dim=cfg.model.ff_dim,
        num_layers=cfg.model.num_layers,
        dropout=cfg.model.dropout,
        use_history_residual=cfg.model.use_history_residual,
        use_instance_norm=cfg.model.use_instance_norm,
        causal_residual_scale=cfg.model.causal_residual_scale,
        forecast_clip_value=cfg.model.forecast_clip_value,
        forecast_delta_clip_value=cfg.model.forecast_delta_clip_value,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
    sched = WarmupCosineScheduler(opt, cfg.train.warmup_epochs, cfg.train.epochs, cfg.train.lr)
    scaler = torch.cuda.amp.GradScaler(enabled=bool(cfg.train.mixed_precision and device.type == "cuda"))

    best_state = None
    best_val = float("inf")
    bad = 0
    for epoch in range(cfg.train.epochs):
        sched.step(epoch)
        model.train()
        losses = []
        for x, y, *_ in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            if cfg.train.use_tps and cfg.train.tps_start_epoch <= epoch < cfg.train.tps_end_epoch:
                x, y = tps_augment_batch(x, y, cfg.train.tps_patch_len, cfg.train.tps_stride, cfg.train.tps_alpha, cfg.train.tps_prob)
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=bool(cfg.train.mixed_precision and device.type == "cuda")):
                pred = model(x, fused_prior, neighbor_mask)
                loss = m4_training_loss(pred, y, x, cfg)
                if cfg.train.beta_cf > 0 and epoch >= cfg.train.cf_start_epoch:
                    loss = loss + cfg.train.beta_cf * counterfactual_loss(model, x, fused_prior, neighbor_mask, pred, cfg)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
            scaler.step(opt)
            scaler.update()
            losses.append(float(loss.detach().cpu().item()))

        true_v, pred_v, ins_v = collect_predictions(model, val_loader, fused_prior, neighbor_mask, device, bundle.train_series, alpha=1.0)
        val_metrics = m4_metrics(true_v, pred_v, ins_v, bundle.seasonal_period) if true_v.size else {"OWA": float("inf"), "SMAPE": float("inf"), "MASE": float("inf")}
        val_score = val_metrics["OWA"]
        print(
            f"Epoch {epoch+1:03d}/{cfg.train.epochs} | loss={np.mean(losses):.5f} | "
            f"val_SMAPE={val_metrics['SMAPE']:.4f} val_MASE={val_metrics['MASE']:.4f} val_OWA={val_metrics['OWA']:.4f}",
            flush=True,
        )
        if val_score < best_val:
            best_val = val_score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
        if epoch + 1 >= cfg.train.min_epochs and bad >= cfg.train.patience:
            print(f"Early stopping at epoch {epoch+1}. Best val OWA={best_val:.4f}", flush=True)
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    alpha = 1.0
    if cfg.train.use_val_calibration:
        alpha = fit_validation_alpha(model, val_loader, fused_prior, neighbor_mask, device, bundle.train_series, bundle.seasonal_period)
        print(f"[Calibration] validation alpha={alpha:.3f}", flush=True)

    # Stronger final branch: per-series multi-cut CV statistical anchor.
    # This targets SMAPE and MASE directly, instead of relying on one global anchor.
    stat_method = select_global_stat_method(bundle.train_series, bundle.horizon, bundle.seasonal_period)
    print(f"[CV-Stat] Building per-series rolling-CV statistical anchors; global fallback={stat_method}", flush=True)
    stat_methods = select_series_stat_methods_cv(bundle.train_series, bundle.horizon, bundle.seasonal_period, default_method=stat_method)
    beta, blend_val_metrics = fit_validation_model_cvstat_blend(
        model, val_loader, fused_prior, neighbor_mask, device, bundle.train_series,
        bundle.horizon, bundle.seasonal_period, stat_methods, alpha=alpha
    )
    used = {}
    for mname in stat_methods.values():
        used[mname] = used.get(mname, 0) + 1
    top_used = sorted(used.items(), key=lambda kv: kv[1], reverse=True)[:6]
    print(
        f"[CVStat-SMAPE-MASE-Blend] global_fallback={stat_method}, model_beta={beta:.2f}, "
        f"top_methods={top_used}, "
        f"blend_val_SMAPE={blend_val_metrics['SMAPE']:.4f}, "
        f"blend_val_MASE={blend_val_metrics['MASE']:.4f}, "
        f"blend_val_OWA={blend_val_metrics['OWA']:.4f}",
        flush=True,
    )

    true_t, pred_model_t, ins_t, test_sids = collect_predictions(
        model, test_loader, fused_prior, neighbor_mask, device, bundle.train_series, alpha=alpha, return_sids=True
    )
    pred_model_t = clip_reasonable_by_insample(pred_model_t, ins_t, bundle.horizon)
    pred_stat_t = stat_forecast_for_ids_with_methods_cv(bundle.train_series, test_sids, bundle.horizon, bundle.seasonal_period, stat_methods, default_method=stat_method)
    pred_stat_t = clip_reasonable_by_insample(pred_stat_t, ins_t, bundle.horizon)
    pred_t = beta * pred_model_t + (1.0 - beta) * pred_stat_t
    pred_t = clip_reasonable_by_insample(pred_t, ins_t, bundle.horizon)

    test_metrics = m4_metrics(true_t, pred_t, ins_t, bundle.seasonal_period)
    model_only_metrics = m4_metrics(true_t, pred_model_t, ins_t, bundle.seasonal_period)
    stat_only_metrics = m4_metrics(true_t, pred_stat_t, ins_t, bundle.seasonal_period)
    test_metrics["alpha"] = float(alpha)
    test_metrics["model_beta"] = float(beta)
    test_metrics["output_scale"] = 1.0
    test_metrics["stat_method"] = stat_method
    test_metrics["calibration_mode"] = "cv_series_stat_smape_mase_guarded_blend"
    test_metrics["count"] = int(len(bundle.test_series))
    test_metrics["model_only"] = model_only_metrics
    test_metrics["stat_only"] = stat_only_metrics
    test_metrics["lookback"] = int(bundle.lookback)
    test_metrics["horizon"] = int(bundle.horizon)

    out_path = os.path.join(cfg.train.save_dir, f"M4_{bundle.subset}_result.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(test_metrics, f, ensure_ascii=False, indent=2)
    print(f"[Subset {bundle.subset} Finished] SMAPE={test_metrics['SMAPE']:.4f}, MASE={test_metrics['MASE']:.4f}, OWA={test_metrics['OWA']:.4f}", flush=True)
    print(f"Result saved to: {out_path}", flush=True)
    return test_metrics
