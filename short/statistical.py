from __future__ import annotations

from typing import Dict, Iterable, List, Tuple
import numpy as np

from metrics import m4_metrics


def _clean(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return np.zeros(1, dtype=np.float64)
    return x


def _safe_positive(y: np.ndarray, ref: np.ndarray) -> np.ndarray:
    # M4 values are mostly non-negative. Do not let trend extrapolation create impossible negatives.
    if np.nanmin(ref) >= 0:
        return np.maximum(y, 0.0)
    return y


def seasonal_naive(x: np.ndarray, h: int, m: int) -> np.ndarray:
    x = _clean(x)
    h = int(h); m = int(max(1, m))
    if m <= 1 or len(x) < m:
        return np.repeat(x[-1], h)
    last = x[-m:]
    return np.asarray([last[i % m] for i in range(h)], dtype=np.float64)


def mean_forecast(x: np.ndarray, h: int, m: int = 1) -> np.ndarray:
    x = _clean(x)
    k = min(len(x), max(3, 3 * int(max(1, m))))
    return np.repeat(float(np.mean(x[-k:])), h)


def drift_forecast(x: np.ndarray, h: int, m: int = 1, damp: float = 0.85) -> np.ndarray:
    x = _clean(x)
    if len(x) < 2:
        return np.repeat(x[-1], h)
    # robust slope from the first and last robust points.
    k = min(3, len(x))
    start = float(np.mean(x[:k]))
    end = float(np.mean(x[-k:]))
    slope = (end - start) / max(1, len(x) - k)
    steps = np.arange(1, h + 1, dtype=np.float64)
    damp_steps = (1.0 - damp ** steps) / max(1e-8, 1.0 - damp)
    y = x[-1] + slope * damp_steps
    return _safe_positive(y, x)


def linear_regression_forecast(x: np.ndarray, h: int, m: int = 1, damp: float = 0.90) -> np.ndarray:
    x = _clean(x)
    n = len(x)
    if n < 3:
        return drift_forecast(x, h, m, damp=damp)
    t = np.arange(n, dtype=np.float64)
    # recent weighted regression, more stable for changing series.
    w = np.linspace(0.35, 1.0, n, dtype=np.float64)
    tw = np.average(t, weights=w)
    xw = np.average(x, weights=w)
    denom = np.sum(w * (t - tw) ** 2)
    slope = 0.0 if denom < 1e-8 else float(np.sum(w * (t - tw) * (x - xw)) / denom)
    intercept = xw - slope * tw
    steps = np.arange(1, h + 1, dtype=np.float64)
    damp_steps = (1.0 - damp ** steps) / max(1e-8, 1.0 - damp)
    # anchor on last value, use damped slope; this avoids large overshoot.
    y = x[-1] + slope * damp_steps
    # Blend a little with full linear extrapolation for long smooth series.
    y_lin = intercept + slope * (n - 1 + steps)
    y = 0.75 * y + 0.25 * y_lin
    return _safe_positive(y, x)


def ses_forecast(x: np.ndarray, h: int, m: int = 1, alpha: float = 0.3) -> np.ndarray:
    x = _clean(x)
    level = float(x[0])
    a = float(alpha)
    for v in x[1:]:
        level = a * float(v) + (1.0 - a) * level
    return np.repeat(level, h)


def theta_forecast(x: np.ndarray, h: int, m: int = 1) -> np.ndarray:
    # Lightweight Theta-style forecast: average of SES level and damped linear extrapolation.
    x = _clean(x)
    ses = ses_forecast(x, h, m, alpha=0.25)
    lin = linear_regression_forecast(x, h, m, damp=0.90)
    y = 0.5 * ses + 0.5 * lin
    return _safe_positive(y, x)


def seasonal_damped_forecast(x: np.ndarray, h: int, m: int) -> np.ndarray:
    x = _clean(x)
    m = int(max(1, m))
    if m <= 1 or len(x) < 2 * m:
        return theta_forecast(x, h, m)
    # Multiplicative seasonal indices with robust fallback.
    eps = 1e-8
    n = len(x)
    t = np.arange(n, dtype=np.float64)
    # moving average trend proxy
    trend = np.convolve(x, np.ones(m) / m, mode="same")
    ratios = x / np.maximum(np.abs(trend), eps)
    seas = np.ones(m, dtype=np.float64)
    for j in range(m):
        vals = ratios[j::m]
        vals = vals[np.isfinite(vals)]
        if vals.size:
            seas[j] = np.median(vals)
    seas = seas / max(np.mean(seas), eps)
    deseas = x / np.maximum(seas[np.arange(n) % m], eps)
    base = theta_forecast(deseas, h, m=1)
    future_seas = seas[(np.arange(n, n + h) % m)]
    y = base * future_seas
    return _safe_positive(y, x)



def log_theta_forecast(x: np.ndarray, h: int, m: int = 1) -> np.ndarray:
    """Theta forecast in log1p space for positive series; often lowers sMAPE."""
    x = _clean(x)
    if np.nanmin(x) < 0:
        return theta_forecast(x, h, m)
    z = np.log1p(np.maximum(x, 0.0))
    y = theta_forecast(z, h, m)
    return np.maximum(np.expm1(y), 0.0)


def recent_seasonal_ratio_forecast(x: np.ndarray, h: int, m: int) -> np.ndarray:
    """Seasonal naive corrected by recent year-over-year ratio/change."""
    x = _clean(x)
    m = int(max(1, m))
    if m <= 1 or len(x) < 2 * m:
        return theta_forecast(x, h, m)
    base = seasonal_naive(x, h, m)
    last = x[-m:]
    prev = x[-2*m:-m]
    if np.nanmin(x) >= 0 and np.all(prev > 1e-8):
        ratio = np.median(last / np.maximum(prev, 1e-8))
        ratio = float(np.clip(ratio, 0.65, 1.55))
        trend_steps = np.linspace(1.0, min(1.0 + 0.15 * h / max(m, 1), 1.25), h)
        y = base * (1.0 + (ratio - 1.0) * trend_steps)
    else:
        diff = np.median(last - prev)
        y = base + diff
    return _safe_positive(y, x)


def ensemble_forecast(x: np.ndarray, h: int, m: int) -> np.ndarray:
    """Conservative average of low-sMAPE anchors."""
    ys = [theta_forecast(x, h, m), log_theta_forecast(x, h, m), seasonal_naive(x, h, m)]
    if m > 1:
        ys.append(seasonal_damped_forecast(x, h, m))
        ys.append(recent_seasonal_ratio_forecast(x, h, m))
    else:
        ys.append(linear_regression_forecast(x, h, m, damp=0.85))
    y = np.mean(np.stack(ys, axis=0), axis=0)
    return _safe_positive(y, _clean(x))


def recent_median_forecast(x: np.ndarray, h: int, m: int = 1) -> np.ndarray:
    """Robust level forecast; useful for intermittent/noisy M4 series and lowers sMAPE outliers."""
    x = _clean(x)
    k = min(len(x), max(3, 2 * int(max(1, m))))
    y = np.repeat(float(np.median(x[-k:])), h)
    return _safe_positive(y, x)


def smape_shrink_forecast(x: np.ndarray, h: int, m: int = 1) -> np.ndarray:
    """Conservative forecast between last value and theta.

    M4 sMAPE can be hurt by over-shooting. This anchor intentionally shrinks
    the trend component while keeping the level information.
    """
    x = _clean(x)
    theta = theta_forecast(x, h, m)
    last = np.repeat(float(x[-1]), h)
    median = recent_median_forecast(x, h, m)
    y = 0.55 * theta + 0.30 * last + 0.15 * median
    return _safe_positive(y, x)


def seasonal_theta_forecast(x: np.ndarray, h: int, m: int) -> np.ndarray:
    """Deseasonalized theta with conservative reseasonalization."""
    x = _clean(x)
    m = int(max(1, m))
    if m <= 1 or len(x) < 2 * m:
        return smape_shrink_forecast(x, h, m)
    eps = 1e-8
    # seasonal indices by median ratio to cycle medians, robust to outliers
    seas = np.ones(m, dtype=np.float64)
    overall = np.median(x[-min(len(x), 4*m):])
    if abs(overall) < eps:
        overall = np.mean(np.abs(x)) + eps
    for j in range(m):
        vals = x[j::m]
        if vals.size:
            seas[j] = np.median(vals[-min(len(vals), 4):]) / overall
    seas = np.clip(seas, 0.25, 4.0)
    seas = seas / max(np.mean(seas), eps)
    deseas = x / np.maximum(np.abs(seas[np.arange(len(x)) % m]), eps)
    base = smape_shrink_forecast(deseas, h, 1)
    future_seas = seas[(np.arange(len(x), len(x) + h) % m)]
    y = base * future_seas
    return _safe_positive(y, x)

def candidate_forecasts(x: np.ndarray, h: int, m: int) -> Dict[str, np.ndarray]:
    x = _clean(x)
    cands: Dict[str, np.ndarray] = {
        "naive": seasonal_naive(x, h, m),
        "mean": mean_forecast(x, h, m),
        "drift085": drift_forecast(x, h, m, damp=0.85),
        "lin090": linear_regression_forecast(x, h, m, damp=0.90),
        "theta": theta_forecast(x, h, m),
        "ses020": ses_forecast(x, h, m, alpha=0.20),
        "ses050": ses_forecast(x, h, m, alpha=0.50),
        "ses080": ses_forecast(x, h, m, alpha=0.80),
        "log_theta": log_theta_forecast(x, h, m),
        "recent_median": recent_median_forecast(x, h, m),
        "smape_shrink": smape_shrink_forecast(x, h, m),
        "ensemble": ensemble_forecast(x, h, m),
    }
    if m > 1:
        cands["seasonal_damped"] = seasonal_damped_forecast(x, h, m)
        cands["seasonal_ratio"] = recent_seasonal_ratio_forecast(x, h, m)
        cands["seasonal_theta"] = seasonal_theta_forecast(x, h, m)
    return cands


def build_stat_validation_arrays(series_dict: Dict[str, np.ndarray], h: int, m: int) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray], List[str]]:
    trues, preds, insamples, names = [], [], [], []
    # global validation chooses the candidate with the best overall OWA.
    method_names = None
    pred_by_method: Dict[str, List[np.ndarray]] = {}
    for sid, arr0 in series_dict.items():
        arr = _clean(arr0)
        if len(arr) <= h + 1:
            continue
        x = arr[:-h]
        y = arr[-h:]
        cands = candidate_forecasts(x, h, m)
        if method_names is None:
            method_names = list(cands.keys())
            pred_by_method = {name: [] for name in method_names}
        for name in method_names:
            pred_by_method[name].append(cands[name])
        trues.append(y)
        insamples.append(x)
        names.append(sid)
    if not trues:
        return np.empty((0, h)), np.empty((0, h)), [], []
    y_true = np.stack(trues, axis=0)
    best_name, best_score = None, float("inf")
    for name, arrs in pred_by_method.items():
        y_pred = np.stack(arrs, axis=0)
        met = m4_metrics(y_true, y_pred, insamples, m)
        # Guarded selection: use OWA as the primary criterion.  The previous
        # sMAPE-first version could lower validation sMAPE slightly but often
        # raised all three test metrics because MASE/OWA were sacrificed.
        score = met["OWA"]
        if score < best_score:
            best_score = score
            best_name = name
    y_best = np.stack(pred_by_method[best_name], axis=0)
    return y_true, y_best, insamples, names


def select_global_stat_method(series_dict: Dict[str, np.ndarray], h: int, m: int) -> str:
    method_scores: Dict[str, List[np.ndarray]] = {}
    trues, insamples = [], []
    for sid, arr0 in series_dict.items():
        arr = _clean(arr0)
        if len(arr) <= h + 1:
            continue
        x, y = arr[:-h], arr[-h:]
        cands = candidate_forecasts(x, h, m)
        if not method_scores:
            method_scores = {k: [] for k in cands}
        for k in method_scores:
            method_scores[k].append(cands[k])
        trues.append(y); insamples.append(x)
    if not trues:
        return "theta"
    y_true = np.stack(trues, axis=0)
    best_name, best_score = "theta", float("inf")
    for name, preds in method_scores.items():
        y_pred = np.stack(preds, axis=0)
        met = m4_metrics(y_true, y_pred, insamples, m)
        if met["OWA"] < best_score:
            best_name, best_score = name, met["OWA"]
    return best_name


def stat_forecast_for_ids(series_dict: Dict[str, np.ndarray], sids: Iterable[str], h: int, m: int, method: str) -> np.ndarray:
    outs = []
    for sid in sids:
        cands = candidate_forecasts(series_dict[str(sid)], h, m)
        outs.append(cands.get(method, cands["theta"]))
    return np.stack(outs, axis=0) if outs else np.empty((0, h))


def select_series_stat_methods(series_dict: Dict[str, np.ndarray], h: int, m: int, default_method: str | None = None) -> Dict[str, str]:
    """Choose the best statistical anchor for each series on its own validation tail.

    This uses only the training insample: arr[:-h] predicts arr[-h:]. The chosen
    method is then reused to forecast the true test horizon from the full arr.
    It usually reduces sMAPE compared with forcing one global method.
    """
    out: Dict[str, str] = {}
    default_method = default_method or select_global_stat_method(series_dict, h, m)
    for sid, arr0 in series_dict.items():
        arr = _clean(arr0)
        if len(arr) <= h + 1:
            out[str(sid)] = default_method
            continue
        x, y = arr[:-h], arr[-h:]
        cands = candidate_forecasts(x, h, m)
        best_name, best_score = default_method, float("inf")
        ins = [x]
        yy = y.reshape(1, -1)
        for name, pred in cands.items():
            met = m4_metrics(yy, pred.reshape(1, -1), ins, m)
            # sMAPE-first score; MASE is retained to avoid pathological anchors.
            score = 0.75 * (met["SMAPE"] / max(met["Naive2_SMAPE"], 1e-8)) + 0.25 * (met["MASE"] / max(met["Naive2_MASE"], 1e-8))
            if score < best_score:
                best_score = score
                best_name = name
        out[str(sid)] = best_name
    return out


def stat_forecast_for_ids_with_methods(series_dict: Dict[str, np.ndarray], sids: Iterable[str], h: int, m: int, methods: Dict[str, str], default_method: str) -> np.ndarray:
    outs = []
    for sid in sids:
        sid = str(sid)
        method = methods.get(sid, default_method)
        cands = candidate_forecasts(series_dict[sid], h, m)
        outs.append(cands.get(method, cands.get(default_method, cands["theta"])))
    return np.stack(outs, axis=0) if outs else np.empty((0, h))


# =========================
# Stronger M4 statistical anchors
# =========================

def _m4_score_single(y_true: np.ndarray, y_pred: np.ndarray, insample: np.ndarray, m: int, smape_w: float = 0.60) -> float:
    """Validation score for one series. Lower is better.

    It is intentionally SMAPE-heavy but still contains MASE, because the user
    wants to mainly reduce SMAPE without sacrificing the second metric.
    """
    met = m4_metrics(y_true.reshape(1, -1), y_pred.reshape(1, -1), [insample], m)
    s_rel = met["SMAPE"] / max(met["Naive2_SMAPE"], 1e-8)
    m_rel = met["MASE"] / max(met["Naive2_MASE"], 1e-8)
    return float(smape_w * s_rel + (1.0 - smape_w) * m_rel)


def _robust_clip_forecast(y: np.ndarray, x: np.ndarray, h: int) -> np.ndarray:
    """Clip only clearly abnormal forecasts; avoids SMAPE explosions."""
    y = np.asarray(y, dtype=np.float64).copy()
    x = _clean(x)
    if x.size < 3:
        return _safe_positive(y, x)
    recent = x[-min(len(x), max(8, 4 * h)):]
    q10, q90 = np.quantile(recent, [0.10, 0.90])
    spread = max(float(q90 - q10), float(np.std(recent)), 1e-8)
    # Use a wide asymmetric band so real trends are not destroyed.
    lower = q10 - 2.50 * spread
    upper = q90 + 2.50 * spread
    if np.nanmin(x) >= 0:
        lower = max(0.0, lower)
    return np.clip(_safe_positive(y, x), lower, upper)


def damped_holt_forecast(x: np.ndarray, h: int, m: int = 1, alpha: float = 0.5, beta: float = 0.1, phi: float = 0.90) -> np.ndarray:
    """Damped Holt forecast without external dependencies."""
    x = _clean(x)
    if len(x) < 3:
        return seasonal_naive(x, h, m)
    level = float(x[0])
    trend = float(x[1] - x[0])
    a, b, ph = float(alpha), float(beta), float(phi)
    for v in x[1:]:
        prev_level = level
        level = a * float(v) + (1.0 - a) * (level + ph * trend)
        trend = b * (level - prev_level) + (1.0 - b) * ph * trend
    steps = np.arange(1, h + 1, dtype=np.float64)
    damp = ph * (1.0 - ph ** steps) / max(1e-8, 1.0 - ph)
    y = level + damp * trend
    return _robust_clip_forecast(y, x, h)


def additive_hw_forecast(x: np.ndarray, h: int, m: int, alpha: float = 0.35, beta: float = 0.05, gamma: float = 0.15, phi: float = 0.90) -> np.ndarray:
    """Simple additive damped Holt-Winters for seasonal subsets."""
    x = _clean(x)
    m = int(max(1, m))
    if m <= 1 or len(x) < 2 * m:
        return damped_holt_forecast(x, h, m, alpha, beta, phi)
    # initialization
    first = x[:m]
    second = x[m:2*m]
    level = float(np.mean(first))
    trend = float((np.mean(second) - np.mean(first)) / max(1, m))
    season = np.zeros(m, dtype=np.float64)
    base = max(abs(level), 1e-8)
    for i in range(m):
        vals = x[i::m]
        if vals.size:
            season[i] = float(np.median(vals[-min(vals.size, 4):]) - np.median(x[-min(len(x), 4*m):]))
    a, b, g, ph = float(alpha), float(beta), float(gamma), float(phi)
    for t, v in enumerate(x):
        idx = t % m
        prev_level = level
        s = season[idx]
        level = a * (float(v) - s) + (1.0 - a) * (level + ph * trend)
        trend = b * (level - prev_level) + (1.0 - b) * ph * trend
        season[idx] = g * (float(v) - level) + (1.0 - g) * s
    y = np.empty(h, dtype=np.float64)
    for k in range(1, h + 1):
        damp = ph * (1.0 - ph ** k) / max(1e-8, 1.0 - ph)
        y[k - 1] = level + damp * trend + season[(len(x) + k - 1) % m]
    return _robust_clip_forecast(y, x, h)


def multiplicative_hw_forecast(x: np.ndarray, h: int, m: int, alpha: float = 0.35, beta: float = 0.05, gamma: float = 0.15, phi: float = 0.90) -> np.ndarray:
    """Multiplicative seasonal version in log space; useful for positive seasonal M4."""
    x = _clean(x)
    if np.nanmin(x) < 0 or int(max(1, m)) <= 1:
        return additive_hw_forecast(x, h, m, alpha, beta, gamma, phi)
    offset = max(1e-6, 0.01 * float(np.nanmedian(x[x > 0])) if np.any(x > 0) else 1e-6)
    z = np.log(np.maximum(x, 0.0) + offset)
    yz = additive_hw_forecast(z, h, m, alpha, beta, gamma, phi)
    y = np.exp(yz) - offset
    return _robust_clip_forecast(y, x, h)


def local_level_trend_forecast(x: np.ndarray, h: int, m: int = 1) -> np.ndarray:
    """Blend recent level and recent trend. Strong for short M4 horizons."""
    x = _clean(x)
    if len(x) < 2:
        return np.repeat(x[-1], h)
    k1 = min(len(x), max(3, int(max(1, m))))
    k2 = min(len(x), max(6, 2 * int(max(1, m))))
    level = 0.65 * float(np.mean(x[-k1:])) + 0.35 * float(np.median(x[-k2:]))
    if len(x) >= k2:
        recent = float(np.mean(x[-k1:]))
        prev = float(np.mean(x[-k2:-k1])) if k2 > k1 else float(x[-2])
        slope = (recent - prev) / max(1, k1)
    else:
        slope = float(np.median(np.diff(x[-k1:])))
    steps = np.arange(1, h + 1, dtype=np.float64)
    # Very damped trend: helps MASE but avoids SMAPE over-shooting.
    damp = (1.0 - 0.88 ** steps) / (1.0 - 0.88)
    y = level + slope * damp
    return _robust_clip_forecast(y, x, h)


def validation_tuned_anchor_forecast(x: np.ndarray, h: int, m: int) -> np.ndarray:
    """Select and average the best few anchors on rolling validation tails of the same series.

    This is the main change in this version. The original code selected one
    global statistical method; that often leaves SMAPE/MASE on the table. This
    function validates many conservative anchors on several cut points inside
    each series, then forecasts the real horizon from the full series.
    """
    x = _clean(x)
    if len(x) <= h + 2:
        return smape_shrink_forecast(x, h, m)

    def make_cands(z: np.ndarray) -> Dict[str, np.ndarray]:
        c = candidate_forecasts(z, h, m)
        # Add parameterized Holt/HW candidates. Keep the grid small so it is fast.
        for a in (0.25, 0.45, 0.65):
            for b in (0.03, 0.10):
                for ph in (0.85, 0.92, 0.97):
                    c[f"holt_a{a}_b{b}_p{ph}"] = damped_holt_forecast(z, h, m, a, b, ph)
        c["local_level_trend"] = local_level_trend_forecast(z, h, m)
        if int(max(1, m)) > 1 and len(z) >= 2 * int(max(1, m)):
            for a in (0.25, 0.45):
                for g in (0.08, 0.18):
                    c[f"ahw_a{a}_g{g}"] = additive_hw_forecast(z, h, m, alpha=a, beta=0.05, gamma=g, phi=0.90)
                    c[f"mhw_a{a}_g{g}"] = multiplicative_hw_forecast(z, h, m, alpha=a, beta=0.05, gamma=g, phi=0.90)
        return c

    # Rolling validation cut points: last h, 2h, 3h when possible.
    cuts = []
    for mult in (1, 2, 3):
        cut = len(x) - mult * h
        if cut >= max(3, min(len(x) - h, h // 2 + 2)):
            cuts.append(cut)
    if not cuts:
        cuts = [len(x) - h]

    scores: Dict[str, List[float]] = {}
    for cut in cuts:
        z = x[:cut]
        y = x[cut:cut + h]
        if len(y) < h:
            continue
        cands = make_cands(z)
        for name, pred in cands.items():
            try:
                scores.setdefault(name, []).append(_m4_score_single(y, pred, z, m, smape_w=0.58))
            except Exception:
                continue
    if not scores:
        return smape_shrink_forecast(x, h, m)

    ranked = sorted(((float(np.mean(v)), k) for k, v in scores.items() if len(v) > 0), key=lambda t: t[0])
    final_cands = make_cands(x)
    # Average top 3 close candidates instead of trusting a single winner.
    top_names = [name for _, name in ranked[:3] if name in final_cands]
    if not top_names:
        top_names = [ranked[0][1]]
    weights = np.array([1.0 / (ranked.index((score, name)) + 1) if (score, name) in ranked else 1.0 for score, name in ranked[:len(top_names)]], dtype=np.float64)
    # Simpler and deterministic weights for top candidates.
    base_w = np.array([0.55, 0.30, 0.15], dtype=np.float64)[:len(top_names)]
    base_w = base_w / base_w.sum()
    ys = np.stack([final_cands[n] for n in top_names], axis=0)
    y = np.sum(ys * base_w[:, None], axis=0)
    return _robust_clip_forecast(y, x, h)


def candidate_forecasts_plus(x: np.ndarray, h: int, m: int) -> Dict[str, np.ndarray]:
    """Extended but still fast candidate set used by the final version.

    Important: this intentionally does NOT include validation_tuned_anchor_forecast
    to avoid recursive per-series cross-validation over all 100k M4 series.
    """
    c = candidate_forecasts(x, h, m)
    c["local_level_trend"] = local_level_trend_forecast(x, h, m)
    for a, b, ph in ((0.30, 0.05, 0.88), (0.45, 0.08, 0.92), (0.65, 0.10, 0.96)):
        c[f"holt_a{a}_b{b}_p{ph}"] = damped_holt_forecast(x, h, m, alpha=a, beta=b, phi=ph)
    if int(max(1, m)) > 1:
        c["additive_hw"] = additive_hw_forecast(x, h, m)
        c["multiplicative_hw"] = multiplicative_hw_forecast(x, h, m)
    return c


def select_series_stat_methods_cv(series_dict: Dict[str, np.ndarray], h: int, m: int, default_method: str | None = None) -> Dict[str, str]:
    """Per-series method selection with multi-cut CV, not one-tail overfitting."""
    out: Dict[str, str] = {}
    default_method = default_method or "cv_tuned_anchor"
    for sid, arr0 in series_dict.items():
        arr = _clean(arr0)
        if len(arr) <= h + 2:
            out[str(sid)] = default_method
            continue
        scores: Dict[str, List[float]] = {}
        for mult in (1, 2, 3):
            cut = len(arr) - mult * h
            if cut < max(3, h // 2 + 2):
                continue
            x_cv = arr[:cut]
            y_cv = arr[cut:cut + h]
            if len(y_cv) < h:
                continue
            cands = candidate_forecasts_plus(x_cv, h, m)
            for name, pred in cands.items():
                try:
                    scores.setdefault(name, []).append(_m4_score_single(y_cv, pred, x_cv, m, smape_w=0.55))
                except Exception:
                    continue
        if not scores:
            out[str(sid)] = default_method
            continue
        # Require the candidate to be tested at least once; choose SMAPE-heavy combined score.
        best_name = min(scores.items(), key=lambda kv: float(np.mean(kv[1])))[0]
        out[str(sid)] = best_name
    return out


def stat_forecast_for_ids_with_methods_cv(series_dict: Dict[str, np.ndarray], sids: Iterable[str], h: int, m: int, methods: Dict[str, str], default_method: str = "cv_tuned_anchor") -> np.ndarray:
    outs = []
    for sid in sids:
        sid = str(sid)
        cands = candidate_forecasts_plus(series_dict[sid], h, m)
        method = methods.get(sid, default_method)
        outs.append(cands.get(method, cands.get(default_method, cands.get("theta"))))
    return np.stack(outs, axis=0) if outs else np.empty((0, h))
