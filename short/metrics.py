from __future__ import annotations

from typing import Dict, Iterable
import numpy as np


def smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    denom = np.abs(y_true) + np.abs(y_pred)
    val = 200.0 * np.abs(y_pred - y_true) / np.maximum(denom, 1e-8)
    return float(np.mean(val))


def mase_denom(insample: np.ndarray, seasonality: int) -> float:
    x = np.asarray(insample, dtype=np.float64)
    m = int(max(1, seasonality))
    if len(x) <= m:
        if len(x) <= 1:
            return 1.0
        d = np.mean(np.abs(np.diff(x)))
    else:
        d = np.mean(np.abs(x[m:] - x[:-m]))
    return float(max(d, 1e-8))


def mase(y_true: np.ndarray, y_pred: np.ndarray, insamples: Iterable[np.ndarray], seasonality: int) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    vals = []
    for i, ins in enumerate(insamples):
        denom = mase_denom(ins, seasonality)
        vals.append(np.mean(np.abs(y_true[i] - y_pred[i])) / denom)
    return float(np.mean(vals)) if vals else float("nan")


def seasonal_naive_forecast(insample: np.ndarray, horizon: int, seasonality: int) -> np.ndarray:
    x = np.asarray(insample, dtype=np.float64)
    h = int(horizon)
    m = int(max(1, seasonality))
    if len(x) == 0:
        return np.zeros(h, dtype=np.float64)
    if m <= 1 or len(x) < m:
        return np.repeat(x[-1], h)
    last = x[-m:]
    return np.asarray([last[i % m] for i in range(h)], dtype=np.float64)


def m4_metrics(y_true: np.ndarray, y_pred: np.ndarray, insamples: Iterable[np.ndarray], seasonality: int) -> Dict[str, float]:
    insamples = list(insamples)
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    naive = np.stack([seasonal_naive_forecast(ins, y_true.shape[1], seasonality) for ins in insamples], axis=0)

    model_smape = smape(y_true, y_pred)
    model_mase = mase(y_true, y_pred, insamples, seasonality)
    naive_smape = smape(y_true, naive)
    naive_mase = mase(y_true, naive, insamples, seasonality)
    owa = 0.5 * ((model_smape / max(naive_smape, 1e-8)) + (model_mase / max(naive_mase, 1e-8)))
    return {
        "SMAPE": float(model_smape),
        "MASE": float(model_mase),
        "OWA": float(owa),
        "Naive2_SMAPE": float(naive_smape),
        "Naive2_MASE": float(naive_mase),
    }
