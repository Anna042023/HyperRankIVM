from __future__ import annotations

import os
import random
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset


DATASET_FILE_CANDIDATES = {
    "ETTh1": ["ETTh1.csv"],
    "ETTh2": ["ETTh2.csv"],
    "ETTm1": ["ETTm1.csv"],
    "ETTm2": ["ETTm2.csv"],
    "Weather": ["weather.csv", "Weather.csv"],
    "Electricity": ["electricity.csv", "Electricity.csv"],
    "Traffic": ["traffic.csv", "Traffic.csv"],
}


@dataclass
class DataBundle:
    variable_names: List[str]
    feature_names: List[str]
    target_name: str
    target_index: int
    feature_indices: List[int]
    train_array: np.ndarray
    val_array: np.ndarray
    test_array: np.ndarray
    scaler: Optional[StandardScaler]
    raw_df: pd.DataFrame
    few_shot_train_raw: Optional[np.ndarray] = None


class SequenceWindowDataset(Dataset):
    def __init__(self, array: np.ndarray, lookback: int, horizon: int):
        self.array = array.astype(np.float32)
        self.lookback = lookback
        self.horizon = horizon
        self.length = max(0, len(array) - lookback - horizon + 1)

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int):
        x = self.array[idx: idx + self.lookback]
        y = self.array[idx + self.lookback: idx + self.lookback + self.horizon]
        return torch.from_numpy(x), torch.from_numpy(y)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_dataset_path(data_root: str, dataset: str) -> str:
    if dataset not in DATASET_FILE_CANDIDATES:
        raise ValueError(f"Unsupported dataset: {dataset}")
    for candidate in DATASET_FILE_CANDIDATES[dataset]:
        path = os.path.join(data_root, candidate)
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"Could not find file for dataset {dataset} under {data_root}. Tried: {DATASET_FILE_CANDIDATES[dataset]}")


def _split_values_like_reference(values: np.ndarray, dataset: str, lookback: int):
    if dataset in {"ETTh1", "ETTh2"}:
        border1s = [0, 12 * 30 * 24 - lookback, 12 * 30 * 24 + 4 * 30 * 24 - lookback]
        border2s = [12 * 30 * 24, 12 * 30 * 24 + 4 * 30 * 24, 12 * 30 * 24 + 8 * 30 * 24]
    elif dataset in {"ETTm1", "ETTm2"}:
        border1s = [0, 12 * 30 * 24 * 4 - lookback, 12 * 30 * 24 * 4 + 4 * 30 * 24 * 4 - lookback]
        border2s = [12 * 30 * 24 * 4, 12 * 30 * 24 * 4 + 4 * 30 * 24 * 4, 12 * 30 * 24 * 4 + 8 * 30 * 24 * 4]
    else:
        n = len(values)
        num_train = int(n * 0.7)
        num_test = int(n * 0.2)
        num_val = n - num_train - num_test
        border1s = [0, num_train - lookback, n - num_test - lookback]
        border2s = [num_train, num_train + num_val, n]
    return values[border1s[0]:border2s[0]], values[border1s[1]:border2s[1]], values[border1s[2]:border2s[2]]



def _few_shot_train_slice_length(train_len: int, lookback: int, horizon: int, ratio: float) -> int:
    """Return a raw time-series length that yields approximately ratio of train windows.

    The forecasting training samples are sliding windows.  If we simply keep
    ratio * train_len raw points, the actual number of windows can be much less
    than 10%, especially for large horizons.  Therefore this function computes
    the number of available windows first and then keeps enough raw points to
    produce exactly ceil(ratio * num_windows) windows whenever possible.
    """
    ratio = float(ratio)
    if ratio <= 0 or ratio > 1:
        raise ValueError(f"few_shot_ratio must be in (0, 1], got {ratio}")
    if ratio >= 1.0:
        return int(train_len)
    full_windows = max(0, train_len - lookback - horizon + 1)
    if full_windows <= 0:
        return int(train_len)
    keep_windows = max(1, int(np.ceil(full_windows * ratio)))
    keep_len = keep_windows + lookback + horizon - 1
    return int(min(train_len, max(lookback + horizon, keep_len)))


def apply_few_shot_to_train_array(
    train_raw: np.ndarray,
    lookback: int,
    horizon: int,
    ratio: float = 1.0,
    method: str = "front",
    seed: int = 42,
) -> np.ndarray:
    """Keep only a few-shot subset of the original training split.

    method="front" follows the common chronological low-resource protocol: use
    the earliest 10% training windows and never touch the remaining training
    portion.  method="random_contiguous" keeps one contiguous block with the
    same length; it is provided only for ablation.
    """
    ratio = float(ratio)
    if ratio >= 1.0:
        return train_raw
    keep_len = _few_shot_train_slice_length(len(train_raw), lookback, horizon, ratio)
    if keep_len >= len(train_raw):
        return train_raw

    method = str(method).lower()
    if method == "front":
        start = 0
    elif method == "random_contiguous":
        rng = np.random.default_rng(seed)
        start = int(rng.integers(0, len(train_raw) - keep_len + 1))
    else:
        raise ValueError(f"Unsupported few_shot_method={method}. Use 'front' or 'random_contiguous'.")
    end = start + keep_len
    return train_raw[start:end]

def load_csv_dataset(
    data_root: str,
    dataset: str,
    lookback: int,
    scale: bool = True,
    horizon: int = 96,
    few_shot_ratio: float = 1.0,
    few_shot_method: str = "front",
    seed: int = 42,
    scaler_source: str = "full_train",
) -> DataBundle:
    path = resolve_dataset_path(data_root, dataset)
    df = pd.read_csv(path)

    first_col = df.columns[0]
    if str(first_col).lower() in {"date", "datetime", "time", "timestamp"}:
        value_df = df.iloc[:, 1:].copy()
    else:
        value_df = df.copy()

    value_df = value_df.select_dtypes(include=[np.number]).copy()
    if value_df.shape[1] < 2:
        raise ValueError(f"Dataset {dataset} must contain at least two numeric columns after dropping the time column.")

    variable_names = [str(c) for c in value_df.columns]
    target_index = len(variable_names) - 1
    values = value_df.values.astype(np.float32)
    train_raw, val_raw, test_raw = _split_values_like_reference(values, dataset, lookback)

    original_train_len = len(train_raw)
    full_train_raw = train_raw.copy()
    few_shot_train_raw = apply_few_shot_to_train_array(
        train_raw,
        lookback=lookback,
        horizon=horizon,
        ratio=few_shot_ratio,
        method=few_shot_method,
        seed=seed,
    )
    if few_shot_ratio < 1.0:
        full_windows = max(0, original_train_len - lookback - horizon + 1)
        kept_windows = max(0, len(few_shot_train_raw) - lookback - horizon + 1)
        print(
            f"[Few-shot] ratio={few_shot_ratio:.3f}, method={few_shot_method}, "
            f"train_raw_len={len(few_shot_train_raw)}/{original_train_len}, "
            f"train_windows={kept_windows}/{full_windows}, scaler_source={scaler_source}",
            flush=True,
        )

    scaler = None
    if scale:
        scaler = StandardScaler()
        scaler_source = str(scaler_source).lower()
        if scaler_source == "full_train":
            # Few-shot forecasting trains on 10% samples, but uses the standard
            # train-split normalization statistics. This prevents the first 10%
            # segment from creating a biased z-score scale and usually fixes the
            # very large validation/test errors seen with prefix-only scaling.
            scaler.fit(full_train_raw)
        elif scaler_source == "few_shot":
            scaler.fit(few_shot_train_raw)
        else:
            raise ValueError("scaler_source must be 'full_train' or 'few_shot'")
        train = scaler.transform(few_shot_train_raw).astype(np.float32)
        val = scaler.transform(val_raw).astype(np.float32)
        test = scaler.transform(test_raw).astype(np.float32)
    else:
        train, val, test = few_shot_train_raw, val_raw, test_raw

    return DataBundle(
        variable_names=variable_names,
        feature_names=variable_names[:-1],
        target_name=variable_names[-1],
        target_index=target_index,
        feature_indices=list(range(target_index)),
        train_array=train,
        val_array=val,
        test_array=test,
        scaler=scaler,
        raw_df=df,
        few_shot_train_raw=few_shot_train_raw,
    )


def build_dataloaders(bundle: DataBundle, lookback: int, horizon: int, batch_size: int, num_workers: int = 0, drop_last: bool = True):
    train_ds = SequenceWindowDataset(bundle.train_array, lookback, horizon)
    val_ds = SequenceWindowDataset(bundle.val_array, lookback, horizon)
    test_ds = SequenceWindowDataset(bundle.test_array, lookback, horizon)
    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, drop_last=drop_last),
        DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, drop_last=drop_last),
        DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, drop_last=drop_last),
    )


def compute_mae_mse(pred: np.ndarray, true: np.ndarray) -> Dict[str, float]:
    pred = np.asarray(pred)
    true = np.asarray(true)
    return {
        "mae": float(np.mean(np.abs(pred - true))),
        "mse": float(np.mean((pred - true) ** 2)),
    }
