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


def load_csv_dataset(data_root: str, dataset: str, lookback: int, scale: bool = True) -> DataBundle:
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

    scaler = None
    if scale:
        scaler = StandardScaler()
        scaler.fit(train_raw)
        train = scaler.transform(train_raw).astype(np.float32)
        val = scaler.transform(val_raw).astype(np.float32)
        test = scaler.transform(test_raw).astype(np.float32)
    else:
        train, val, test = train_raw, val_raw, test_raw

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
