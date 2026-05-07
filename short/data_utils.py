from __future__ import annotations

import os
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from config import M4_HORIZONS, M4_LOOKBACK, M4_SEASONALITY


@dataclass
class M4Bundle:
    subset: str
    variable_names: List[str]
    feature_names: List[str]
    target_name: str
    target_index: int
    train_array: np.ndarray
    val_array: np.ndarray
    test_array: np.ndarray
    scaler: Optional[object]
    train_series: Dict[str, np.ndarray]
    test_series: Dict[str, np.ndarray]
    seasonal_period: int
    horizon: int
    lookback: int


class M4WindowDataset(Dataset):
    """M4 单变量滑窗数据集。

    返回：x_norm, y_norm, x_raw, y_raw, scale, insample_raw
    其中 x_norm/y_norm 用于训练，raw 用于 sMAPE/MASE/OWA 评估。
    """

    def __init__(
        self,
        series_dict: Dict[str, np.ndarray],
        lookback: int,
        horizon: int,
        mode: str,
        test_dict: Optional[Dict[str, np.ndarray]] = None,
        max_windows_per_series: int = 8,
        pad_short_series: bool = True,
    ):
        assert mode in {"train", "val", "test"}
        self.series_dict = series_dict
        self.test_dict = test_dict or {}
        self.lookback = int(lookback)
        self.horizon = int(horizon)
        self.mode = mode
        self.max_windows_per_series = int(max_windows_per_series)
        self.pad_short_series = bool(pad_short_series)
        self.samples: List[Tuple[str, int]] = []
        self._build_index()

    @staticmethod
    def _clean_values(row: pd.Series) -> np.ndarray:
        vals = pd.to_numeric(row, errors="coerce").dropna().values.astype(np.float32)
        return vals

    def _maybe_pad(self, arr: np.ndarray, need: int) -> np.ndarray:
        if len(arr) >= need:
            return arr.astype(np.float32)
        if not self.pad_short_series:
            return arr.astype(np.float32)
        if len(arr) == 0:
            arr = np.zeros(1, dtype=np.float32)
        pad_len = need - len(arr)
        pad_val = float(arr[0])
        return np.concatenate([np.full(pad_len, pad_val, dtype=np.float32), arr.astype(np.float32)], axis=0)

    def _build_index(self) -> None:
        for sid, arr0 in self.series_dict.items():
            arr = self._maybe_pad(arr0, self.lookback + self.horizon)
            n = len(arr)
            if self.mode == "train":
                max_start = n - self.lookback - self.horizon
                if max_start < 0:
                    continue
                if max_start + 1 <= self.max_windows_per_series:
                    starts = list(range(max_start + 1))
                else:
                    # 更重视最近窗口，同时均匀覆盖早期窗口。
                    starts = np.linspace(0, max_start, self.max_windows_per_series, dtype=np.int64).tolist()
                for s in starts:
                    self.samples.append((sid, int(s)))
            elif self.mode == "val":
                # 用训练序列最后 horizon 做验证，不使用 Test 文件。
                if n >= self.lookback + self.horizon:
                    self.samples.append((sid, n - self.lookback - self.horizon))
            else:
                # 测试：输入为完整训练序列最后 lookback，标签为 Test 文件 horizon。
                if sid in self.test_dict and len(self.test_dict[sid]) >= self.horizon:
                    self.samples.append((sid, -1))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        sid, start = self.samples[idx]
        train_arr = self._maybe_pad(self.series_dict[sid], self.lookback + self.horizon)
        if self.mode == "test":
            x_raw = self._maybe_pad(train_arr, self.lookback)[-self.lookback:]
            y_raw = self.test_dict[sid][: self.horizon].astype(np.float32)
        else:
            x_raw = train_arr[start: start + self.lookback].astype(np.float32)
            y_raw = train_arr[start + self.lookback: start + self.lookback + self.horizon].astype(np.float32)

        # per-window instance normalization，适合 M4 不同量级序列。
        center = float(np.mean(x_raw))
        scale = float(np.std(x_raw))
        if scale < 1e-5:
            scale = float(np.mean(np.abs(np.diff(x_raw)))) if len(x_raw) > 1 else 1.0
        if scale < 1e-5:
            scale = 1.0
        x = (x_raw - center) / scale
        y = (y_raw - center) / scale

        return (
            torch.from_numpy(x[:, None].astype(np.float32)),
            torch.from_numpy(y[:, None].astype(np.float32)),
            torch.from_numpy(x_raw[:, None].astype(np.float32)),
            torch.from_numpy(y_raw[:, None].astype(np.float32)),
            torch.tensor([center, scale], dtype=torch.float32),
            sid,
        )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _read_m4_csv(path: str) -> Dict[str, np.ndarray]:
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    df = pd.read_csv(path)
    id_col = df.columns[0]
    out: Dict[str, np.ndarray] = {}
    for _, row in df.iterrows():
        sid = str(row[id_col])
        vals = pd.to_numeric(row.drop(labels=[id_col]), errors="coerce").dropna().values.astype(np.float32)
        out[sid] = vals
    return out


def resolve_m4_paths(data_root: str, subset: str) -> Tuple[str, str]:
    train_path = os.path.join(data_root, "Train", f"{subset}-train.csv")
    test_path = os.path.join(data_root, "Test", f"{subset}-test.csv")
    return train_path, test_path


def load_m4_dataset(data_root: str, subset: str, lookback: int = 0, horizon: int = 0) -> M4Bundle:
    if subset not in M4_HORIZONS:
        raise ValueError(f"Unsupported M4 subset: {subset}. Choose from {list(M4_HORIZONS)}")
    h = int(horizon or M4_HORIZONS[subset])
    lb = int(lookback or M4_LOOKBACK[subset])
    train_path, test_path = resolve_m4_paths(data_root, subset)
    train_series = _read_m4_csv(train_path)
    test_series = _read_m4_csv(test_path)

    # 以下字段保持和 long 代码 DataBundle 接口相似。
    dummy = np.zeros((min(1024, max(1, len(train_series))), 1), dtype=np.float32)
    return M4Bundle(
        subset=subset,
        variable_names=["value"],
        feature_names=[],
        target_name="value",
        target_index=0,
        train_array=dummy,
        val_array=dummy,
        test_array=dummy,
        scaler=None,
        train_series=train_series,
        test_series=test_series,
        seasonal_period=M4_SEASONALITY[subset],
        horizon=h,
        lookback=lb,
    )


def build_m4_dataloaders(bundle: M4Bundle, batch_size: int, num_workers: int, drop_last: bool, max_windows_per_series: int, pad_short_series: bool):
    train_ds = M4WindowDataset(
        bundle.train_series, bundle.lookback, bundle.horizon,
        mode="train", max_windows_per_series=max_windows_per_series, pad_short_series=pad_short_series,
    )
    val_ds = M4WindowDataset(
        bundle.train_series, bundle.lookback, bundle.horizon,
        mode="val", max_windows_per_series=1, pad_short_series=pad_short_series,
    )
    test_ds = M4WindowDataset(
        bundle.train_series, bundle.lookback, bundle.horizon,
        mode="test", test_dict=bundle.test_series, max_windows_per_series=1, pad_short_series=pad_short_series,
    )
    pin = torch.cuda.is_available()
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, drop_last=drop_last, pin_memory=pin)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, drop_last=False, pin_memory=pin)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, drop_last=False, pin_memory=pin)
    return train_loader, val_loader, test_loader
