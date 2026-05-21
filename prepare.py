"""
Fixed data preparation and evaluation for housing-price regression.

This module owns the train/validation split, feature preprocessing, target
transform, dataloaders, and final validation metric used by autonomous
experiments. Models in train.py should import these helpers instead of
reimplementing preprocessing or evaluation.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
import torch

# ---------------------------------------------------------------------------
# Constants (fixed, do not modify during experiments)
# ---------------------------------------------------------------------------

TIME_BUDGET = 300
DATA_PATH = os.path.join(os.path.dirname(__file__), "Housing.csv")
TARGET_COLUMN = "price"
VAL_FRACTION = 0.2
RANDOM_SEED = 42

NUMERIC_COLUMNS = ["area", "bedrooms", "bathrooms", "stories", "parking"]
BINARY_COLUMNS = [
    "mainroad",
    "guestroom",
    "basement",
    "hotwaterheating",
    "airconditioning",
    "prefarea",
]
FURNISHING_ORDER = ["furnished", "semi-furnished", "unfurnished"]


@dataclass(frozen=True)
class TargetTransform:
    """Log-price transform metadata fit on the training split."""

    mean: float
    std: float

    def transform(self, prices: np.ndarray) -> np.ndarray:
        return (np.log1p(prices) - self.mean) / self.std

    def inverse_tensor(self, values: torch.Tensor) -> torch.Tensor:
        return torch.expm1(values * self.std + self.mean)


@dataclass(frozen=True)
class HousingData:
    x_train: torch.Tensor
    y_train: torch.Tensor
    price_train: torch.Tensor
    x_val: torch.Tensor
    y_val: torch.Tensor
    price_val: torch.Tensor
    feature_names: list[str]
    numeric_mean: dict[str, float]
    numeric_std: dict[str, float]
    target_transform: TargetTransform

    @property
    def input_dim(self) -> int:
        return len(self.feature_names)

    @property
    def train_size(self) -> int:
        return self.x_train.size(0)

    @property
    def val_size(self) -> int:
        return self.x_val.size(0)


_DATA_CACHE: HousingData | None = None


def _split_indices(num_rows: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(RANDOM_SEED)
    indices = rng.permutation(num_rows)
    val_size = max(1, int(round(num_rows * VAL_FRACTION)))
    val_idx = np.sort(indices[:val_size])
    train_idx = np.sort(indices[val_size:])
    return train_idx, val_idx


def _encode_features(df: pd.DataFrame, train_df: pd.DataFrame) -> tuple[np.ndarray, list[str], dict[str, float], dict[str, float]]:
    parts: list[np.ndarray] = []
    feature_names: list[str] = []
    numeric_mean: dict[str, float] = {}
    numeric_std: dict[str, float] = {}

    for column in NUMERIC_COLUMNS:
        mean = float(train_df[column].mean())
        std = float(train_df[column].std(ddof=0))
        if std == 0:
            std = 1.0
        numeric_mean[column] = mean
        numeric_std[column] = std
        parts.append(((df[column].to_numpy(dtype=np.float32) - mean) / std)[:, None])
        feature_names.append(column)

    for column in BINARY_COLUMNS:
        values = df[column].map({"yes": 1.0, "no": 0.0})
        if values.isna().any():
            bad = sorted(df.loc[values.isna(), column].unique())
            raise ValueError(f"Unexpected values in {column}: {bad}")
        parts.append(values.to_numpy(dtype=np.float32)[:, None])
        feature_names.append(column)

    furnishing = df["furnishingstatus"]
    unknown = sorted(set(furnishing.unique()) - set(FURNISHING_ORDER))
    if unknown:
        raise ValueError(f"Unexpected furnishingstatus values: {unknown}")
    for value in FURNISHING_ORDER:
        parts.append((furnishing == value).to_numpy(dtype=np.float32)[:, None])
        feature_names.append(f"furnishingstatus_{value}")

    return np.concatenate(parts, axis=1).astype(np.float32), feature_names, numeric_mean, numeric_std


def load_housing_data() -> HousingData:
    """Load Housing.csv and return tensors with fixed preprocessing."""

    global _DATA_CACHE
    if _DATA_CACHE is not None:
        return _DATA_CACHE

    df = pd.read_csv(DATA_PATH)
    expected = [TARGET_COLUMN, *NUMERIC_COLUMNS, *BINARY_COLUMNS, "furnishingstatus"]
    missing = [column for column in expected if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in {DATA_PATH}: {missing}")

    train_idx, val_idx = _split_indices(len(df))
    train_df = df.iloc[train_idx]

    features, feature_names, numeric_mean, numeric_std = _encode_features(df, train_df)
    prices = df[TARGET_COLUMN].to_numpy(dtype=np.float32)

    log_train_prices = np.log1p(prices[train_idx])
    target_transform = TargetTransform(
        mean=float(log_train_prices.mean()),
        std=float(log_train_prices.std() or 1.0),
    )
    targets = target_transform.transform(prices).astype(np.float32)

    _DATA_CACHE = HousingData(
        x_train=torch.tensor(features[train_idx], dtype=torch.float32),
        y_train=torch.tensor(targets[train_idx, None], dtype=torch.float32),
        price_train=torch.tensor(prices[train_idx, None], dtype=torch.float32),
        x_val=torch.tensor(features[val_idx], dtype=torch.float32),
        y_val=torch.tensor(targets[val_idx, None], dtype=torch.float32),
        price_val=torch.tensor(prices[val_idx, None], dtype=torch.float32),
        feature_names=feature_names,
        numeric_mean=numeric_mean,
        numeric_std=numeric_std,
        target_transform=target_transform,
    )
    return _DATA_CACHE


def get_input_dim() -> int:
    return load_housing_data().input_dim


def _resolve_device(device: str | torch.device | None = None) -> torch.device:
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _resolve_model_device(model: torch.nn.Module, device: str | torch.device | None = None) -> torch.device:
    if device is not None:
        return torch.device(device)
    try:
        return next(model.parameters()).device
    except StopIteration:
        return _resolve_device()


def make_dataloader(
    split: str,
    batch_size: int,
    shuffle: bool = True,
    device: str | torch.device | None = None,
) -> Iterable[tuple[torch.Tensor, torch.Tensor]]:
    """Infinite dataloader yielding feature and transformed-target batches."""

    if split not in {"train", "val"}:
        raise ValueError("split must be 'train' or 'val'")
    data = load_housing_data()
    x = data.x_train if split == "train" else data.x_val
    y = data.y_train if split == "train" else data.y_val
    device = _resolve_device(device)
    generator = torch.Generator()
    generator.manual_seed(RANDOM_SEED if split == "train" else RANDOM_SEED + 1)

    while True:
        if shuffle:
            order = torch.randperm(x.size(0), generator=generator)
        else:
            order = torch.arange(x.size(0))
        for start in range(0, x.size(0), batch_size):
            idx = order[start:start + batch_size]
            yield x[idx].to(device), y[idx].to(device)


def iter_batches(
    split: str,
    batch_size: int,
    device: str | torch.device | None = None,
) -> Iterable[tuple[torch.Tensor, torch.Tensor]]:
    """Finite non-shuffled batches for evaluation or diagnostics."""

    if split not in {"train", "val"}:
        raise ValueError("split must be 'train' or 'val'")
    data = load_housing_data()
    x = data.x_train if split == "train" else data.x_val
    y = data.y_train if split == "train" else data.y_val
    device = _resolve_device(device)
    for start in range(0, x.size(0), batch_size):
        yield x[start:start + batch_size].to(device), y[start:start + batch_size].to(device)


def inverse_transform_target(values: torch.Tensor) -> torch.Tensor:
    return load_housing_data().target_transform.inverse_tensor(values)


def r2_score(y_true: torch.Tensor, y_pred: torch.Tensor) -> float:
    y_true = y_true.float().view(-1)
    y_pred = y_pred.float().view(-1)
    ss_res = torch.sum((y_true - y_pred) ** 2)
    ss_tot = torch.sum((y_true - y_true.mean()) ** 2)
    if ss_tot.item() == 0:
        return 0.0
    return (1 - ss_res / ss_tot).item()


@torch.no_grad()
def predict_prices(
    model: torch.nn.Module,
    batch_size: int | None = None,
    device: str | torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return validation true prices and predicted prices on original scale."""

    data = load_housing_data()
    batch_size = batch_size or data.val_size
    device = _resolve_model_device(model, device)
    model.eval()
    predictions = []
    for x, _ in iter_batches("val", batch_size=batch_size, device=device):
        pred_target = model(x)
        predictions.append(inverse_transform_target(pred_target.detach().cpu()))
    return data.price_val, torch.cat(predictions, dim=0)


@torch.no_grad()
def evaluate_accuracy(
    model: torch.nn.Module,
    batch_size: int | None = None,
    device: str | torch.device | None = None,
) -> float:
    """Final fixed metric: validation R² on original house prices."""

    y_true, y_pred = predict_prices(model, batch_size=batch_size, device=device)
    return r2_score(y_true, y_pred)


@torch.no_grad()
def evaluate_regression_metrics(
    model: torch.nn.Module,
    batch_size: int | None = None,
    device: str | torch.device | None = None,
) -> dict[str, float]:
    """Return R² plus companion error metrics for logging."""

    y_true, y_pred = predict_prices(model, batch_size=batch_size, device=device)
    error = y_pred.view(-1) - y_true.view(-1)
    return {
        "accuracy": r2_score(y_true, y_pred),
        "val_mae": error.abs().mean().item(),
        "val_rmse": error.square().mean().sqrt().item(),
    }


def print_summary() -> None:
    data = load_housing_data()
    prices = torch.cat([data.price_train, data.price_val]).view(-1)
    print("Housing regression data ready")
    print(f"data_path:        {DATA_PATH}")
    print(f"rows:             {data.train_size + data.val_size}")
    print(f"train_rows:       {data.train_size}")
    print(f"val_rows:         {data.val_size}")
    print(f"input_dim:        {data.input_dim}")
    print(f"target:           {TARGET_COLUMN}")
    print(f"metric:           accuracy = validation R^2 (higher is better)")
    print(f"price_min:        {prices.min().item():.0f}")
    print(f"price_max:        {prices.max().item():.0f}")
    print(f"price_mean:       {prices.mean().item():.1f}")
    print("features:")
    for name in data.feature_names:
        print(f"  - {name}")


if __name__ == "__main__":
    print_summary()
