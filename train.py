"""
Autoresearch baseline for housing-price regression.

Agents should freely edit this file during experiments while keeping the fixed
data split, preprocessing, and evaluation metric in prepare.py unchanged.
"""

from __future__ import annotations

import gc
import time
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from prepare import (
    TIME_BUDGET,
    evaluate_regression_metrics,
    get_input_dim,
    load_housing_data,
    make_dataloader,
)


# ---------------------------------------------------------------------------
# Hyperparameters (edit these directly, no CLI flags needed)
# ---------------------------------------------------------------------------

BATCH_SIZE = 64
HIDDEN_DIM = 128
DEPTH = 3
DROPOUT = 0.05
LEARNING_RATE = 3e-3
WEIGHT_DECAY = 1e-3
WARMUP_RATIO = 0.05
FINAL_LR_FRAC = 0.05
LOSS = "huber"  # "huber", "mse", or "mae"


@dataclass(frozen=True)
class ModelConfig:
    input_dim: int
    hidden_dim: int = HIDDEN_DIM
    depth: int = DEPTH
    dropout: float = DROPOUT


class RegressionMLP(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = config.input_dim
        for _ in range(config.depth):
            layers.append(nn.Linear(in_dim, config.hidden_dim))
            layers.append(nn.LayerNorm(config.hidden_dim))
            layers.append(nn.SiLU())
            if config.dropout > 0:
                layers.append(nn.Dropout(config.dropout))
            in_dim = config.hidden_dim
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def regression_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    if LOSS == "huber":
        return F.smooth_l1_loss(pred, target)
    if LOSS == "mse":
        return F.mse_loss(pred, target)
    if LOSS == "mae":
        return F.l1_loss(pred, target)
    raise ValueError(f"Unknown LOSS: {LOSS}")


def lr_multiplier(progress: float) -> float:
    if progress < WARMUP_RATIO:
        return progress / WARMUP_RATIO if WARMUP_RATIO > 0 else 1.0
    cooldown = (1.0 - progress) / max(1.0 - WARMUP_RATIO, 1e-8)
    return FINAL_LR_FRAC + (1.0 - FINAL_LR_FRAC) * max(0.0, cooldown)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def synchronize_if_needed(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


t_start = time.time()
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed(42)
torch.set_float32_matmul_precision("high")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

data = load_housing_data()
config = ModelConfig(input_dim=get_input_dim())
model = RegressionMLP(config).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
train_loader = make_dataloader("train", BATCH_SIZE, shuffle=True, device=device)

num_params = count_parameters(model)
smooth_train_loss = 0.0
total_training_time = 0.0
step = 0

print(f"Device: {device}")
print(f"Dataset: train_rows={data.train_size}, val_rows={data.val_size}, input_dim={data.input_dim}")
print(f"Model config: {asdict(config)}")
print(f"Loss: {LOSS}")
print(f"Time budget: {TIME_BUDGET}s")
print(f"Num params: {num_params:,}")

t_start_training = time.time()
while total_training_time < TIME_BUDGET:
    synchronize_if_needed(device)
    t0 = time.time()

    progress = min(total_training_time / TIME_BUDGET, 1.0)
    lrm = lr_multiplier(progress)
    for group in optimizer.param_groups:
        group["lr"] = LEARNING_RATE * lrm

    model.train()
    x, y = next(train_loader)
    pred = model(x)
    loss = regression_loss(pred, y)
    if not torch.isfinite(loss):
        print("FAIL")
        raise SystemExit(1)

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
    optimizer.step()

    synchronize_if_needed(device)
    dt = time.time() - t0
    total_training_time += dt

    train_loss = loss.item()
    smooth_train_loss = 0.9 * smooth_train_loss + 0.1 * train_loss
    debiased = smooth_train_loss / (1 - 0.9 ** (step + 1))
    remaining = max(0.0, TIME_BUDGET - total_training_time)
    rows_per_sec = int(BATCH_SIZE / max(dt, 1e-8))
    print(
        f"\rstep {step:05d} ({100 * progress:.1f}%) | loss: {debiased:.6f} | "
        f"lrm: {lrm:.3f} | dt: {dt * 1000:.1f}ms | rows/sec: {rows_per_sec:,} | "
        f"remaining: {remaining:.0f}s    ",
        end="",
        flush=True,
    )

    if step == 0:
        gc.collect()
    step += 1

print()

metrics = evaluate_regression_metrics(model, batch_size=256, device=device)
t_end = time.time()
peak_vram_mb = torch.cuda.max_memory_allocated() / 1024 / 1024 if device.type == "cuda" else 0.0

print("---")
print(f"accuracy:         {metrics['accuracy']:.6f}")
print(f"val_mae:          {metrics['val_mae']:.2f}")
print(f"val_rmse:         {metrics['val_rmse']:.2f}")
print(f"training_seconds: {total_training_time:.1f}")
print(f"total_seconds:    {t_end - t_start:.1f}")
print(f"peak_vram_mb:     {peak_vram_mb:.1f}")
print(f"num_steps:        {step}")
print(f"num_params:       {num_params}")
print(f"input_dim:        {data.input_dim}")
print(f"depth:            {DEPTH}")
