"""Stage C2: a configurable PyTorch MLP trained with minibatch Adam and early stopping."""

from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch import nn

ACTIVATIONS: dict[str, type[nn.Module]] = {"relu": nn.ReLU, "tanh": nn.Tanh, "gelu": nn.GELU}


@dataclass(frozen=True)
class MLPConfig:
    """Everything that defines one trial. Tuning varies these; nothing else changes."""

    hidden: tuple[int, ...]
    activation: str = "relu"
    dropout: float = 0.0
    lr: float = 1e-3
    batch_size: int = 64
    weight_decay: float = 0.0


@dataclass(frozen=True)
class TrainConfig:
    """Shared by every run so baseline and tuned models are trained comparably."""

    max_epochs: int
    patience: int


@dataclass(frozen=True)
class TrainResult:
    model: nn.Module
    history: pd.DataFrame  # epoch, train_loss, val_loss
    best_epoch: int


def build_mlp(n_inputs: int, cfg: MLPConfig) -> nn.Sequential:
    """Hidden blocks of Linear -> activation -> (dropout), then one logit.

    The sigmoid is applied in `predict_proba`, not in the network: training on logits
    with BCEWithLogitsLoss is the numerically stable form of sigmoid + BCE.
    """
    layers: list[nn.Module] = []
    width_in = n_inputs
    for width in cfg.hidden:
        layers += [nn.Linear(width_in, width), ACTIVATIONS[cfg.activation]()]
        if cfg.dropout > 0:
            layers.append(nn.Dropout(cfg.dropout))
        width_in = width
    layers.append(nn.Linear(width_in, 1))
    return nn.Sequential(*layers)


class ResidualMLP(nn.Module):
    """Input projection, then pre-LayerNorm residual blocks of one width, then one logit.

    Block: x + Linear(act(Linear(LayerNorm(x)))), with dropout after the activation.
    Every entry of `cfg.hidden` adds one block; all entries must be equal.
    """

    def __init__(self, n_inputs: int, cfg: MLPConfig) -> None:
        super().__init__()
        if len(set(cfg.hidden)) != 1:
            raise ValueError("residual blocks share one width")
        width = cfg.hidden[0]
        self.project = nn.Linear(n_inputs, width)
        self.blocks = nn.ModuleList(
            nn.Sequential(
                nn.LayerNorm(width),
                nn.Linear(width, width),
                ACTIVATIONS[cfg.activation](),
                nn.Dropout(cfg.dropout),
                nn.Linear(width, width),
            )
            for _ in cfg.hidden
        )
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.project(x)
        for block in self.blocks:
            h = h + block(h)
        return self.head(h)


def build_residual_mlp(n_inputs: int, cfg: MLPConfig) -> nn.Module:
    return ResidualMLP(n_inputs, cfg)


Builder = Callable[[int, MLPConfig], nn.Module]


def n_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def _seed_torch(seed: int) -> torch.Generator:
    """Seeds weight init (global RNG) and returns a generator for batch shuffling."""
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    return torch.Generator().manual_seed(seed)


@torch.no_grad()
def _mean_loss(model: nn.Module, x: torch.Tensor, y: torch.Tensor, loss_fn: nn.Module) -> float:
    model.eval()
    return float(loss_fn(model(x).squeeze(1), y))


def train_mlp(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    cfg: MLPConfig,
    train_cfg: TrainConfig,
    seed: int,
    *,
    build: Builder = build_mlp,
    pos_weight: float | None = None,
) -> TrainResult:
    """Train with minibatch Adam; keep the weights from the epoch with the lowest val loss.

    Both losses are recomputed on the full split in eval mode after each epoch, so the
    two curves are comparable (no dropout, no averaging over changing weights).
    `pos_weight` weights the signal term of the loss (study E5 only; D17 keeps it off);
    when set, early stopping watches the same weighted loss the model is trained on.
    """
    gen = _seed_torch(seed)
    model = build(x_train.shape[1], cfg)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    loss_fn = nn.BCEWithLogitsLoss(
        pos_weight=None if pos_weight is None else torch.tensor(pos_weight, dtype=torch.float32)
    )
    xt, yt = torch.from_numpy(x_train), torch.from_numpy(y_train.astype(np.float32))
    xv, yv = torch.from_numpy(x_val), torch.from_numpy(y_val.astype(np.float32))

    best_loss, best_epoch, best_state = float("inf"), 0, copy.deepcopy(model.state_dict())
    history = []
    for epoch in range(1, train_cfg.max_epochs + 1):
        model.train()
        for idx in torch.randperm(len(xt), generator=gen).split(cfg.batch_size):
            opt.zero_grad(set_to_none=True)
            loss_fn(model(xt[idx]).squeeze(1), yt[idx]).backward()
            opt.step()
        train_loss, val_loss = (
            _mean_loss(model, xt, yt, loss_fn),
            _mean_loss(model, xv, yv, loss_fn),
        )
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        if val_loss < best_loss:
            best_loss, best_epoch, best_state = val_loss, epoch, copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= train_cfg.patience:
            break
    model.load_state_dict(best_state)
    model.eval()
    return TrainResult(model, pd.DataFrame(history), best_epoch)


@torch.no_grad()
def predict_proba(model: nn.Module, x: np.ndarray) -> np.ndarray:
    """Probability of signal (class 1) for each row."""
    model.eval()
    return torch.sigmoid(model(torch.from_numpy(x)).squeeze(1)).numpy()
