"""Shared pieces of the experiments E1 to E12: inputs, parallel seeded training, noise test.

Every experiment fits on train and selects on validation. The test split reaches an
experiment only if its registry entry says it scores an approved variant row, and then
once, after every choice was made on validation.
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch

from atlas_hybrid import metrics, mlp
from atlas_hybrid.expert import ExpertConfig


@dataclass(frozen=True)
class ExperimentsConfig:
    """`[experiments]` in the config. Defaults mirror configs/default.toml."""

    seeds: tuple[int, ...] = tuple(range(10))
    # Seed std of the baseline's val macro-F1 (F8); a gain counts only above 2 of these.
    seed_std: float = 0.0027
    noise_factor: float = 2.0
    # 0 means one worker per CPU. Worker count never changes a number (one thread each).
    workers: int = 0
    arch_depths: tuple[int, ...] = (1, 2, 3, 4)
    arch_widths: tuple[int, ...] = (16, 32, 64, 128, 256)
    residual_depths: tuple[int, ...] = (2, 4)
    residual_widths: tuple[int, ...] = (64, 128)
    arch_seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
    ensemble_size: int = 5
    band_halfwidths: tuple[float, ...] = (0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45)
    expert_variants: tuple[tuple[str, ExpertConfig], ...] = field(default=())
    # E8 attribution (D40): fewer seeds than E7 to keep `make reproduce` short.
    attribution_seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
    forward_seeds: tuple[int, ...] = (0, 1, 2)
    forward_steps: int = 5
    feature_groups: tuple[tuple[str, tuple[str, ...]], ...] = field(default=())
    # E9 (D41): the extra column E8 ranks first, and rule variants over the extra columns.
    e9_feature: str = ""
    e9_variants: tuple[tuple[str, ExpertConfig], ...] = field(default=())
    # E11 data scaling (D39): nested training sizes, MLP seeds, k-NN k on all events.
    scaling_sizes: tuple[int, ...] = (1500, 3000, 6000, 12000, 24000, 48000, 96000)
    scaling_seeds: tuple[int, ...] = (0, 1, 2)
    scaling_knn_k: tuple[int, ...] = (50, 100, 200, 400)
    # E12 class threshold sweep, validation only (the main table keeps 0.50).
    threshold_range: tuple[float, float] = (0.2, 0.8)
    threshold_step: float = 0.01
    # E15 Bayes-error bracket: 1-NN fit sizes (plus all events) and k-NN k on all events.
    bayes_nn_sizes: tuple[int, ...] = (12000, 48000)
    bayes_knn_k: tuple[int, ...] = (50, 100, 200, 400, 800)


@dataclass(frozen=True)
class ExperimentInputs:
    """Everything an experiment may read. `test` and `full` are None unless the registry
    entry asks for them."""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame | None
    full: pd.DataFrame | None  # all DER_*/PRI_* columns joined by EventId (E7 only)
    full_cols: tuple[str, ...]
    features: tuple[str, ...]
    label: str
    baseline: mlp.MLPConfig
    train_cfg: mlp.TrainConfig
    expert: ExpertConfig
    seed: int
    cfg: ExperimentsConfig
    # Challenge events outside the frozen split, 4 features (E11 only, diagnostic).
    pool: pd.DataFrame | None = None
    # Per-event outputs saved by `atlas expert`, `hybrid` and `final` (E13, E14, E16): keys
    # "expert", "hybrid", "tuned_hybrid". Rescored only; nothing is refitted on them.
    saved: dict[str, pd.DataFrame] | None = None


@dataclass(frozen=True)
class SeedTask:
    """One training run; picklable so it can go to a worker process."""

    x_train: np.ndarray
    y_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    model_cfg: mlp.MLPConfig
    train_cfg: mlp.TrainConfig
    seed: int
    build: mlp.Builder = mlp.build_mlp
    pos_weight: float | None = None
    # Extra arrays to predict on after training, e.g. {"test": x_test}.
    extra: tuple[tuple[str, np.ndarray], ...] = ()


@dataclass(frozen=True)
class SeedRun:
    seed: int
    best_epoch: int
    n_parameters: int
    p_val: np.ndarray
    p_extra: dict[str, np.ndarray]


def _run(task: SeedTask) -> SeedRun:
    torch.set_num_threads(1)
    r = mlp.train_mlp(
        task.x_train,
        task.y_train,
        task.x_val,
        task.y_val,
        task.model_cfg,
        task.train_cfg,
        task.seed,
        build=task.build,
        pos_weight=task.pos_weight,
    )
    return SeedRun(
        seed=task.seed,
        best_epoch=r.best_epoch,
        n_parameters=mlp.n_parameters(r.model),
        p_val=mlp.predict_proba(r.model, task.x_val),
        p_extra={k: mlp.predict_proba(r.model, x) for k, x in task.extra},
    )


def run_tasks(tasks: list[SeedTask], workers: int = 0) -> list[SeedRun]:
    """Train every task, in input order. Each run uses one torch thread and its own seed,
    so the results do not depend on `workers` or on scheduling."""
    if not tasks:
        return []
    n = min(workers or os.cpu_count() or 1, len(tasks))
    if n == 1:
        return [_run(t) for t in tasks]
    with ProcessPoolExecutor(max_workers=n) as pool:
        return list(pool.map(_run, tasks))


def seed_rows(runs: list[SeedRun], y_val: np.ndarray) -> list[dict]:
    """Validation scores per seed, plus the fraction of events called signal at 0.50."""
    return [
        {
            "seed": r.seed,
            "best_epoch": r.best_epoch,
            **metrics.probability_scores(y_val, r.p_val),
            "predicted_signal": float((r.p_val >= metrics.THRESHOLD).mean()),
        }
        for r in runs
    ]


def verdict(delta: float, cfg: ExperimentsConfig) -> str:
    """'outside noise' only when |delta| exceeds noise_factor x the baseline seed std."""
    return "outside noise" if abs(delta) > cfg.noise_factor * cfg.seed_std else "inside noise"


def paired_delta(rows_a: list[dict], rows_b: list[dict], key: str, cfg: ExperimentsConfig) -> dict:
    """Mean of a - b over matching seeds, its spread, and the noise verdict.

    Pairing by seed removes the shared part of the seed noise, so `ci95` is narrower
    than the unpaired std; the verdict still uses the fixed threshold from the config.
    """
    a = {r["seed"]: r[key] for r in rows_a}
    b = {r["seed"]: r[key] for r in rows_b}
    if set(a) != set(b):
        raise ValueError("paired comparison needs the same seeds on both sides")
    d = np.array([a[s] - b[s] for s in sorted(a)], dtype=float)
    mean = float(d.mean())
    sem = float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else 0.0
    return {
        "metric": key,
        "n_seeds": len(d),
        "mean_delta": mean,
        "std_delta": float(d.std(ddof=1)) if len(d) > 1 else 0.0,
        "ci95": [mean - 1.96 * sem, mean + 1.96 * sem],
        "in_seed_std": mean / cfg.seed_std,
        "verdict": verdict(mean, cfg),
    }
