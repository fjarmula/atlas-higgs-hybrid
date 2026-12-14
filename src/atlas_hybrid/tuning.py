"""Stage C5: hyperparameter search for the MLP (D14, D29).

Optuna's TPE sampler is the selection method; a random sampler over the same space and
budget is the control. Both start from the baseline config as trial 0. Every trial trains
with the config seed and the shared early-stopping rule, and is scored by validation
macro-F1 at p >= 0.50. Test data never enters this module.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import optuna
import pandas as pd

from atlas_hybrid import metrics, mlp
from atlas_hybrid.mlp import MLPConfig, TrainConfig

SAMPLERS = ("tpe", "random")


@dataclass(frozen=True)
class TuningConfig:
    """Search space and budget, read from `[tuning]` in the config."""

    n_trials: int
    depth: tuple[int, int]
    width: tuple[int, int]
    dropout: tuple[float, float]
    lr: tuple[float, float]
    batch_size: tuple[int, ...]
    weight_decay: tuple[float, float]


def make_sampler(name: str, seed: int) -> optuna.samplers.BaseSampler:
    if name == "tpe":
        return optuna.samplers.TPESampler(seed=seed)
    if name == "random":
        return optuna.samplers.RandomSampler(seed=seed)
    raise ValueError(f"unknown sampler {name!r}; expected one of {SAMPLERS}")


def suggest(trial: optuna.Trial, space: TuningConfig, activation: str) -> MLPConfig:
    """One config from the space. Every hidden layer has the same width (D29).

    Weight decay is either off or log-uniform: a log scale cannot reach 0, and "no decay"
    is the baseline's value, so it is a separate choice.
    """
    depth = trial.suggest_int("depth", *space.depth)
    width = trial.suggest_int("width", *space.width, log=True)
    use_wd = trial.suggest_categorical("use_weight_decay", [False, True])
    return MLPConfig(
        hidden=(width,) * depth,
        activation=activation,
        dropout=trial.suggest_float("dropout", *space.dropout),
        lr=trial.suggest_float("lr", *space.lr, log=True),
        batch_size=trial.suggest_categorical("batch_size", list(space.batch_size)),
        weight_decay=trial.suggest_float("weight_decay", *space.weight_decay, log=True)
        if use_wd
        else 0.0,
    )


def baseline_params(baseline: MLPConfig) -> dict:
    """Optuna parameters that `suggest` turns back into the baseline config."""
    if len(set(baseline.hidden)) != 1:
        raise ValueError("the baseline must have equal hidden widths to sit in the space")
    params = {
        "depth": len(baseline.hidden),
        "width": baseline.hidden[0],
        "use_weight_decay": baseline.weight_decay > 0,
        "dropout": baseline.dropout,
        "lr": baseline.lr,
        "batch_size": baseline.batch_size,
    }
    if baseline.weight_decay > 0:
        params["weight_decay"] = baseline.weight_decay
    return params


Objective = Callable[[MLPConfig], dict]


def mlp_objective(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    train_cfg: TrainConfig,
    seed: int,
) -> Objective:
    """Train one config with the shared rule and return its validation record."""

    def run(cfg: MLPConfig) -> dict:
        result = mlp.train_mlp(x_train, y_train, x_val, y_val, cfg, train_cfg, seed)
        return {
            **metrics.probability_scores(y_val, mlp.predict_proba(result.model, x_val)),
            "n_parameters": mlp.n_parameters(result.model),
            "best_epoch": result.best_epoch,
            "epochs_run": len(result.history),
        }

    return run


def run_search(
    sampler: str,
    space: TuningConfig,
    baseline: MLPConfig,
    objective: Objective,
    seed: int,
    log: Callable[[str], None] | None = None,
) -> pd.DataFrame:
    """Run `space.n_trials` trials, trial 0 being the baseline; one row per trial.

    Rows hold the config fields, not Optuna's raw parameters, so a row can be read
    without knowing how the space was encoded.
    """
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=make_sampler(sampler, seed))
    study.enqueue_trial(baseline_params(baseline))
    rows = []

    def objective_fn(trial: optuna.Trial) -> float:
        cfg = suggest(trial, space, baseline.activation)
        record = objective(cfg)
        rows.append(
            {
                "sampler": sampler,
                "trial": trial.number,
                "depth": len(cfg.hidden),
                "width": cfg.hidden[0],
                "dropout": cfg.dropout,
                "lr": cfg.lr,
                "batch_size": cfg.batch_size,
                "weight_decay": cfg.weight_decay,
                **record,
            }
        )
        if log:
            log(f"{sampler} {trial.number:>3}  f1={record['macro_f1']:.4f}  {cfg}")
        return record["macro_f1"]

    study.optimize(objective_fn, n_trials=space.n_trials)
    return pd.DataFrame(rows)


def select_best(trials: pd.DataFrame) -> pd.Series:
    """Highest validation macro-F1; ties go to fewer parameters, then the earlier trial."""
    order = trials.sort_values(
        ["macro_f1", "n_parameters", "trial"], ascending=[False, True, True], kind="mergesort"
    )
    return order.iloc[0]


def row_config(row: pd.Series, activation: str) -> MLPConfig:
    return MLPConfig(
        hidden=(int(row["width"]),) * int(row["depth"]),
        activation=activation,
        dropout=float(row["dropout"]),
        lr=float(row["lr"]),
        batch_size=int(row["batch_size"]),
        weight_decay=float(row["weight_decay"]),
    )


def best_so_far(trials: pd.DataFrame) -> pd.DataFrame:
    """Running maximum of validation macro-F1 per sampler, for the TPE-vs-random figure."""
    out = trials[["sampler", "trial", "macro_f1"]].sort_values(["sampler", "trial"])
    out["best_so_far"] = out.groupby("sampler")["macro_f1"].cummax()
    return out.reset_index(drop=True)
