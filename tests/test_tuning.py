import numpy as np
import pandas as pd
import pytest
from conftest import make_tuning

from atlas_hybrid import tuning
from atlas_hybrid.mlp import MLPConfig, TrainConfig

BASELINE = MLPConfig(hidden=(8, 8), lr=1e-3, batch_size=32)


def fake_objective(cfg: MLPConfig) -> dict:
    """Deterministic stand-in for training: a score that depends only on the config."""
    n_params = sum(cfg.hidden) * 10
    return {
        "macro_f1": round(1.0 - abs(np.log10(cfg.lr) + 3) / 10 - cfg.dropout, 6),
        "accuracy": 0.5,
        "roc_auc": 0.5,
        "n_parameters": n_params,
        "best_epoch": 1,
        "epochs_run": 1,
    }


@pytest.mark.parametrize("sampler", tuning.SAMPLERS)
def test_trial_zero_is_the_baseline(sampler):
    trials = tuning.run_search(sampler, make_tuning(), BASELINE, fake_objective, seed=3)
    first = trials.iloc[0]
    assert first["trial"] == 0
    assert tuning.row_config(first, BASELINE.activation) == BASELINE
    assert len(trials) == 4
    assert list(trials["trial"]) == [0, 1, 2, 3]


@pytest.mark.parametrize("sampler", tuning.SAMPLERS)
def test_search_is_reproducible(sampler):
    space = make_tuning(n_trials=8)
    a = tuning.run_search(sampler, space, BASELINE, fake_objective, seed=5)
    b = tuning.run_search(sampler, space, BASELINE, fake_objective, seed=5)
    pd.testing.assert_frame_equal(a, b)
    assert a.to_csv(index=False) == b.to_csv(index=False)


def test_trials_stay_in_the_space():
    space = make_tuning(n_trials=12)
    trials = tuning.run_search("random", space, BASELINE, fake_objective, seed=0)
    assert trials["depth"].between(*space.depth).all()
    assert trials["width"].between(*space.width).all()
    assert trials["dropout"].between(*space.dropout).all()
    assert trials["lr"].between(*space.lr).all()
    assert trials["batch_size"].isin(space.batch_size).all()
    wd = trials["weight_decay"]
    assert ((wd == 0) | wd.between(*space.weight_decay)).all()


def test_baseline_with_unequal_widths_is_rejected():
    with pytest.raises(ValueError, match="equal hidden widths"):
        tuning.baseline_params(MLPConfig(hidden=(8, 4)))


def test_unknown_sampler():
    with pytest.raises(ValueError, match="unknown sampler"):
        tuning.make_sampler("grid", 0)


def test_select_best_breaks_ties_by_parameters_then_trial():
    trials = pd.DataFrame(
        {
            "trial": [0, 1, 2, 3, 4],
            "macro_f1": [0.70, 0.75, 0.75, 0.75, 0.74],
            "n_parameters": [100, 300, 200, 200, 50],
        }
    )
    assert tuning.select_best(trials)["trial"] == 2


def test_best_so_far_is_a_running_max_per_sampler():
    trials = pd.DataFrame(
        {
            "sampler": ["tpe"] * 3 + ["random"] * 3,
            "trial": [0, 1, 2] * 2,
            "macro_f1": [0.5, 0.4, 0.6, 0.3, 0.7, 0.6],
        }
    )
    out = tuning.best_so_far(trials)
    assert out[out["sampler"] == "tpe"]["best_so_far"].tolist() == [0.5, 0.5, 0.6]
    assert out[out["sampler"] == "random"]["best_so_far"].tolist() == [0.3, 0.7, 0.7]


def test_mlp_objective_returns_validation_record():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(80, 4)).astype(np.float32)
    y = (x[:, 0] > 0).astype(int)
    run = tuning.mlp_objective(x[:60], y[:60], x[60:], y[60:], TrainConfig(3, 2), seed=1)
    record = run(MLPConfig(hidden=(4,), batch_size=16))
    assert set(record) == {
        "macro_f1",
        "accuracy",
        "roc_auc",
        "n_parameters",
        "best_epoch",
        "epochs_run",
    }
    assert record["n_parameters"] == 4 * 4 + 4 + 4 + 1
    assert record == run(MLPConfig(hidden=(4,), batch_size=16))
