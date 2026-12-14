import numpy as np
import pandas as pd
import pytest

from atlas_hybrid.experiments import e3_ensemble
from atlas_hybrid.experiments.common import ExperimentInputs, ExperimentsConfig
from atlas_hybrid.mlp import MLPConfig, TrainConfig
from atlas_hybrid.rules import ExpertConfig, FactSpec, Rule


def _frame(rng, n):
    x = rng.normal(size=(n, 2))
    label = (x[:, 0] + 0.3 * rng.normal(size=n) > 0).astype(np.int8)
    return pd.DataFrame({"f0": x[:, 0], "f1": x[:, 1], "label": label})


def _inputs(seeds=(0, 1, 2, 3), ensemble_size=2):
    rng = np.random.default_rng(0)
    expert = ExpertConfig(
        facts=(FactSpec("f0", (0.3, 0.7), ("LOW", None, "HIGH")),),
        rules=(Rule("R1", ("f0:LOW",), 1, "test"), Rule("R2", ("f0:HIGH",), 0, "test")),
    )
    return ExperimentInputs(
        train=_frame(rng, 120),
        val=_frame(rng, 80),
        test=None,
        full=None,
        full_cols=(),
        features=("f0", "f1"),
        label="label",
        split="split",
        baseline=MLPConfig(hidden=(4,)),
        train_cfg=TrainConfig(3, 2),
        expert=expert,
        seed=0,
        cfg=ExperimentsConfig(seeds=seeds, ensemble_size=ensemble_size, workers=1),
    )


def test_ensemble_proba_averages_members():
    probs = [np.array([0.2, 0.8]), np.array([0.4, 0.6]), np.array([0.6, 0.9])]
    assert np.allclose(e3_ensemble.ensemble_proba(probs), [0.4, 0.7666666667])


def test_ensemble_proba_rejects_no_members():
    with pytest.raises(ValueError, match="at least one member"):
        e3_ensemble.ensemble_proba([])


def test_run_returns_two_disjoint_ensembles():
    results = e3_ensemble.run(_inputs())
    assert set(results) == {"setup", "per_seed", "summary", "ensembles", "mean_delta"}
    assert [r["seed"] for r in results["per_seed"]] == [0, 1, 2, 3]
    seeds_a, seeds_b = (e["seeds"] for e in results["ensembles"])
    assert seeds_a == [0, 1]
    assert seeds_b == [2, 3]
    assert not set(seeds_a) & set(seeds_b)
    for e in results["ensembles"]:
        assert {"macro_f1", "roc_auc", "predicted_signal", "delta_macro_f1", "verdict"} <= set(e)


def test_run_rejects_too_few_seeds():
    with pytest.raises(ValueError, match="at least 4 seeds"):
        e3_ensemble.run(_inputs(seeds=(0, 1, 2), ensemble_size=2))


def test_render_starts_with_title_and_has_tables():
    text = e3_ensemble.render(e3_ensemble.run(_inputs()))
    assert text.startswith("# E3 Seed ensemble of 2 baseline MLPs")
    assert "## Ensembles" in text
    assert "| ensemble |" in text
