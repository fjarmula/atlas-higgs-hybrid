import numpy as np
import pandas as pd
import pytest

from atlas_hybrid.experiments import e5_weighting as e5
from atlas_hybrid.experiments.common import ExperimentInputs, ExperimentsConfig
from atlas_hybrid.mlp import MLPConfig, TrainConfig
from atlas_hybrid.rules import ExpertConfig, FactSpec, Rule


def test_train_pos_weight_and_threshold():
    y = np.array([0, 0, 0, 0, 1, 1])
    w = e5.train_pos_weight(y)
    assert w == pytest.approx(2.0)
    assert e5.analytic_threshold(w) == pytest.approx(1 / 3)
    with pytest.raises(ValueError):
        e5.train_pos_weight(np.zeros(3))


def _frame(seed: int, n: int = 150) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    a, b = rng.normal(size=n), rng.normal(size=n)
    y = (a + 0.5 * b + rng.normal(0, 0.5, n) > 0.8).astype(int)
    return pd.DataFrame({"A": a, "B": b, "Label": y})


def _inputs(with_test: bool) -> ExperimentInputs:
    expert = ExpertConfig(
        facts=(FactSpec("A", (0.25, 0.75), ("LOW", None, "HIGH")),),
        rules=(Rule("R1", ("A:HIGH",), 1, "t"), Rule("R2", ("A:LOW",), 0, "t")),
    )
    return ExperimentInputs(
        train=_frame(0),
        val=_frame(1),
        test=_frame(2) if with_test else None,
        full=None,
        full_cols=(),
        features=("A", "B"),
        label="Label",
        split="split",
        baseline=MLPConfig(hidden=(4,)),
        train_cfg=TrainConfig(3, 2),
        expert=expert,
        seed=42,
        cfg=ExperimentsConfig(seeds=(0, 1), workers=1),
    )


def test_run_and_render_with_test_row():
    res = e5.run(_inputs(True))
    assert res["setup"]["pos_weight"] > 1
    assert [r["seed"] for r in res["per_seed"]["weighted"]] == [0, 1]
    d = res["deltas"]["weighted_minus_unweighted"]
    assert {"macro_f1", "coverage", "recall_star"} <= set(d)
    assert res["test"]["seed"] == 42
    assert res["test"]["test_note"] == e5.TEST_NOTE
    md = e5.render(res)
    assert md.startswith("# E5 Class weighting")
    assert "Test (seed 42)" in md


def test_run_without_test_split():
    res = e5.run(_inputs(False))
    assert res["test"] is None
    assert "Test (seed" not in e5.render(res)
