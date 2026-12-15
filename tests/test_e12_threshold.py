import numpy as np
import pandas as pd
import pytest
from conftest import make_inputs, small_expert

from atlas_hybrid.experiments import e12_threshold as e12
from atlas_hybrid.experiments.common import ExperimentsConfig


def test_grid_contains_half_exactly():
    grid = e12.threshold_grid(0.2, 0.8, 0.01)
    assert len(grid) == 61
    assert 0.5 in grid
    assert grid[0] == 0.2 and grid[-1] == 0.8


def test_argmax_threshold_takes_lowest_on_tie():
    pts = [{"threshold": 0.4, "m": 1.0}, {"threshold": 0.5, "m": 1.0}, {"threshold": 0.6, "m": 0}]
    assert e12.argmax_threshold(pts, "m") == 0.4


def test_scores_at_half_match_default_hybrid():
    y = np.array([1, 0, 1, 0])
    p = np.array([0.9, 0.1, 0.45, 0.55])
    expert = np.array([1, 0, -1, -1])
    s = e12.scores_at(y, p, expert, 0.5)
    assert s["coverage"] == 0.5
    assert s["predicted_signal"] == 0.5
    low = e12.scores_at(y, p, expert, 0.4)
    assert low["predicted_signal"] == 0.75


def _frame(seed, n=200):
    rng = np.random.default_rng(seed)
    a, b = rng.normal(size=n), rng.normal(size=n)
    y = (a + rng.normal(0, 0.7, n) > 0.4).astype(int)
    return pd.DataFrame({"f0": a, "f1": b, "label": y})


def test_run_marks_and_render():
    cfg = ExperimentsConfig(seeds=(0, 1), workers=1, threshold_range=(0.3, 0.7), threshold_step=0.1)
    res = e12.run(make_inputs(_frame(0), _frame(1), expert=small_expert(), cfg=cfg))
    assert [r["threshold"] for r in res["curve"]] == [0.3, 0.4, 0.5, 0.6, 0.7]
    assert res["marks"]["brief"] == 0.5
    assert res["marks"]["prior_shift"] == pytest.approx(_frame(0)["label"].mean(), abs=1e-9)
    assert "brief" not in res["deltas_vs_brief"]
    assert e12.render(res).startswith("# E12 Class threshold sweep")
