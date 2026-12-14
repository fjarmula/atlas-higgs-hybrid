import numpy as np
import pytest

from atlas_hybrid import hybrid
from atlas_hybrid.experiments.common import ExperimentsConfig
from atlas_hybrid.experiments.e1_band import (
    band_row,
    expert_row,
    mlp_selective,
    paired_bootstrap,
    per_band_summary,
)
from atlas_hybrid.rules import UNCERTAIN

U = UNCERTAIN


def _data(n=200, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    p = np.clip(0.5 + (y - 0.5) * rng.uniform(0, 1, n) + rng.normal(0, 0.2, n), 0, 1)
    expert = rng.choice([0, 1, U], n)
    return y, p, expert


def test_decide_default_band_unchanged_and_validated():
    y, p, expert = _data()
    a = hybrid.decide(p, expert)
    b = hybrid.decide(p, expert, low=0.20, high=0.80)
    assert np.array_equal(a.decision, b.decision)
    wide = hybrid.decide(p, expert, low=0.5, high=0.5)
    assert (wide.reason != hybrid.BAND).all()
    for low, high in [(-0.1, 0.8), (0.6, 0.8), (0.2, 0.4), (0.2, 1.1)]:
        with pytest.raises(ValueError, match="band"):
            hybrid.decide(p, expert, low=low, high=high)


def test_mlp_selective_picks_most_confident():
    y = np.array([1, 0, 1, 0])
    p = np.array([0.95, 0.4, 0.2, 0.05])
    r = mlp_selective(y, p, 2)
    assert r["accuracy"] == 1.0  # events 0 and 3
    assert r["recall_star"] == 0.5


def test_band_row_reference_has_same_count():
    y, p, expert = _data()
    r = band_row(y, p, expert, 0.3)
    assert r["coverage"] == pytest.approx(1 - r["reviews"] / len(y), abs=1e-3)
    assert r["delta_accuracy"] == pytest.approx(r["accuracy"] - r["mlp_accuracy"])
    full = band_row(y, p, expert, 0.0)
    assert full["delta_accuracy"] is not None


def test_expert_row_and_summary_and_render():
    y, p, expert = _data()
    e = expert_row(y, p, expert)
    assert 0 < e["coverage"] < 1
    cfg = ExperimentsConfig()
    per_seed = [{"seed": s, **band_row(y, p, expert, h)} for s in (0, 1) for h in (0.1, 0.3)]
    rows = per_band_summary(per_seed, (0.1, 0.3), cfg)
    assert [r["frozen"] for r in rows] == [False, True]
    assert rows[0]["delta_accuracy_std"] == 0.0


def test_paired_bootstrap_interval_contains_mean_and_is_seeded():
    y, p, expert = _data()
    a = paired_bootstrap(y, p, expert, 0.3, 50, np.random.default_rng(1))
    b = paired_bootstrap(y, p, expert, 0.3, 50, np.random.default_rng(1))
    assert a == b
    assert a["ci95"][0] <= a["mean_diff"] <= a["ci95"][1]
