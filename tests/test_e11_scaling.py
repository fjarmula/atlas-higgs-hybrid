import numpy as np
import pandas as pd
import pytest
from conftest import make_inputs

from atlas_hybrid.experiments import e11_scaling as e11
from atlas_hybrid.experiments.common import ExperimentsConfig


def _frame(seed, n, start):
    rng = np.random.default_rng(seed)
    a, b = rng.normal(size=n), rng.normal(size=n)
    y = (a + rng.normal(0, 0.7, n) > 0.4).astype(int)
    return pd.DataFrame({"EventId": np.arange(start, start + n), "f0": a, "f1": b, "label": y})


def test_training_sets_are_nested_and_stratified():
    train, pool = _frame(0, 200, 0), _frame(1, 600, 1000)
    sets = e11.training_sets(train, pool, (50, 100, 400), "label", seed=3)
    ids = {k: set(v["EventId"]) for k, v in sets.items()}
    assert ids["50"] < ids["100"] < set(train["EventId"])
    assert set(train["EventId"]) < ids["400"] < ids["all"]
    assert len(sets["400"]) == 400
    assert len(sets["all"]) == 800
    frac = train["label"].mean()
    assert sets["100"]["label"].mean() == pytest.approx(frac, abs=0.01)


def test_check_disjoint_raises_on_overlap():
    train, pool = _frame(0, 50, 0), _frame(1, 50, 1000)
    assert e11.check_disjoint(pool, train) == 0
    with pytest.raises(ValueError, match="frozen split"):
        e11.check_disjoint(pool, train, pool.head(3))


def test_run_needs_pool_and_renders():
    train, val, pool = _frame(0, 200, 0), _frame(1, 100, 500), _frame(2, 400, 1000)
    cfg = ExperimentsConfig(
        workers=1, scaling_sizes=(100, 300), scaling_seeds=(0,), scaling_knn_k=(5,)
    )
    with pytest.raises(ValueError, match="extra events"):
        e11.run(make_inputs(train, val, cfg=cfg))
    res = e11.run(make_inputs(train, val, cfg=cfg, pool=pool))
    assert res["setup"]["sizes"] == {"100": 100, "300": 300, "all": 600}
    assert set(res["mlp"]) == {"100", "300"}
    assert set(res["hgb"]) == {"100", "300", "all"}
    assert e11.render(res).startswith("# E11 Data scaling")
