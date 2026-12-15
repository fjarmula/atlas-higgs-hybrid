import numpy as np
import pandas as pd
import pytest
from conftest import make_inputs, small_expert

from atlas_hybrid.experiments import e10_calibration as e10
from atlas_hybrid.experiments.common import ExperimentsConfig


def _calibrated(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    p = rng.uniform(0, 1, n)
    return (rng.uniform(0, 1, n) < p).astype(int), p


def test_ece_near_zero_when_calibrated_and_large_when_not():
    y, p = _calibrated()
    assert e10.ece_width(y, p) < 0.03
    assert e10.ece_count(y, p) < 0.03
    assert e10.ece_width(y, np.full_like(p, 0.9)) == pytest.approx(abs(0.9 - y.mean()))


def test_temperature_recovers_a_sharpened_model():
    y, p = _calibrated(20000)
    z = np.log(p / (1 - p))
    sharp = 1 / (1 + np.exp(-2 * z))  # logits doubled: true temperature 2
    t = e10.fit_temperature(y, sharp)
    assert t == pytest.approx(2.0, rel=0.1)
    back = e10.apply_temperature(sharp, t)
    assert e10.ece_width(y, back) < e10.ece_width(y, sharp)


def test_crossfit_maps_every_event_and_keeps_shape():
    y, p = _calibrated(1000)
    p_t, p_i, temps = e10.crossfit(y, p, seed=0)
    assert p_t.shape == p_i.shape == p.shape
    assert len(temps) == 2
    assert ((p_i >= 0) & (p_i <= 1)).all()


def test_reliability_bins_count_every_event():
    y, p = _calibrated(500)
    rows = e10.reliability(y, p)
    assert len(rows) == e10.N_BINS
    assert sum(r["n"] for r in rows) == 500


def test_band_scores_split_high_and_low():
    y = np.array([1, 0, 0, 1])
    p = np.array([0.9, 0.85, 0.1, 0.5])
    s = e10.band_scores(y, p)
    assert s["band_fraction"] == 0.75
    assert s["high_accuracy"] == 0.5
    assert s["low_accuracy"] == 1.0


def _frame(seed, n=200):
    rng = np.random.default_rng(seed)
    a, b = rng.normal(size=n), rng.normal(size=n)
    y = (a + rng.normal(0, 0.7, n) > 0.4).astype(int)
    return pd.DataFrame({"f0": a, "f1": b, "label": y})


def test_run_and_render():
    inputs = make_inputs(
        _frame(0),
        _frame(1),
        expert=small_expert(),
        cfg=ExperimentsConfig(seeds=(0, 1), workers=1),
    )
    res = e10.run(inputs)
    assert set(res["mean"]) == {"fitted_temperature", "raw", "temperature", "isotonic", "train_raw"}
    assert [r["seed"] for r in res["per_seed"]] == [0, 1]
    assert sum(r["n"] for r in res["reliability_pooled"]) == 2 * 200
    assert e10.render(res).startswith("# E10 Calibration")
