import numpy as np
import pandas as pd
import pytest

from atlas_hybrid import findings, hybrid

FEATURES = ["PRI_tau_pt", "DER_mass_vis"]


def _events() -> pd.DataFrame:
    # Two accepted (one wrong), two reviewed; one event per reason code.
    return pd.DataFrame(
        {
            "label": [1, 0, 1, 0],
            "p": [0.9, 0.1, 0.5, 0.6],
            "hybrid": [1, 1, hybrid.REVIEW, hybrid.REVIEW],
            "reason": [hybrid.AGREE, hybrid.CONFIDENT, hybrid.BAND, hybrid.DISAGREE],
            "PRI_tau_pt": [40.0, 20.0, 30.0, 50.0],
            "DER_mass_vis": [80.0, 40.0, 70.0, 90.0],
        }
    )


def test_review_queue_splits_accepted_and_reviewed():
    res = findings.review_queue(_events(), FEATURES)
    acc, rev = res["groups"]["accepted"], res["groups"]["reviewed"]
    assert (acc["n"], rev["n"]) == (2, 2)
    assert acc["accuracy"] == 0.5
    assert "accuracy" not in rev  # undecided events have no accuracy
    assert rev["signal_fraction"] == 0.5
    assert acc["share_of_all_signal"] + rev["share_of_all_signal"] == 1.0
    assert rev["mlp_in_band"] == 1.0
    assert rev["median_gev"]["PRI_tau_pt"] == 40.0


def test_review_queue_counts_every_reason_once():
    res = findings.review_queue(_events(), FEATURES)
    assert sum(r["n"] for r in res["reasons"].values()) == 4
    assert set(res["reasons"]) == set(hybrid.REASONS)


def test_bootstrap_table_point_values_and_identical_systems():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    d = np.where(rng.random(500) < 0.3, hybrid.REVIEW, y)
    res = findings.bootstrap_table(
        y, {"A": d, "B": d.copy()}, n_boot=200, seed=1, pairs=[("A", "B")]
    )
    assert res["rows"]["A"]["accuracy_on_decided"]["value"] == 1.0
    lo, hi = res["rows"]["A"]["coverage"]["ci95"]
    assert lo <= res["rows"]["A"]["coverage"]["value"] <= hi
    # Same decisions on the same resamples: every paired difference is exactly 0.
    assert all(p["ci95"] == [0.0, 0.0] and not p["excludes_zero"] for p in res["pairs"])


def test_bootstrap_table_is_seeded_and_detects_a_real_gap():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 1000)
    good = y.copy()
    bad = np.where(rng.random(1000) < 0.3, 1 - y, y)
    args = (y, {"good": good, "bad": bad}, 300, 7, [("good", "bad")])
    assert findings.bootstrap_table(*args) == findings.bootstrap_table(*args)
    acc = next(
        p for p in findings.bootstrap_table(*args)["pairs"] if p["metric"] == "accuracy_on_decided"
    )
    assert acc["excludes_zero"] and acc["diff"] == pytest.approx(0.3, abs=0.05)


def test_renderers_produce_markdown_tables():
    queue = {"Baseline hybrid": {"val": findings.review_queue(_events(), FEATURES)}}
    assert "## Baseline hybrid, val" in findings.render_review_queue(queue, FEATURES)
    y = np.array([1, 0, 1, 0])
    boot = findings.bootstrap_table(y, {"A": y, "B": y}, 10, 0, pairs=[("A", "B")])
    assert "| A - B |" in findings.render_bootstrap(boot)


def test_review_queues_names_and_splits():
    ev = _events()
    ev["split"] = ["val", "val", "test", "test"]
    res = findings.review_queues({"baseline": ev, "tuned": ev}, FEATURES)
    assert list(res) == ["Baseline hybrid", "Tuned hybrid"]
    assert list(res["Tuned hybrid"]) == ["val", "test"]
    assert res["Baseline hybrid"]["val"]["groups"]["all"]["n"] == 2
