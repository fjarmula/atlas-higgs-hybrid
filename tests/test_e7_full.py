import numpy as np
import pandas as pd
import pytest

from atlas_hybrid.experiments import e7_full
from atlas_hybrid.experiments.common import ExperimentInputs, ExperimentsConfig
from atlas_hybrid.mlp import MLPConfig, TrainConfig
from atlas_hybrid.rules import ExpertConfig, FactSpec, Rule

BRIEF = ("PRI_tau_pt", "PRI_met")
FULL = ("PRI_tau_pt", "PRI_met", "DER_mass_vis", "PRI_jet_num")


def _frames(n=90, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(1, 100, size=(n, 4))
    x[rng.random(n) < 0.1, 2] = np.nan
    y = (x[:, 0] + rng.normal(0, 20, n) > 50).astype(int)
    full = pd.DataFrame(x, columns=list(FULL))
    full.insert(0, "EventId", np.arange(n) + 1000)
    full["label"] = y
    full["split"] = np.repeat(["train", "val", "test"], n // 3)
    return full


def _inputs():
    full = _frames()
    parts = {
        k: full[full["split"] == k][["EventId", *BRIEF, "label"]].sample(frac=1, random_state=1)
        for k in ("train", "val", "test")
    }
    expert = ExpertConfig(
        facts=(FactSpec("PRI_tau_pt", (0.5,), ("low", "high")),),
        rules=(
            Rule("R1", ("PRI_tau_pt:high",), 1, "high pt"),
            Rule("R2", ("PRI_tau_pt:low",), 0, "low pt"),
        ),
    )
    return ExperimentInputs(
        train=parts["train"],
        val=parts["val"],
        test=parts["test"],
        full=full,
        full_cols=FULL,
        features=BRIEF,
        label="label",
        split="split",
        baseline=MLPConfig(hidden=(4,)),
        train_cfg=TrainConfig(3, 2),
        expert=expert,
        seed=42,
        cfg=ExperimentsConfig(seeds=(0, 1), workers=1),
    )


def test_align_full_follows_event_order_and_rejects_missing():
    full = _frames(12)
    events = pd.DataFrame({"EventId": [1005, 1001, 1003]})
    out = e7_full.align_full(full, events)
    assert out["EventId"].tolist() == [1005, 1001, 1003]
    assert np.array_equal(
        out["PRI_met"], full.set_index("EventId").loc[events["EventId"]]["PRI_met"]
    )
    with pytest.raises(ValueError, match="missing"):
        e7_full.align_full(full, pd.DataFrame({"EventId": [1001, 5]}))


def test_run_shapes_and_render():
    res = e7_full.run(_inputs())
    assert res["setup"]["n_features"] == {"30 features": 4, "4 features": 2}
    assert [r["seed"] for r in res["per_seed"]["30 features"]] == [0, 1]
    assert {"coverage", "recall_star", "reviews", "macro_f1"} <= set(
        res["per_seed"]["4 features"][0]
    )
    assert set(res["deltas"]) == set(e7_full.DELTA_KEYS)
    assert set(res["test"]) == {
        "MLP (4 features)",
        "MLP (30 features)",
        "Expert R1-R4",
        "Hybrid (4 features)",
        "Hybrid (30 features)",
    }
    assert res["test_note"].startswith("diagnostic outside the main table")
    md = e7_full.render(res)
    assert md.startswith("# E7")
    assert "Hybrid (30 features)" in md


def test_run_requires_full_and_test():
    from dataclasses import replace

    with pytest.raises(ValueError):
        e7_full.run(replace(_inputs(), full=None))
