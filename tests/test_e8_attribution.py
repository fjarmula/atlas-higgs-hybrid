from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from atlas_hybrid.experiments import e8_attribution as e8
from atlas_hybrid.experiments.common import ExperimentInputs, ExperimentsConfig
from atlas_hybrid.mlp import MLPConfig, TrainConfig
from atlas_hybrid.rules import ExpertConfig, FactSpec, Rule

BRIEF = ("PRI_tau_pt", "PRI_met")
EXTRAS = ("DER_mass_vis", "PRI_jet_num", "PRI_lep_pt", "PRI_jet_all_pt")
FULL = BRIEF + EXTRAS
GROUPS = (("mass", ("DER_mass_vis", "PRI_lep_pt")), ("jets", ("PRI_jet_num", "PRI_jet_all_pt")))

EXPERT = ExpertConfig(
    facts=(FactSpec("PRI_tau_pt", (0.5,), ("low", "high")),),
    rules=(
        Rule("R1", ("PRI_tau_pt:high",), 1, "high pt"),
        Rule("R2", ("PRI_tau_pt:low",), 0, "low pt"),
    ),
)


def _inputs(**cfg_kw):
    rng = np.random.default_rng(0)
    n = 90
    x = rng.uniform(1, 100, size=(n, len(FULL)))
    x[rng.random(n) < 0.2, 2] = np.nan
    full = pd.DataFrame(x, columns=list(FULL))
    full.insert(0, "EventId", np.arange(n) + 1000)
    full["label"] = (x[:, 0] + rng.normal(0, 20, n) > 50).astype(int)
    full["split"] = np.repeat(["train", "val", "test"], n // 3)
    parts = {
        k: full[full["split"] == k][["EventId", *BRIEF, "label"]].sample(frac=1, random_state=1)
        for k in ("train", "val")
    }
    cfg = ExperimentsConfig(
        seeds=(0, 1),
        workers=1,
        attribution_seeds=(0, 1),
        forward_seeds=(0,),
        forward_steps=2,
        feature_groups=GROUPS,
        **cfg_kw,
    )
    return ExperimentInputs(
        train=parts["train"],
        val=parts["val"],
        test=None,
        full=full,
        full_cols=FULL,
        features=BRIEF,
        label="label",
        split="split",
        baseline=MLPConfig(hidden=(4,)),
        train_cfg=TrainConfig(3, 2),
        expert=EXPERT,
        seed=42,
        cfg=cfg,
    )


def test_canonical_orders_base_then_extras_by_column():
    a = e8.canonical(BRIEF, FULL, {"PRI_lep_pt", "DER_mass_vis"})
    b = e8.canonical(BRIEF, FULL, {"DER_mass_vis", "PRI_lep_pt"})
    assert a == b == (*BRIEF, "DER_mass_vis", "PRI_lep_pt")


def test_check_groups_rejects_non_extra_and_overlap():
    with pytest.raises(ValueError, match="not extra"):
        e8.check_groups((("g", ("PRI_met",)),), EXTRAS)
    with pytest.raises(ValueError, match="overlaps"):
        e8.check_groups((("a", ("PRI_lep_pt",)), ("b", ("PRI_lep_pt",))), EXTRAS)
    e8.check_groups(GROUPS, EXTRAS)


def test_run_shapes():
    res = e8.run(_inputs())
    assert set(res["add_one"]) == set(EXTRAS)
    for e in res["add_one"].values():
        assert {"summary", "deltas", "train_missing"} <= set(e)
        assert set(e["deltas"]) == {"macro_f1", "roc_auc"}
    assert res["add_one"]["DER_mass_vis"]["train_missing"] > 0
    assert set(res["groups"]) == {"mass", "jets"}
    for g in res["groups"].values():
        assert {"add_to_4", "drop_from_30"} <= set(g)
    steps = res["forward"]["steps"]
    assert len(steps) == 2
    added = [s["added"] for s in steps]
    assert len(set(added)) == 2
    for s in steps:
        assert s["features"][:2] == list(BRIEF)
    assert steps[1]["features"] == [*BRIEF, *added]


def test_run_is_deterministic():
    assert e8.run(_inputs()) == e8.run(_inputs())


def test_forward_best_beats_runner_ups():
    for s in e8.run(_inputs())["forward"]["steps"]:
        assert all(s["macro_f1"] >= r["macro_f1"] for r in s["runner_up"])


def test_render_sections():
    md = e8.render(e8.run(_inputs()))
    assert "Add one feature" in md
    assert "Greedy forward selection" in md


def test_run_requires_full():
    with pytest.raises(ValueError):
        e8.run(replace(_inputs(), full=None))
