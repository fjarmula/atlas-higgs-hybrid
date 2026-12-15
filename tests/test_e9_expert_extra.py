import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from atlas_hybrid.config import load_config
from atlas_hybrid.experiments import e9_expert_extra as e9
from atlas_hybrid.experiments.common import ExperimentInputs, ExperimentsConfig
from atlas_hybrid.experiments.e8_attribution import ranked_add_one
from atlas_hybrid.mlp import MLPConfig, TrainConfig
from atlas_hybrid.rules import ExpertConfig, FactSpec, Rule

BRIEF = ("DER_mass_vis", "PRI_tau_pt")
EXTRA = ("DER_pt_h", "DER_mass_transverse_met_lep")
HL = ("low", "high")
FROZEN_FACTS = (FactSpec("PRI_tau_pt", (0.5,), HL), FactSpec("DER_mass_vis", (0.5,), HL))
FROZEN_RULES = (
    Rule("R1", ("PRI_tau_pt:high",), 1, "high pt"),
    Rule("R2", ("PRI_tau_pt:low",), 0, "low pt"),
)


def _variant(name, col, extra_id, facts=FROZEN_FACTS):
    cfg = ExpertConfig(
        facts=(*facts, FactSpec(col, (0.5,), HL)),
        rules=(*FROZEN_RULES, Rule(extra_id, (f"{col}:high",), 1, f"high {col}")),
    )
    return name, cfg


def _inputs(variants=None, feature="DER_pt_h"):
    n = 240
    rng = np.random.default_rng(0)
    x = rng.uniform(1, 100, size=(n, 4))
    full = pd.DataFrame(x, columns=[*BRIEF, *EXTRA])
    full.insert(0, "EventId", np.arange(n) + 500)
    full["label"] = (x[:, 1] + x[:, 2] + rng.normal(0, 20, n) > 100).astype(int)
    full["split"] = np.repeat(["train", "val", "test"], n // 3)
    parts = {
        k: full[full["split"] == k][["EventId", *BRIEF, "label"]].sample(frac=1, random_state=1)
        for k in ("train", "val", "test")
    }
    if variants is None:
        variants = (
            _variant("R1-R4+R5", "DER_pt_h", "R5"),
            _variant("R1-R4+R6", "DER_mass_transverse_met_lep", "R6"),
        )
    return ExperimentInputs(
        train=parts["train"],
        val=parts["val"],
        test=parts["test"],
        full=full,
        full_cols=tuple(full.columns),
        features=BRIEF,
        label="label",
        baseline=MLPConfig(hidden=(4,)),
        train_cfg=TrainConfig(3, 2),
        expert=ExpertConfig(facts=FROZEN_FACTS, rules=FROZEN_RULES),
        seed=42,
        cfg=ExperimentsConfig(workers=1, e9_feature=feature, e9_variants=variants),
    )


def test_extra_columns_exclude_brief_and_duplicates():
    assert e9.extra_columns(_inputs()) == EXTRA
    single = (_variant("R1-R4+R5", "DER_pt_h", "R5"),)
    assert e9.extra_columns(_inputs(single)) == ("DER_pt_h",)


def test_attach_keeps_row_order_and_matches_by_event_id():
    inputs = _inputs()
    frame = inputs.val.sample(frac=1, random_state=7)
    out = e9.attach(frame, inputs.full, ("DER_pt_h",))
    assert out["EventId"].tolist() == frame["EventId"].tolist()
    expected = inputs.full.set_index("EventId").loc[frame["EventId"], "DER_pt_h"]
    assert np.array_equal(out["DER_pt_h"], expected.to_numpy())


def test_run_shapes_and_render():
    res = e9.run(_inputs())
    assert set(res) == {
        "setup",
        "support",
        "val",
        "references",
        "hybrid_val",
        "mlp_val",
        "test",
        "test_note",
    }
    systems = {"R1-R4", "R1-R4+R5", "R1-R4+R6"}
    assert set(res["setup"]["systems"]) == systems
    assert set(res["references"]) == systems
    for ref in res["references"].values():
        assert "DER_mass_vis x PRI_tau_pt" in ref["oracle"]
        assert "DER_mass_vis x PRI_tau_pt x DER_pt_h" in ref["oracle"]
    assert {"MLP (4 + DER_pt_h)", "Hybrid R1-R4 (4 + DER_pt_h)"} <= set(res["test"])
    assert {"Expert R1-R4", "Expert R1-R4+R5"} <= set(res["test"])
    md = e9.render(res)
    assert "Equal-coverage references" in md
    assert "Test (scored once)" in md


def test_variant_that_moves_a_frozen_rule_is_rejected():
    moved = (FactSpec("PRI_tau_pt", (0.3,), HL), FROZEN_FACTS[1])
    with pytest.raises(ValueError, match="frozen rules"):
        e9.run(_inputs((_variant("R1-R4+R5", "DER_pt_h", "R5", facts=moved),)))


def test_run_requires_full_test_and_feature():
    with pytest.raises(ValueError):
        e9.run(replace(_inputs(), full=None))
    with pytest.raises(ValueError):
        e9.run(replace(_inputs(), test=None))
    with pytest.raises(ValueError):
        e9.run(_inputs(feature=""))


def test_configured_feature_is_e8_top_add_one_column():
    path = Path(__file__).resolve().parents[1] / "results" / "study" / "e8.json"
    if not path.exists():
        pytest.skip("results/study/e8.json is not tracked here")
    top = ranked_add_one(json.loads(path.read_text()))[0][0]
    assert load_config().experiments.e9_feature == top
