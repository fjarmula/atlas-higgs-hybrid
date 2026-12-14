import numpy as np
import pandas as pd
import pytest

from atlas_hybrid.experiments import e6_rules
from atlas_hybrid.experiments.common import ExperimentInputs, ExperimentsConfig
from atlas_hybrid.mlp import MLPConfig, TrainConfig
from atlas_hybrid.rules import ExpertConfig, ExpertSystem, FactSpec, Rule

FEATURES = ("DER_mass_vis", "PRI_tau_pt", "PRI_met")
FACTS = (FactSpec("DER_mass_vis", (0.3, 0.7), ("LOW", None, "HIGH")),)
R1 = Rule("R1", ("DER_mass_vis:HIGH",), 1, "t")
R2 = Rule("R2", ("DER_mass_vis:LOW",), 0, "t")
FROZEN = ExpertConfig(FACTS, (R1, R2))
# Renames the unnamed middle interval and adds one rule on it; R1 and R2 are untouched.
RENAMED = ExpertConfig(
    (FactSpec("DER_mass_vis", (0.3, 0.7), ("LOW", "MID", "HIGH")),),
    (R1, R2, Rule("R3", ("DER_mass_vis:MID",), 1, "t")),
)
# Changes R1's condition from HIGH to LOW, so R1 fires on different events.
CHANGED_R1 = ExpertConfig(FACTS, (Rule("R1", ("DER_mass_vis:LOW",), 1, "t"), R2))


def _frame(n=200, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.uniform(0.0, 100.0, size=(n, len(FEATURES))), columns=FEATURES)
    df["Label"] = (df["DER_mass_vis"] + rng.normal(0.0, 20.0, n) > 50.0).astype(int)
    return df


def test_renamed_variant_passes_the_sanity_check():
    train, val = _frame(seed=0), _frame(seed=1)
    frozen = ExpertSystem.fit(train, FROZEN).infer(val)
    variant = ExpertSystem.fit(train, RENAMED).infer(val)
    e6_rules.check_frozen_rules(frozen, variant, ("R1", "R2"))
    assert "R3" in variant.fired.columns
    assert "DER_mass_vis:MID" in variant.facts.columns


def test_variant_changing_an_r1_condition_raises():
    train, val = _frame(seed=0), _frame(seed=1)
    frozen = ExpertSystem.fit(train, FROZEN).infer(val)
    changed = ExpertSystem.fit(train, CHANGED_R1).infer(val)
    with pytest.raises(ValueError, match="R1"):
        e6_rules.check_frozen_rules(frozen, changed, ("R1", "R2"))


def test_variant_missing_a_frozen_rule_raises():
    train, val = _frame(seed=0), _frame(seed=1)
    fitted = ExpertSystem.fit(train, FROZEN)
    frozen = fitted.infer(val)
    partial = ExpertSystem(fitted.facts, (R1,)).infer(val)
    with pytest.raises(ValueError, match="no frozen rules"):
        e6_rules.check_frozen_rules(frozen, partial, ("R1", "R2"))


def test_top_confident_accuracy_takes_largest_margins():
    p = np.array([0.99, 0.5, 0.02, 0.6])
    y = np.array([1, 0, 1, 1])
    # Two most confident events: p = 0.99 (correct) and p = 0.02 (wrong): 0.5 accuracy.
    assert e6_rules.top_confident_accuracy(p, y, 2) == pytest.approx(0.5)
    assert e6_rules.top_confident_accuracy(p, y, 0) is None


def test_run_on_tiny_frames_reports_every_key():
    train, val, test = _frame(seed=0), _frame(seed=1), _frame(seed=2)
    inputs = ExperimentInputs(
        train=train,
        val=val,
        test=test,
        full=None,
        full_cols=(),
        features=FEATURES,
        label="Label",
        split="Split",
        baseline=MLPConfig(hidden=(4,)),
        train_cfg=TrainConfig(max_epochs=3, patience=2),
        expert=FROZEN,
        seed=0,
        cfg=ExperimentsConfig(workers=1, expert_variants=(("R1-R4+R3", RENAMED),)),
    )
    results = e6_rules.run(inputs)
    assert {"setup", "support", "val", "references", "hybrid_val", "test", "test_note"} <= set(
        results
    )
    assert set(results["val"]) == {"R1-R4", "R1-R4+R3"}
    assert results["test_note"] == e6_rules.TEST_NOTE
    assert all(r["kind"] == "rule" for r in results["support"]["R1-R4"])
    text = e6_rules.render(results)
    assert text.startswith("# E6")
    assert "R1-R4+R3" in text
