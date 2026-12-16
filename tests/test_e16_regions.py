import numpy as np
import pandas as pd

from atlas_hybrid.experiments import e16_regions as e16
from atlas_hybrid.expert import ExpertConfig, ExpertSystem, FactSpec, Rule


def test_decile_fractions_cover_every_event():
    train = pd.DataFrame({"f": np.arange(100.0), "label": [0] * 50 + [1] * 50})
    rows = e16.decile_fractions(train, "f", "label")
    assert sum(r["n"] for r in rows) == 100
    assert rows[0]["signal_fraction"] == 0.0 and rows[-1]["signal_fraction"] == 1.0


def test_profile_counts_and_order():
    f = pd.DataFrame(
        {
            "label": [1, 1, 0, 0, 1, 0, 1, 0],
            "mlp": [1, 0, 0, 1, 1, 0, 1, 0],
            "expert": [1, -1, 0, -1, -1, 0, 1, -1],
            "hybrid": [1, -1, 0, -1, 1, 0, -1, -1],
        }
    )
    groups = pd.Series(["a", "a", "a", "a", "b", "b", "b", "b"])
    rows = e16.profile(f, groups, ["b", "a"])
    assert [r["group"] for r in rows] == ["b", "a"]
    a = rows[1]
    assert a["n"] == 4 and a["reviewed_positives"] == 1
    assert a["share_of_reviewed_positives"] == 0.5
    assert a["hybrid_coverage"] == 0.5 and a["hybrid_accuracy"] == 1.0


def test_value_on_a_cut_goes_to_the_upper_interval_and_rule_purity():
    cfg = ExpertConfig(
        facts=(FactSpec("DER_mass_vis", (0.5,), ("LOW", "HIGH")),),
        rules=(
            Rule("R1", ("DER_mass_vis:HIGH",), 1, "t"),
            Rule("R2", ("DER_mass_vis:LOW",), 0, "t"),
        ),
    )
    train = pd.DataFrame({"DER_mass_vis": [1.0, 2.0, 3.0, 4.0], "label": [0, 0, 1, 0]})
    system = ExpertSystem.fit(train, cfg)
    cut = system.facts[0].cuts[0]
    groups = e16.mass_groups(pd.DataFrame({"DER_mass_vis": [cut]}), system)
    assert groups.iloc[0] == "HIGH"
    rows = {r["rule"]: r for r in e16.rule_purity(system, {"train": train}, "label")}
    assert rows["R1"]["train_n"] == 2 and rows["R1"]["train_purity"] == 0.5
