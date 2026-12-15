import numpy as np
import pandas as pd
import pytest

from atlas_hybrid.rules import (
    AGREE,
    CONFLICT,
    NONE_FIRED,
    UNCERTAIN,
    ExpertConfig,
    ExpertSystem,
    FactCuts,
    FactSpec,
    Rule,
    expert_scores,
    support_table,
)

R1 = Rule("R1", ("A:HIGH",), 1, "t")
R2 = Rule("R2", ("B:LOW",), 0, "t")


def _system(*rules: Rule) -> ExpertSystem:
    return ExpertSystem(
        (
            FactCuts("A", (10.0, 20.0), ("LOW", None, "HIGH")),
            FactCuts("B", (5.0,), ("LOW", "HIGH")),
        ),
        rules or (R1, R2),
    )


def _events() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "A": [25.0, 25.0, 5.0, 15.0, np.nan],
            "B": [1.0, 9.0, 1.0, 9.0, np.nan],
        },
        index=[40, 30, 20, 10, 0],
    )


def test_fit_cuts_are_rounded_train_quantiles():
    train = pd.DataFrame({"A": [0.0, 1.23, 2.0, np.nan]})
    cfg = ExpertConfig(
        facts=(FactSpec("A", (0.25, 0.75), ("LOW", None, "HIGH")),),
        rules=(Rule("R1", ("A:HIGH",), 1, "t"), Rule("R2", ("A:LOW",), 0, "t")),
    )
    fitted = ExpertSystem.fit(train, cfg)
    assert fitted.facts[0].cuts == (0.6, 1.6)
    assert fitted.facts[0].levels == ("LOW", None, "HIGH")
    assert fitted.rules == cfg.rules


def test_fit_rejects_collapsed_cuts():
    train = pd.DataFrame({"A": [1.0, 1.0, 1.0, 1.0]})
    cfg = ExpertConfig(
        facts=(FactSpec("A", (0.25, 0.75), ("LOW", None, "HIGH")),),
        rules=(Rule("R1", ("A:HIGH",), 1, "t"), Rule("R2", ("A:LOW",), 0, "t")),
    )
    with pytest.raises(ValueError, match="collapse"):
        ExpertSystem.fit(train, cfg)


def test_value_on_cut_goes_to_upper_interval():
    frame = pd.DataFrame({"A": [9.9, 10.0, 19.9, 20.0], "B": [4.9, 5.0, 5.0, 5.0]})
    facts = _system().assert_facts(frame)
    assert facts["A:LOW"].tolist() == [True, False, False, False]
    assert facts["A:HIGH"].tolist() == [False, False, False, True]
    assert facts["B:LOW"].tolist() == [True, False, False, False]
    assert facts["B:HIGH"].tolist() == [False, True, True, True]


def test_unnamed_interval_and_nan_assert_no_fact():
    facts = _system().assert_facts(_events())
    assert list(facts.columns) == ["A:LOW", "A:HIGH", "B:LOW", "B:HIGH"]
    assert not facts.loc[10, ["A:LOW", "A:HIGH"]].any()  # A = 15 is in the None interval
    assert not facts.loc[0].any()  # NaN


def test_rule_fires_only_when_all_conditions_hold():
    system = _system(Rule("R", ("A:HIGH", "B:HIGH"), 1, "t"))
    frame = pd.DataFrame({"A": [25.0, 25.0, 5.0, 5.0], "B": [9.0, 1.0, 9.0, 1.0]})
    assert system.infer(frame).fired["R"].tolist() == [True, False, False, False]


def test_agreeing_rules_decide_that_class():
    inf = _system().infer(_events())
    assert inf.status[1] == AGREE and inf.decision[1] == 1
    assert inf.status[2] == AGREE and inf.decision[2] == 0


def test_conflict_is_uncertain():
    inf = _system().infer(_events())
    assert inf.fired.iloc[0].tolist() == [True, True]
    assert inf.status[0] == CONFLICT
    assert inf.decision[0] == UNCERTAIN


def test_no_rule_fired_is_uncertain():
    inf = _system().infer(_events())
    for i in (3, 4):
        assert inf.status[i] == NONE_FIRED
        assert inf.decision[i] == UNCERTAIN


def test_two_rules_of_same_class_still_agree():
    system = _system(R1, R2, Rule("R3", ("B:HIGH",), 1, "t"))
    inf = system.infer(pd.DataFrame({"A": [25.0], "B": [9.0]}))
    assert inf.fired.iloc[0].tolist() == [True, False, True]
    assert inf.status[0] == AGREE and inf.decision[0] == 1


def test_trace_of_a_conflicting_event():
    trace = _system().infer(_events()).trace(0)
    assert trace.values == {"A": 25.0, "B": 1.0}
    assert trace.facts == ("A:HIGH", "B:LOW")
    assert trace.fired == ("R1", "R2")
    assert trace.status == CONFLICT
    assert trace.decision == UNCERTAIN


def test_trace_of_an_event_without_facts():
    trace = _system().infer(_events()).trace(4)
    assert np.isnan(trace.values["A"])
    assert trace.facts == () and trace.fired == ()
    assert trace.status == NONE_FIRED


def test_to_frame_one_row_per_event_in_input_order():
    out = _system().infer(_events()).to_frame()
    assert list(out.columns) == ["A", "B", "facts", "fired", "status", "expert"]
    assert out["A"].tolist()[:4] == [25.0, 25.0, 5.0, 15.0]
    assert out["facts"].tolist() == ["A:HIGH;B:LOW", "A:HIGH;B:HIGH", "A:LOW;B:LOW", "B:HIGH", ""]
    assert out["fired"].tolist() == ["R1;R2", "R1", "R2", "", ""]
    assert out["status"].tolist() == [CONFLICT, AGREE, AGREE, NONE_FIRED, NONE_FIRED]
    assert out["expert"].tolist() == [UNCERTAIN, 1, 0, UNCERTAIN, UNCERTAIN]


@pytest.mark.parametrize(
    ("quantiles", "levels"),
    [
        ((0.3, 0.7), ("LOW", "HIGH")),
        ((0.3,), ("LOW", None, "HIGH")),
        ((0.7, 0.3), ("LOW", None, "HIGH")),
        ((0.5, 0.5), ("LOW", None, "HIGH")),
        ((0.0, 0.5), ("LOW", None, "HIGH")),
        ((0.5, 1.0), ("LOW", None, "HIGH")),
    ],
)
def test_factspec_rejects_bad_quantiles_or_levels(quantiles, levels):
    with pytest.raises(ValueError):
        FactSpec("A", quantiles, levels)


def test_rule_rejects_bad_conclusion_and_empty_conditions():
    with pytest.raises(ValueError, match="conclusion"):
        Rule("R", ("A:HIGH",), 2, "t")
    with pytest.raises(ValueError, match="condition"):
        Rule("R", (), 1, "t")


def test_expert_config_validation():
    facts = (FactSpec("A", (0.5,), ("LOW", "HIGH")),)
    low0 = Rule("R0", ("A:LOW",), 0, "t")
    high1 = Rule("R1", ("A:HIGH",), 1, "t")
    assert ExpertConfig(facts, (low0, high1)).rules == (low0, high1)
    with pytest.raises(ValueError, match="unique"):
        ExpertConfig(facts, (low0, Rule("R0", ("A:HIGH",), 1, "t")))
    with pytest.raises(ValueError, match="unknown facts"):
        ExpertConfig(facts, (low0, Rule("R1", ("A:MID",), 1, "t")))
    with pytest.raises(ValueError, match="each class"):
        ExpertConfig(facts, (low0, Rule("R1", ("A:HIGH",), 0, "t")))


def test_support_table_counts_and_purity():
    train = _events().reset_index(drop=True).assign(y=[1, 1, 0, 0, 1])
    table = support_table(_system(), train, "y")
    assert table["name"].tolist() == [
        "A:LOW",
        "(no fact)",
        "A:HIGH",
        "B:LOW",
        "B:HIGH",
        "R1",
        "R2",
    ]
    assert table["kind"].tolist() == ["interval"] * 5 + ["rule"] * 2
    assert table["condition"].tolist()[:3] == ["A < 10.0", "10.0 <= A < 20.0", "20.0 <= A"]
    assert table["condition"].tolist()[5] == "IF A:HIGH THEN 1"
    assert table["n"].tolist() == [1, 1, 2, 2, 2, 2, 2]
    assert table["signal"].tolist() == [0, 0, 2, 1, 1, 2, 1]
    assert (table["signal"] + table["background"]).tolist() == table["n"].tolist()
    assert table["class"].tolist() == [0, 0, 1, 0, 0, 1, 0]
    assert table["purity"].tolist() == [1.0, 1.0, 1.0, 0.5, 0.5, 1.0, 0.5]


def test_support_table_empty_region_has_nan_purity():
    train = pd.DataFrame({"A": [25.0, 25.0], "B": [9.0, 9.0], "y": [1, 0]})
    row = support_table(_system(), train, "y").set_index("name").loc["R2"]
    assert row["n"] == 0 and np.isnan(row["purity"])


def test_expert_scores_keys_counts_and_default_splits():
    system = _system()
    ev = _events().assign(label=[1, 0, 0, 1, 1])
    parts = {"train": ev, "val": ev, "test": ev}
    inferred = {k: system.infer(v) for k, v in parts.items()}
    scored = expert_scores(inferred, parts, "label")
    assert list(scored) == ["train", "val"]
    assert list(scored["val"])[-2:] == ["status", "fired"]
    assert sum(scored["val"]["status"].values()) == len(ev)
    assert scored["val"]["status"][CONFLICT] == 1
    assert scored["val"]["fired"] == {"R1": 2, "R2": 2}
