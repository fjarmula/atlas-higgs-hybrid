import numpy as np
import pandas as pd
import pytest

from atlas_hybrid import hybrid, metrics
from atlas_hybrid.expert import UNCERTAIN
from atlas_hybrid.hybrid import (
    AGREE,
    BAND,
    CONFIDENT,
    DISAGREE,
    REASONS,
    REVIEW,
    decide,
    join_predictions,
    pick_worked_cases,
    worked_cases_table,
)


def test_frozen_constants():
    assert hybrid.LOW == 0.20
    assert hybrid.HIGH == 0.80
    assert metrics.THRESHOLD == 0.5
    assert REVIEW == -1


@pytest.mark.parametrize(
    ("p", "expert", "reason", "decision"),
    [
        (0.90, 1, AGREE, 1),
        (0.10, 0, AGREE, 0),
        (0.50, 1, AGREE, 1),  # p = 0.50 is MLP class 1
        (0.49, 0, AGREE, 0),
        (0.90, 0, DISAGREE, REVIEW),
        (0.10, 1, DISAGREE, REVIEW),
        (0.50, 0, DISAGREE, REVIEW),
        (0.95, 0, DISAGREE, REVIEW),  # expert decided overrides confidence
        (0.05, 0, AGREE, 0),
        (0.05, 1, DISAGREE, REVIEW),
        (0.95, UNCERTAIN, CONFIDENT, 1),
        (0.05, UNCERTAIN, CONFIDENT, 0),
        (0.80, UNCERTAIN, CONFIDENT, 1),  # inclusive upper bound
        (0.20, UNCERTAIN, CONFIDENT, 0),  # inclusive lower bound
        (0.7999, UNCERTAIN, BAND, REVIEW),
        (0.2001, UNCERTAIN, BAND, REVIEW),
        (0.50, UNCERTAIN, BAND, REVIEW),
        (0.60, UNCERTAIN, BAND, REVIEW),
        (0.30, UNCERTAIN, BAND, REVIEW),
    ],
)
def test_branches(p, expert, reason, decision):
    out = decide(np.array([p]), np.array([expert]))
    assert out.reason[0] == reason
    assert out.decision[0] == decision


def test_reason_counts_sum_and_keys():
    p = np.array([0.9, 0.9, 0.95, 0.5, 0.1])
    expert = np.array([1, 0, UNCERTAIN, UNCERTAIN, 0])
    counts = decide(p, expert).reason_counts()
    assert list(counts) == list(REASONS)
    assert sum(counts.values()) == len(p)
    assert counts == {AGREE: 2, DISAGREE: 1, CONFIDENT: 1, BAND: 1}


def test_accepts_lists_and_integer_decision():
    out = decide([0.9, 0.5, 0.1], [1, UNCERTAIN, 1])
    assert np.issubdtype(out.decision.dtype, np.integer)
    assert out.decision.tolist() == [1, REVIEW, REVIEW]
    assert out.reason.tolist() == [AGREE, BAND, DISAGREE]


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        decide(np.array([0.5, 0.5]), np.array([1]))


def test_bad_expert_code_raises():
    with pytest.raises(ValueError):
        decide(np.array([0.5]), np.array([2]))


@pytest.mark.parametrize("bad", [-0.01, 1.01, np.nan])
def test_bad_probability_raises(bad):
    with pytest.raises(ValueError):
        decide(np.array([bad]), np.array([1]))


FEATURES = ["DER_mass_vis", "PRI_tau_pt"]


def _frames(rows):
    """rows: (EventId, split, label, p, expert, facts, fired) -> baseline, expert, events."""
    ids = [r[0] for r in rows]
    baseline = pd.DataFrame(
        {
            "EventId": ids,
            "label": [r[2] for r in rows],
            "split": [r[1] for r in rows],
            "p": [r[3] for r in rows],
        }
    )
    expert = pd.DataFrame(
        {
            "EventId": ids,
            "label": [r[2] for r in rows],
            "DER_mass_vis": 1.0,
            "PRI_tau_pt": 2.0,
            "facts": [r[5] for r in rows],
            "fired": [r[6] for r in rows],
            "status": "x",
            "expert": [r[4] for r in rows],
            "split": [r[1] for r in rows],
        }
    )
    events = pd.DataFrame(
        {
            "EventId": ids,
            "DER_mass_vis": [10.0 + i for i in ids],
            "PRI_tau_pt": [20.0 + i for i in ids],
            "label": [r[2] for r in rows],
            "split": [r[1] for r in rows],
        }
    )
    return baseline, expert, events


NAN = np.nan
ROWS = [
    # EventId, split, label, p, expert, facts, fired
    (9, "test", 1, 0.90, 1, "f1;f2", "R1"),  # agree, accept 1
    (7, "test", 1, 0.90, 1, "f1", "R1"),  # agree, accept 1 (lowest test A)
    (8, "test", 0, 0.90, 0, NAN, NAN),  # disagree (lowest test B)
    (12, "test", 0, 0.60, 0, NAN, NAN),  # disagree
    (1, "val", 1, 0.90, 1, "f1", "R1"),  # val agree: must be ignored
    (2, "val", 0, 0.90, 0, NAN, NAN),  # val disagree: must be ignored
    (3, "train", 0, 0.50, -1, NAN, NAN),  # band
]


def test_join_sorted_and_consistent_with_decide():
    b, e, ev = _frames(ROWS)
    out = join_predictions(b, e, ev, FEATURES)
    order = list(zip(out["split"], out["EventId"], strict=True))
    assert order == sorted(order)
    ref = decide(out["p"].to_numpy(), out["expert"].to_numpy())
    assert out["hybrid"].tolist() == ref.decision.tolist()
    assert out["reason"].tolist() == ref.reason.tolist()
    assert out["mlp"].tolist() == (out["p"] >= 0.5).astype(int).tolist()
    assert out.loc[out["EventId"] == 7, "DER_mass_vis"].item() == 17.0
    assert {"facts", "fired", "status", "expert"} <= set(out.columns)


def test_join_raises_when_event_sets_differ():
    b, e, ev = _frames(ROWS)
    with pytest.raises(ValueError):
        join_predictions(b, e.iloc[:-1], ev, FEATURES)


def test_join_raises_when_labels_disagree():
    b, e, ev = _frames(ROWS)
    e.loc[0, "label"] = 1 - e.loc[0, "label"]
    with pytest.raises(ValueError):
        join_predictions(b, e, ev, FEATURES)


def _joined(rows=ROWS):
    return join_predictions(*_frames(rows), FEATURES)


def test_pick_worked_cases_lowest_test_id_per_group():
    cases = pick_worked_cases(_joined())
    assert cases["case"].tolist() == ["A", "B"]
    assert cases["EventId"].tolist() == [7, 8]
    assert (cases["split"] == "test").all()


def test_pick_worked_cases_raises_on_empty_group():
    no_b = [r for r in ROWS if r[0] != 8 and r[0] != 12]
    with pytest.raises(ValueError):
        pick_worked_cases(_joined(no_b))
    only_val = [r if r[0] not in (7, 9) else (r[0], "val", *r[2:]) for r in ROWS]
    with pytest.raises(ValueError):
        pick_worked_cases(_joined(only_val))


def test_worked_cases_table_layout_and_values():
    cases = pick_worked_cases(_joined())
    t = worked_cases_table(cases, FEATURES)
    assert list(t.columns) == ["Field", "Case A", "Case B"]
    fields = t["Field"].tolist()
    assert "DER_mass_vis (GeV)" in fields
    row = t.set_index("Field")
    assert row.loc["Facts", "Case A"] == "f1"
    assert row.loc["Facts", "Case B"] == "(none)"
    assert row.loc["Fired rules", "Case B"] == "(none)"
    assert row.loc["Hybrid decision", "Case A"] == "accept class 1"
    assert row.loc["Hybrid decision", "Case B"] == "review"
    assert row.loc["Expert output", "Case A"] == "1"
    assert row.loc["MLP p", "Case A"] == "0.9000"
    assert row.loc["DER_mass_vis (GeV)", "Case A"] == "17.000"


def _table_events():
    base = _joined()
    tuned = base.copy()
    tuned["mlp"] = 1 - tuned["mlp"]
    return {"baseline": base, "tuned": tuned}


def test_table_decisions_order_and_split_filter():
    ev = _table_events()
    dec = hybrid.table_decisions(ev, "test")
    assert list(dec) == [
        "y",
        "Baseline MLP",
        "Expert",
        "Baseline hybrid",
        "Tuned MLP",
        "Tuned hybrid",
    ]
    assert all(len(v) == 4 for v in dec.values())
    assert (dec["Tuned MLP"] == 1 - dec["Baseline MLP"]).all()


def test_table_decisions_raises_when_events_differ():
    ev = _table_events()
    ev["tuned"] = ev["tuned"].iloc[1:]
    with pytest.raises(ValueError):
        hybrid.table_decisions(ev, "test")


def test_split_scores_rows_and_reasons():
    scored = hybrid.split_scores(_joined())
    assert list(scored) == ["val", "test"]
    assert list(scored["test"]["rows"]) == ["Baseline MLP", "Expert", "Baseline hybrid"]
    assert list(scored["test"]["hybrid_reasons"]) == list(hybrid.REASONS)
    assert sum(scored["test"]["hybrid_reasons"].values()) == 4


def test_table_scores_rows_and_outcomes_keys():
    scored = hybrid.table_scores(_table_events())
    assert list(scored["test"]) == ["rows", "outcomes"]
    assert list(scored["test"]["rows"]) == list(scored["test"]["outcomes"])
    assert len(scored["test"]["rows"]) == 5


def test_decide_default_band_unchanged_and_validated():
    rng = np.random.default_rng(0)
    p = np.clip(rng.uniform(0, 1, 200), 0, 1)
    expert = rng.choice([0, 1, UNCERTAIN], 200)
    a = hybrid.decide(p, expert)
    b = hybrid.decide(p, expert, low=0.20, high=0.80)
    assert np.array_equal(a.decision, b.decision)
    wide = hybrid.decide(p, expert, low=0.5, high=0.5)
    assert (wide.reason != hybrid.BAND).all()
    for low, high in [(-0.1, 0.8), (0.6, 0.8), (0.2, 0.4), (0.2, 1.1)]:
        with pytest.raises(ValueError, match="band"):
            hybrid.decide(p, expert, low=low, high=high)


def test_decide_threshold_moves_only_the_mlp_class():
    p = np.array([0.3, 0.45, 0.55, 0.85])
    expert = np.array([1, 1, 0, UNCERTAIN])
    at_half = hybrid.decide(p, expert)
    at_04 = hybrid.decide(p, expert, threshold=0.4)
    assert list(hybrid.mlp_class(p, 0.4)) == [0, 1, 1, 1]
    assert list(at_half.reason) == [DISAGREE, DISAGREE, DISAGREE, CONFIDENT]
    assert list(at_04.reason) == [DISAGREE, AGREE, DISAGREE, CONFIDENT]
    with pytest.raises(ValueError, match="threshold"):
        hybrid.decide(p, expert, threshold=0.9)
