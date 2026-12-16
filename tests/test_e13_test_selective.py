import numpy as np
import pandas as pd
import pytest

from atlas_hybrid import hybrid
from atlas_hybrid.experiments import e13_test_selective as e13


def _frame(p, expert, y):
    p, expert = np.asarray(p, float), np.asarray(expert)
    return pd.DataFrame(
        {"label": y, "p": p, "expert": expert, "hybrid": hybrid.decide(p, expert).decision}
    )


def test_aurc_is_zero_for_a_perfect_ranking():
    y = np.array([0, 1, 0, 1])
    assert e13.aurc(y, y.astype(float)) == 0.0


def test_silent_expert_gives_no_gap():
    rng = np.random.default_rng(0)
    p = rng.uniform(size=60)
    y = (rng.uniform(size=60) < p).astype(int)
    out = e13.selective_gap(_frame(p, np.full(60, -1), y), (0.3,), 50, 0)
    assert out["per_band"][0]["delta_accuracy"] == 0.0


def test_expert_overriding_the_most_confident_event_costs_accuracy():
    # The expert agrees on a wrong, unconfident event and leaves a right, confident one
    # to the band, so at equal coverage the MLP picks better.
    p = np.array([0.95, 0.9, 0.55, 0.1, 0.05, 0.42])
    y = np.array([1, 1, 0, 0, 0, 0])
    expert = np.array([-1, -1, 1, -1, -1, -1])
    out = e13.selective_gap(_frame(p, expert, y), (0.3,), 20, 0)
    assert out["per_band"][0]["delta_accuracy"] < 0
    assert out["negative_bands"] == 1


def test_saved_column_must_match_the_policy():
    f = _frame([0.9, 0.1], [-1, -1], [1, 0])
    f.loc[0, "hybrid"] = hybrid.REVIEW
    with pytest.raises(ValueError):
        e13.selective_gap(f, (0.3,), 5, 0)
