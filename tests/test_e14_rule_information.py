import numpy as np
import pandas as pd

from atlas_hybrid.experiments import e14_rule_information as e14


def _data(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    p = np.clip(0.5 + (y - 0.5) * 0.3 + rng.normal(0, 0.2, n), 0.01, 0.99)
    return y, p, rng


def test_noise_expert_adds_no_information():
    y, p, rng = _data()
    noise = rng.choice([0, 1, -1], size=len(y))
    gain = e14.crossfit_logloss(e14.design(p, None), y, 0) - e14.crossfit_logloss(
        e14.design(p, noise), y, 0
    )
    assert gain <= 0.002


def test_expert_that_knows_the_label_adds_information():
    y, p, rng = _data()
    expert = np.where(rng.uniform(size=len(y)) < 0.5, y, -1)
    gain = e14.crossfit_logloss(e14.design(p, None), y, 0) - e14.crossfit_logloss(
        e14.design(p, expert), y, 0
    )
    assert gain > 0.05


def test_disagreements_and_per_rule_counts():
    f = pd.DataFrame(
        {
            "label": [1, 0, 1, 0, 1, 0],
            "expert": [0, 0, 1, -1, 1, 1],
            "mlp": [1, 0, 0, 0, 1, 0],
            "fired": ["R3", "R3", "R1", "", "R1", "R1"],
        }
    )
    d = e14.disagreements(f)
    assert d["n"] == 3 and d["mlp_right"] == 2 / 3
    rules = {r["fired"]: r for r in e14.per_rule(f)}
    assert set(rules) == {"R1", "R3"}
    assert rules["R1"]["n"] == 3 and rules["R1"]["expert_accuracy"] == 2 / 3
