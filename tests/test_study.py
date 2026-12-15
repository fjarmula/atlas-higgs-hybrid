import numpy as np
import pandas as pd
import pytest

from atlas_hybrid import study
from atlas_hybrid.config import load_config


def _cells_frame(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.uniform(0, 100, n)
    b = rng.uniform(0, 100, n)
    # signal where a is large: cells with high a are pure, low a are pure background
    y = (a + rng.normal(0, 10, n) > 50).astype(int)
    return pd.DataFrame({"a": a, "b": b, "label": y})


def test_oracle_coverage_grows_and_purity_falls():
    train, val = _cells_frame(seed=0), _cells_frame(seed=1)
    rows = study.oracle_curve(train, val, ("a", "b"), "label", 5, (0.2, 0.5, 1.0))
    cov = [r["train_coverage"] for r in rows]
    assert cov == sorted(cov)
    assert all(c >= t for c, t in zip(cov, (0.2, 0.5, 1.0), strict=True))
    acc = [r["val_accuracy"] for r in rows]
    assert acc[0] >= acc[-1]
    assert rows[-1]["train_coverage"] == pytest.approx(1.0)


def test_oracle_uses_train_only_for_cells():
    train = _cells_frame(seed=0)
    val = _cells_frame(seed=1)
    flipped = val.assign(label=1 - val["label"])
    a = study.oracle_curve(train, val, ("a", "b"), "label", 4, (0.5,))[0]
    b = study.oracle_curve(train, flipped, ("a", "b"), "label", 4, (0.5,))[0]
    # same cells and same val coverage; only the val labels moved
    assert a["cells"] == b["cells"] and a["val_coverage"] == b["val_coverage"]
    assert a["val_accuracy"] == pytest.approx(1 - b["val_accuracy"])


def test_oracle_missing_gets_own_cell():
    train = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0, np.nan, np.nan], "label": [0, 0, 1, 1, 1, 1]})
    val = pd.DataFrame({"a": [np.nan, 1.0], "label": [1, 0]})
    rows = study.oracle_curve(train, val, ("a",), "label", 2, (0.3,))
    # the NaN cell is the purest and largest train cell; only the NaN val row is covered
    assert rows[0]["val_coverage"] == 0.5
    assert rows[0]["val_accuracy"] == 1.0


def test_selective_curve_orders_by_confidence():
    y = np.array([1, 0, 1, 1])
    p = np.array([0.99, 0.01, 0.4, 0.45])  # last two are wrong and least confident
    rows = study.selective_curve(y, p, (0.5, 1.0))
    assert rows[0]["accuracy"] == 1.0 and rows[0]["decided"] == 2
    assert rows[1]["accuracy"] == pytest.approx(0.5)


def test_bootstrap_is_deterministic_and_brackets_diff():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    good = np.clip(y * 0.8 + rng.uniform(0, 0.3, 300), 0, 1)
    bad = rng.uniform(0, 1, 300)
    a = study.paired_bootstrap(y, good, bad, 200, seed=3)
    b = study.paired_bootstrap(y, good, bad, 200, seed=3)
    assert a == b
    assert a["ci95_low"] <= a["mean_diff"] <= a["ci95_high"]
    assert a["observed_diff"] > 0


def test_rounded_is_recursive():
    out = study.rounded({"a": [0.123456, np.float64(1.00004)], "b": np.int64(3)})
    assert out == {"a": [0.1235, 1.0], "b": 3}


def test_full_feature_columns_exclude_every_configured_excluded_column():
    excluded = list(load_config().data.excluded)
    cols = [*excluded, "DER_a", "PRI_b", "x"]
    assert study.full_feature_columns(cols) == ["DER_a", "PRI_b"]


def test_join_full_features_is_one_to_one_and_clean():
    events = pd.DataFrame({"EventId": [3, 1, 2], "label": [0, 1, 0], "split": ["train"] * 3})
    raw = pd.DataFrame(
        {"EventId": [1, 2, 3, 4], "DER_a": [1.0, 2.0, np.nan, 4.0], "PRI_b": [5.0, 6.0, 7.0, 8.0]}
    )
    joined, cols = study.join_full_features(events, raw, "label", "split")
    assert cols == ["DER_a", "PRI_b"]
    assert list(joined["EventId"]) == [3, 1, 2]
    assert joined.loc[0, "PRI_b"] == 7.0
    with pytest.raises(ValueError):
        study.join_full_features(events, pd.concat([raw, raw.iloc[:1]]), "label", "split")
    with pytest.raises(ValueError):
        study.join_full_features(events, raw[raw["EventId"] != 2], "label", "split")


def test_knn_selects_k_from_train_only():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 2)).astype(np.float32)
    y = (x[:, 0] > 0).astype(int)
    p, info = study.knn_proba(x, y, x[:10], (5, 15), 3, seed=0)
    assert info["selected_k"] in (5, 15) and len(p) == 10


def test_run_probe_refuses_the_test_split():
    frame = _cells_frame(n=20)
    with pytest.raises(ValueError, match="train and validation"):
        study.run_probe(
            {"train": frame, "val": frame, "test": frame},
            frame,
            tuning_summary={},
            expert=None,
            features=("a",),
            label="label",
            study=study.StudyConfig(),
            baseline=None,
            train_cfg=None,
            seed=0,
        )
