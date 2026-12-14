import numpy as np
import pandas as pd

from atlas_hybrid.features import Scaler, scale_splits

FEATS = ("a", "b")


def _train() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame({"a": rng.normal(10, 3, 200), "b": rng.normal(-5, 2, 200)})


def test_fit_uses_train_stats_only():
    scaler = Scaler.fit(_train(), FEATS)
    before = scaler.to_dict()
    other = _train() + 100.0
    scaler.transform(other)
    assert scaler.to_dict() == before  # transform never refits
    assert (scaler.transform(other) > 10).all()  # shifted frame stays shifted


def test_train_columns_are_standardised():
    train = _train()
    x = Scaler.fit(train, FEATS).transform(train)
    np.testing.assert_allclose(x.mean(axis=0), 0.0, atol=1e-5)
    np.testing.assert_allclose(x.std(axis=0), 1.0, atol=1e-5)


def test_nan_filled_with_train_median():
    train = _train()
    scaler = Scaler.fit(train, FEATS)
    frame = pd.DataFrame({"a": [np.nan], "b": [0.0]})
    got = scaler.transform(frame)[0, 0]
    median, mean, std = scaler.median[0], scaler.mean[0], scaler.std[0]
    assert np.isclose(median, train["a"].median())
    assert np.isclose(got, (median - mean) / std, atol=1e-6)


def test_constant_column_stays_finite():
    train = pd.DataFrame({"a": np.full(20, 3.0), "b": np.arange(20.0)})
    x = Scaler.fit(train, FEATS).transform(train)
    assert np.isfinite(x).all()
    assert (x[:, 0] == 0).all()


def test_output_dtype_float32():
    train = _train()
    assert Scaler.fit(train, FEATS).transform(train).dtype == np.float32


def test_scale_splits_fits_on_train_only():
    train = _train()
    other = train.assign(**{f: train[f] * 100 for f in FEATS})
    scaler, x = scale_splits({"train": train, "val": other}, FEATS)
    assert scaler == Scaler.fit(train, FEATS)
    assert np.allclose(x["train"], scaler.transform(train))
    assert np.allclose(x["val"], scaler.transform(other))
