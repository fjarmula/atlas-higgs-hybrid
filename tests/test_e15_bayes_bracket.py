import numpy as np
import pytest
from scipy.stats import norm
from sklearn.neighbors import KNeighborsClassifier

from atlas_hybrid.experiments import e15_bayes_bracket as e15


def test_cover_hart_lower_bound_ends_and_order():
    assert e15.cover_hart_lower(0.0) == 0.0
    assert e15.cover_hart_lower(0.5) == pytest.approx(0.5)
    vals = [e15.cover_hart_lower(r) for r in np.linspace(0, 0.5, 11)]
    assert vals == sorted(vals)
    with pytest.raises(ValueError):
        e15.cover_hart_lower(0.6)


def test_bracket_contains_the_bayes_error_of_two_gaussians():
    rng = np.random.default_rng(0)
    n = 20000
    y = rng.integers(0, 2, n)
    x = (rng.normal(size=n) + np.where(y == 1, 1.0, -1.0))[:, None]
    bayes = norm.cdf(-1.0)
    tr, te = slice(0, 16000), slice(16000, None)
    r1 = e15.error(y[te], KNeighborsClassifier(1).fit(x[tr], y[tr]).predict_proba(x[te])[:, 1])
    q = KNeighborsClassifier(200).fit(x[tr], y[tr]).predict_proba(x[te])[:, 1]
    assert e15.cover_hart_lower(r1) <= bayes + 0.01
    assert bayes <= e15.error(y[te], q) + 0.01


def test_plugin_error_of_an_uninformative_posterior():
    assert e15.plugin_error(np.full(5, 0.5)) == 0.5
