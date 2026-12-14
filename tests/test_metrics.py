import numpy as np

from atlas_hybrid.metrics import decided_scores, probability_scores


def test_threshold_is_inclusive_at_half():
    y = np.array([1, 0])
    s = probability_scores(y, np.array([0.5, 0.49]))
    assert s["accuracy"] == 1.0  # p = 0.5 -> class 1, p = 0.49 -> class 0


def test_keys_and_hand_example():
    y = np.array([1, 1, 0, 0])
    p = np.array([0.9, 0.4, 0.6, 0.1])
    s = probability_scores(y, p)
    assert set(s) == {"macro_f1", "accuracy", "roc_auc"}
    assert s["accuracy"] == 0.5
    assert np.isclose(s["roc_auc"], 0.75)


def test_perfect_separation():
    y = np.array([1, 1, 0, 0])
    s = probability_scores(y, np.array([0.9, 0.8, 0.2, 0.1]))
    assert s == {"macro_f1": 1.0, "accuracy": 1.0, "roc_auc": 1.0}


def test_decided_scores_excludes_uncertain():
    y = np.array([1, 0, 1, 0])
    s = decided_scores(y, np.array([1, -1, 0, 0]))
    assert s == {"n": 4, "decided": 3, "coverage": 0.75, "accuracy_on_decided": 0.6667}


def test_decided_scores_all_uncertain():
    s = decided_scores(np.array([1, 0]), np.array([-1, -1]))
    assert s["decided"] == 0 and s["coverage"] == 0.0
    assert s["accuracy_on_decided"] is None
