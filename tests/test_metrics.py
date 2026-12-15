import numpy as np

from atlas_hybrid.metrics import (
    decided_scores,
    outcome_counts,
    probability_scores,
    review_scores,
    seed_summary,
)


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


def test_review_scores_hand_example():
    y = np.array([1, 1, 1, 0, 0, 0])
    s = review_scores(y, np.array([1, 0, -1, 0, 1, -1]))
    assert s == {
        "n": 6,
        "decided": 4,
        "coverage": 0.6667,
        "accuracy_on_decided": 0.5,
        "recall_star": 0.3333,
        "reviews": 2,
        "reviewed_positives": 1,
        "positives_labelled_negative": 1,
    }


def test_review_scores_fully_decided():
    y = np.array([1, 1, 0, 0])
    decision = np.array([1, 0, 0, 1])
    s = review_scores(y, decision)
    assert s["reviews"] == 0
    assert s["reviewed_positives"] == 0
    assert s["recall_star"] == 0.5  # ordinary recall: 1 of 2 positives found


def test_review_scores_no_positives():
    s = review_scores(np.array([0, 0, 0]), np.array([0, -1, 1]))
    assert s["recall_star"] is None


def test_decided_scores_keys_subset_of_review_scores():
    y = np.array([1, 0, 1, 0])
    decision = np.array([1, -1, 0, 0])
    assert set(decided_scores(y, decision)) <= set(review_scores(y, decision))


def test_outcome_counts_split_every_event_once():
    y = np.array([1, 0, 1, 0, 1])
    decision = np.array([1, 1, -1, 0, 0])
    assert outcome_counts(y, decision) == {"correct": 2, "incorrect": 2, "review": 1}


def test_seed_summary_mean_std_min_max():
    rows = [{"macro_f1": 0.70}, {"macro_f1": 0.80}, {"macro_f1": 0.90}]
    s = seed_summary(rows, ("macro_f1",))["macro_f1"]
    assert np.isclose(s["mean"], 0.8)
    assert np.isclose(s["std"], 0.1)
    assert (s["min"], s["max"]) == (0.70, 0.90)
    assert seed_summary(rows[:1], ("macro_f1",))["macro_f1"]["std"] == 0.0
