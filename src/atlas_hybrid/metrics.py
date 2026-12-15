"""Scores for probability outputs and for systems that may leave events undecided."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

THRESHOLD = 0.5  # course rule: class 1 when p >= 0.50


def probability_scores(y: np.ndarray, p: np.ndarray, threshold: float = THRESHOLD) -> dict:
    """Macro-F1 is the selection metric in the brief; AUC is threshold-free context."""
    pred = (p >= threshold).astype(int)
    return {
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "accuracy": float(accuracy_score(y, pred)),
        "roc_auc": float(roc_auc_score(y, p)),
    }


def decided_scores(y: np.ndarray, decision: np.ndarray, uncertain: int = -1) -> dict:
    """Coverage and accuracy on the events a system decides; `uncertain` marks the rest."""
    decided = decision != uncertain
    n = int(decided.sum())
    return {
        "n": len(y),
        "decided": n,
        "coverage": round(n / len(y), 4),
        "accuracy_on_decided": round(float((decision[decided] == y[decided]).mean()), 4)
        if n
        else None,
    }


def review_scores(y: np.ndarray, decision: np.ndarray, uncertain: int = -1) -> dict:
    """One row of the results table: `decided_scores` plus what the undecided events cost.

    Recall* counts only accepted true positives, so a positive sent to review is not
    found: accepted true positives / all actual positives.
    """
    undecided = decision == uncertain
    positive = y == 1
    n_pos = int(positive.sum())
    accepted_tp = int((positive & (decision == 1)).sum())
    return {
        **decided_scores(y, decision, uncertain),
        "recall_star": round(accepted_tp / n_pos, 4) if n_pos else None,
        "reviews": int(undecided.sum()),
        "reviewed_positives": int((positive & undecided).sum()),
        "positives_labelled_negative": int((positive & (decision == 0)).sum()),
    }


def seed_summary(
    rows: list[dict], keys: tuple[str, ...] = ("macro_f1", "accuracy", "roc_auc")
) -> dict:
    """Mean, sample std, min and max over seeds."""
    out = {}
    for k in keys:
        v = np.array([r[k] for r in rows], dtype=float)
        out[k] = {
            "mean": float(v.mean()),
            "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
            "min": float(v.min()),
            "max": float(v.max()),
        }
    return out


OUTCOMES = ("correct", "incorrect", "review")


def outcome_counts(y: np.ndarray, decision: np.ndarray, uncertain: int = -1) -> dict[str, int]:
    """Events a system decides correctly, decides wrongly, or hands to review."""
    decided = decision != uncertain
    correct = int((decided & (decision == y)).sum())
    return {
        "correct": correct,
        "incorrect": int(decided.sum()) - correct,
        "review": int((~decided).sum()),
    }
