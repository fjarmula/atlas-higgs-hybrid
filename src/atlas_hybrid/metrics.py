"""Scores for probability outputs. The five-system table (decided / review) comes in C4."""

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
