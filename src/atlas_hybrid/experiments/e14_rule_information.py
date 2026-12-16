"""E14: do the expert's outputs carry information about the label beyond p? (C8, D51)

E1 and E13 show the hybrid below MLP confidence at equal coverage, which suggests the rules
add nothing the MLP lacks. This stage asks it directly, on the saved seed-42 outputs:
1. a logistic calibration of the label on logit(p), with and without expert dummies,
   scored by out-of-fold log loss on validation (5 stratified folds); the model fitted on
   all of validation is then applied, unchanged, to test;
2. on events where the expert and the MLP disagree, who is right;
3. per rule, accuracy of the expert and of the MLP on the events where it fires.
Nothing is fitted on test and no choice reads it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold

from atlas_hybrid import hybrid, metrics
from atlas_hybrid.experiments.common import ExperimentInputs
from atlas_hybrid.expert import UNCERTAIN
from atlas_hybrid.tables import markdown_rows

FOLDS = 5
EPS = 1e-6
# Unpenalised fit (as E10), so the expert terms are not shrunk towards "no information".
ALPHA = 0.0


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def design(p: np.ndarray, expert: np.ndarray | None) -> np.ndarray:
    """Columns logit(p), and if `expert` is given, indicators for expert = 1 and expert = 0."""
    cols = [logit(p)]
    if expert is not None:
        cols += [(expert == 1).astype(float), (expert == 0).astype(float)]
    return np.column_stack(cols)


def crossfit_logloss(x: np.ndarray, y: np.ndarray, seed: int) -> float:
    """Out-of-fold log loss of a logistic fit, stratified folds."""
    oof = np.zeros(len(y))
    for tr, te in StratifiedKFold(FOLDS, shuffle=True, random_state=seed).split(x, y):
        model = LogisticRegression(alpha=ALPHA, max_iter=1000).fit(x[tr], y[tr])
        oof[te] = model.predict_proba(x[te])[:, 1]
    return float(log_loss(y, oof))


def selective_accuracy(y: np.ndarray, q: np.ndarray, n: int) -> float:
    """Accuracy of class q >= 0.5 on the n events with the largest |q - 0.5|."""
    top = np.argsort(-np.abs(q - metrics.THRESHOLD), kind="stable")[:n]
    return float((hybrid.mlp_class(q[top]) == y[top]).mean())


def disagreements(frame: pd.DataFrame) -> dict:
    """Events where the expert decides against the MLP class: who is right."""
    d = frame[(frame["expert"] != UNCERTAIN) & (frame["expert"] != frame["mlp"])]
    n = len(d)
    return {
        "n": n,
        "signal": int(d["label"].sum()),
        "expert_right": float((d["expert"] == d["label"]).mean()) if n else None,
        "mlp_right": float((d["mlp"] == d["label"]).mean()) if n else None,
    }


def per_rule(frame: pd.DataFrame) -> list[dict]:
    """Per fired-rule pattern (e.g. "R3", "R3;R4"): expert and MLP accuracy on those events."""
    rows = []
    fired = frame["fired"].fillna("")
    for pattern in sorted(p for p in fired.unique() if p):
        d = frame[fired == pattern]
        rows.append(
            {
                "fired": pattern,
                "n": len(d),
                "expert_accuracy": float((d["expert"] == d["label"]).mean()),
                "mlp_accuracy": float((d["mlp"] == d["label"]).mean()),
                "disagree_share": float((d["expert"] != d["mlp"]).mean()),
            }
        )
    return rows


def run(inputs: ExperimentInputs) -> dict:
    if inputs.saved is None:
        raise ValueError("E14 needs the saved per-event outputs (registry needs_saved)")
    ev = inputs.saved["hybrid"].sort_values("EventId")
    val, test = (ev[ev["split"] == s] for s in ("val", "test"))
    yv, pv, ev_ = val["label"].to_numpy(), val["p"].to_numpy(float), val["expert"].to_numpy()
    calib = {}
    for name, ex in (("p", None), ("p_expert", ev_)):
        calib[name] = crossfit_logloss(design(pv, ex), yv, inputs.seed)
    model = LogisticRegression(alpha=ALPHA, max_iter=1000).fit(design(pv, ev_), yv)

    yt, pt, et = test["label"].to_numpy(), test["p"].to_numpy(float), test["expert"].to_numpy()
    q = model.predict_proba(design(pt, et))[:, 1]
    decided = int((test["hybrid"] != hybrid.REVIEW).sum())
    hyb = test[test["hybrid"] != hybrid.REVIEW]
    return {
        "setup": {
            "source": "saved per-event outputs of the baseline hybrid (seed 42)",
            "folds": FOLDS,
            "fold_seed": inputs.seed,
        },
        "calibration_val": {
            "logloss_p": calib["p"],
            "logloss_p_expert": calib["p_expert"],
            "gain": calib["p"] - calib["p_expert"],
            "coef_logit_p": float(model.coef_[0][0]),
            "coef_expert_1": float(model.coef_[0][1]),
            "coef_expert_0": float(model.coef_[0][2]),
        },
        "test_selective": {
            "coverage": decided / len(test),
            "hybrid_accuracy": float((hyb["hybrid"] == hyb["label"]).mean()),
            "mlp_accuracy": selective_accuracy(yt, pt, decided),
            "p_expert_accuracy": selective_accuracy(yt, q, decided),
        },
        "disagreements": {s: disagreements(f) for s, f in (("val", val), ("test", test))},
        "per_rule": {s: per_rule(f) for s, f in (("val", val), ("test", test))},
    }


def render(results: dict) -> str:
    c = results["calibration_val"]
    t = results["test_selective"]
    lines = [
        "# E14 Do the expert outputs carry information beyond p? (saved outputs)",
        "",
        "Baseline hybrid, seed 42. Logistic calibration of the label on logit(p), with and "
        f"without expert indicators, {results['setup']['folds']}-fold out-of-fold log loss on "
        "validation; the model fitted on all of validation is applied unchanged to test. "
        "Lower log loss is better; a positive gain would mean the rules add information.",
        "",
        "## Calibration on validation",
        "",
        markdown_rows(
            [
                {
                    "log loss, p": c["logloss_p"],
                    "log loss, p + expert": c["logloss_p_expert"],
                    "gain": c["gain"],
                    "coef logit p": c["coef_logit_p"],
                    "coef expert=1": c["coef_expert_1"],
                    "coef expert=0": c["coef_expert_0"],
                }
            ]
        ),
        "## Test, at the hybrid's coverage",
        "",
        markdown_rows(
            [
                {
                    "coverage": t["coverage"],
                    "hybrid acc": t["hybrid_accuracy"],
                    "MLP |p - 0.5| acc": t["mlp_accuracy"],
                    "q(p, expert) acc": t["p_expert_accuracy"],
                }
            ]
        ),
        "## Disagreements (expert decides against the MLP class)",
        "",
        markdown_rows([{"split": s, **d} for s, d in results["disagreements"].items()]),
    ]
    for split, rows in results["per_rule"].items():
        lines += [f"## Per fired-rule pattern, {split}", "", markdown_rows(rows)]
    return "\n".join(lines)
