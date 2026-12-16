"""E15: a bracket on the Bayes error of the four inputs (C8, D51). Diagnostic only.

Lower side: Cover and Hart (1967) show that, as the training set grows, the 1-NN error R1
satisfies R1 <= 2 R* (1 - R*), so R* >= (1 - sqrt(1 - 2 R1)) / 2. Upper side: R* is at most
the error of any classifier, so the best measured error bounds it from above (optimistic,
since k is read on validation). Everything is fitted on train plus the extra events of E11
(none in the frozen split) and scored on the frozen validation split; test is not loaded.
The lower bound is asymptotic: with finite data it is an estimate, not a guarantee.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier

from atlas_hybrid import study
from atlas_hybrid.experiments.common import ExperimentInputs
from atlas_hybrid.experiments.e11_scaling import check_disjoint
from atlas_hybrid.features import Scaler
from atlas_hybrid.tables import markdown_rows

ALL = "all"


def cover_hart_lower(r1: float) -> float:
    """Smallest R* consistent with the asymptotic 1-NN error r1 (two classes)."""
    if not 0.0 <= r1 <= 0.5:
        raise ValueError("1-NN error must be in [0, 0.5]")
    return float((1.0 - np.sqrt(1.0 - 2.0 * r1)) / 2.0)


def error(y: np.ndarray, q: np.ndarray) -> float:
    """Error of the class q >= 0.5."""
    return float(((q >= 0.5).astype(int) != y).mean())


def plugin_error(q: np.ndarray) -> float:
    """Bayes error implied if q were the true posterior: mean of min(q, 1 - q)."""
    return float(np.minimum(q, 1.0 - q).mean())


def run(inputs: ExperimentInputs) -> dict:
    cfg, label, feats = inputs.cfg, inputs.label, list(inputs.features)
    pool = inputs.pool
    if pool is None:
        raise ValueError("E15 needs the extra events (registry needs_pool)")
    # Test is not passed: `data.extra_events` already dropped every test EventId.
    overlap = check_disjoint(pool, inputs.train, inputs.val)
    big = pd.concat([inputs.train[[*feats, label]], pool[[*feats, label]]], ignore_index=True)
    scaler = Scaler.fit(inputs.train, feats)
    xb, yb = scaler.transform(big), big[label].to_numpy()
    xv, yv = scaler.transform(inputs.val), inputs.val[label].to_numpy()

    rng = np.random.default_rng(inputs.seed)
    nn = {}
    for n in [*cfg.bayes_nn_sizes, ALL]:
        idx = np.arange(len(yb)) if n == ALL else rng.choice(len(yb), int(n), replace=False)
        model = KNeighborsClassifier(n_neighbors=1).fit(xb[idx], yb[idx])
        r1 = error(yv, model.predict_proba(xv)[:, 1])
        nn[str(n) if n != ALL else ALL] = {
            "n_fit": len(idx),
            "nn_error": r1,
            "lower_bound": cover_hart_lower(r1),
        }

    knn = {}
    for k in cfg.bayes_knn_k:
        q = KNeighborsClassifier(n_neighbors=k).fit(xb, yb).predict_proba(xv)[:, 1]
        knn[str(k)] = {"error": error(yv, q), "plugin": plugin_error(q)}
    q = study.hgb_proba(xb, yb, xv, inputs.seed)
    hgb = {"error": error(yv, q), "plugin": plugin_error(q)}

    best_name, best = min(
        [("hgb", hgb["error"]), *((f"knn_k{k}", v["error"]) for k, v in knn.items())],
        key=lambda t: t[1],
    )
    return {
        "setup": {
            "n_fit_all": len(yb),
            "n_val": len(yv),
            "overlap_with_train_val": overlap,
            "nn_sizes": list(cfg.bayes_nn_sizes),
            "knn_k": list(cfg.bayes_knn_k),
            "hgb": f"sklearn defaults, random_state={inputs.seed}",
            "scaler": "z-score fitted on the frozen train split",
        },
        "one_nn": nn,
        "knn": knn,
        "hgb": hgb,
        "bracket": {
            "lower": nn[ALL]["lower_bound"],
            "upper": best,
            "upper_from": best_name,
            "max_accuracy": 1.0 - nn[ALL]["lower_bound"],
        },
    }


def render(results: dict) -> str:
    s, b = results["setup"], results["bracket"]
    return "\n".join(
        [
            "# E15 Bayes-error bracket for the four inputs (diagnostic, validation only)",
            "",
            f"Fitted on the frozen train split plus extra challenge events ({s['n_fit_all']} in "
            f"all, overlap with train and val {s['overlap_with_train_val']}), z-scored on train, "
            f"scored on the frozen val split ({s['n_val']}). Lower bound from the 1-NN error "
            "(Cover and Hart, asymptotic); upper bound is the best measured error (k read on "
            "val, so optimistic). Test is not loaded.",
            "",
            f"Bracket: {b['lower']:.4f} <= R* <= {b['upper']:.4f} ({b['upper_from']}).",
            "",
            "## 1-NN and the Cover-Hart lower bound",
            "",
            markdown_rows([{"fit": k, **v} for k, v in results["one_nn"].items()]),
            "## k-NN and HGB on all events",
            "",
            markdown_rows(
                [{"model": f"knn k={k}", **v} for k, v in results["knn"].items()]
                + [{"model": "hgb", **results["hgb"]}]
            ),
        ]
    )
