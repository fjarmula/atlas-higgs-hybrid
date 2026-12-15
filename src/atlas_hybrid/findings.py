"""C6 descriptive analyses on saved per-event outputs: the review queue and bootstrap
intervals of the test table. Nothing here fits, selects or trains; data in, data out.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from atlas_hybrid import data, hybrid, metrics
from atlas_hybrid.tables import markdown_rows

ACCEPTED = "accepted"
REVIEWED = "reviewed"

# Row pairs whose difference a reader of the main table is likely to read as a result.
TABLE_PAIRS = (
    ("Tuned MLP", "Baseline MLP"),
    ("Tuned hybrid", "Baseline hybrid"),
    ("Baseline hybrid", "Expert"),
    ("Expert", "Baseline MLP"),
    ("Baseline hybrid", "Baseline MLP"),
)
TABLE_METRICS = ("coverage", "accuracy_on_decided", "recall_star")


# Review queue -----------------------------------------------------------------------


def _group(ev: pd.DataFrame, features: Sequence[str], n_total: int, n_signal: int) -> dict:
    """What one slice of events looks like: size, signal content, MLP confidence, kinematics."""
    y = ev["label"].to_numpy()
    p = ev["p"].to_numpy()
    out = {
        "n": len(ev),
        "share_of_events": len(ev) / n_total,
        "signal_fraction": float(y.mean()) if len(ev) else None,
        "share_of_all_signal": int(y.sum()) / n_signal,
        "mlp_p_mean": float(p.mean()) if len(ev) else None,
        "mlp_confidence_mean": float(np.abs(p - 0.5).mean()) if len(ev) else None,
        "mlp_in_band": float(((p > hybrid.LOW) & (p < hybrid.HIGH)).mean()) if len(ev) else None,
        "median_gev": {f: float(ev[f].median()) if len(ev) else None for f in features},
    }
    decided = ev["hybrid"].to_numpy() != hybrid.REVIEW
    if decided.all() and len(ev):
        out["accuracy"] = float((ev["hybrid"].to_numpy() == y).mean())
    return out


def review_queue(events: pd.DataFrame, features: Sequence[str]) -> dict:
    """Accepted vs reviewed events of one hybrid on one split, and each reason code.

    `events` is one split of `hybrid.join_predictions` output (columns label, p, hybrid,
    reason and the features). Descriptive only: it reads decisions, it makes none.
    """
    n, n_signal = len(events), int(events["label"].sum())
    review = events["hybrid"] == hybrid.REVIEW
    groups = {
        "all": _group(events, features, n, n_signal),
        ACCEPTED: _group(events[~review], features, n, n_signal),
        REVIEWED: _group(events[review], features, n, n_signal),
    }
    reasons = {
        r: _group(events[events["reason"] == r], features, n, n_signal) for r in hybrid.REASONS
    }
    return {"groups": groups, "reasons": reasons}


def review_queues(
    events: dict[str, pd.DataFrame],
    features: Sequence[str],
    splits: tuple[str, ...] = ("val", "test"),
) -> dict:
    """`review_queue` per hybrid ("Baseline hybrid", "Tuned hybrid") and split."""
    return {
        f"{name.capitalize()} hybrid": {
            k: review_queue(ev[ev[data.SPLIT] == k].reset_index(drop=True), features)
            for k in splits
        }
        for name, ev in events.items()
    }


def _queue_rows(name: str, groups: dict, features: Sequence[str]) -> list[dict]:
    rows = []
    for key, g in groups.items():
        row = {
            name: key,
            "n": g["n"],
            "share": g["share_of_events"],
            "signal frac.": g["signal_fraction"],
            "share of signal": g["share_of_all_signal"],
            "mean p": g["mlp_p_mean"],
            "mean abs(p-0.5)": g["mlp_confidence_mean"],
            "p in band": g["mlp_in_band"],
            "accuracy": g.get("accuracy", ""),
        }
        row |= {f"median {f}": g["median_gev"][f] for f in features}
        rows.append(row)
    return rows


def render_review_queue(results: dict, features: Sequence[str]) -> str:
    """Markdown of `review_queue` results keyed by system and split (already rounded)."""
    lines = [
        "# C6 review queue of the final hybrids",
        "",
        "Saved per-event outputs of the baseline and tuned hybrids (thresholds 0.50, 0.20,",
        "0.80). Descriptive: no choice is made from these numbers. Medians in GeV;",
        "'p in band' is the share with 0.20 < p < 0.80; accuracy only for decided slices.",
    ]
    for system, splits in results.items():
        for split, res in splits.items():
            lines += ["", f"## {system}, {split}", ""]
            lines.append(markdown_rows(_queue_rows("group", res["groups"], features)).rstrip())
            lines += ["", "Reason codes:", ""]
            lines.append(markdown_rows(_queue_rows("reason", res["reasons"], features)).rstrip())
    return "\n".join(lines) + "\n"


# Bootstrap intervals of the test table -----------------------------------------------


def _resampled(y: np.ndarray, decision: np.ndarray, idx: np.ndarray) -> dict[str, np.ndarray]:
    """Table metrics on every resample at once; idx has one resample per row."""
    decided = decision != hybrid.REVIEW
    correct = decided & (decision == y)
    positive = y == 1
    accepted_tp = positive & (decision == 1)
    n_dec = decided[idx].sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return {
            "coverage": n_dec / idx.shape[1],
            "accuracy_on_decided": correct[idx].sum(axis=1) / n_dec,
            "recall_star": accepted_tp[idx].sum(axis=1) / positive[idx].sum(axis=1),
        }


def _interval(values: np.ndarray) -> list[float]:
    lo, hi = np.nanpercentile(values, [2.5, 97.5])
    return [float(lo), float(hi)]


def bootstrap_table(
    y: np.ndarray,
    decisions: dict[str, np.ndarray],
    n_boot: int,
    seed: int,
    pairs: Sequence[tuple[str, str]] = TABLE_PAIRS,
) -> dict:
    """Percentile 95% intervals of each row's coverage, accuracy on decided and Recall*,
    and of paired row differences, over events resampled with replacement.

    Every system sees the same resamples, so a difference interval that excludes 0 is a
    difference larger than event sampling noise. Models stay fixed: seed noise is not in
    these intervals (F8 measures it separately).
    """
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y), size=(n_boot, len(y)))
    boot = {name: _resampled(y, d, idx) for name, d in decisions.items()}
    rows = {}
    for name, d in decisions.items():
        point = metrics.review_scores(y, d)
        rows[name] = {
            m: {"value": point[m], "ci95": _interval(boot[name][m])} for m in TABLE_METRICS
        }
    diffs = []
    for a, b in pairs:
        for m in TABLE_METRICS:
            delta = boot[a][m] - boot[b][m]
            ci = _interval(delta)
            diffs.append(
                {
                    "a": a,
                    "b": b,
                    "metric": m,
                    "diff": rows[a][m]["value"] - rows[b][m]["value"],
                    "ci95": ci,
                    "excludes_zero": bool(ci[0] > 0 or ci[1] < 0),
                }
            )
    return {"n_events": len(y), "n_bootstrap": n_boot, "seed": seed, "rows": rows, "pairs": diffs}


def render_bootstrap(res: dict) -> str:
    """Markdown of `bootstrap_table` results (already rounded)."""

    def ci(c: list[float]) -> str:
        return f"{c[0]:.3f} to {c[1]:.3f}"

    rows = [
        {"System": name}
        | {f"{m}": f"{r[m]['value']:.3f} ({ci(r[m]['ci95'])})" for m in TABLE_METRICS}
        for name, r in res["rows"].items()
    ]
    pairs = [
        {
            "A - B": f"{p['a']} - {p['b']}",
            "metric": p["metric"],
            "diff": f"{p['diff']:+.4f}",
            "95% interval": f"{p['ci95'][0]:+.4f} to {p['ci95'][1]:+.4f}",
            "beyond noise": "yes" if p["excludes_zero"] else "no",
        }
        for p in res["pairs"]
    ]
    return "\n".join(
        [
            "# Bootstrap 95% intervals of the test table",
            "",
            f"{res['n_bootstrap']} resamples of the {res['n_events']} test events with"
            f" replacement, seed {res['seed']}; percentile intervals.",
            "Models are fixed, so seed noise (F8) is not included. Paired differences use the",
            "same resamples for both rows; 'beyond noise' means the interval excludes 0.",
            "Point values as in `table_test.md`.",
            "",
            markdown_rows(rows).rstrip(),
            "",
            "## Paired differences",
            "",
            markdown_rows(pairs).rstrip(),
            "",
        ]
    )
