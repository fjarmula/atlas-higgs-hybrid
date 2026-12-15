"""E12: the MLP class threshold swept on validation (study only; the main table keeps 0.50).

The brief fixes the class rule at p >= 0.50 and that stays in every table row. This sweep
shows what another cut would trade: macro-F1 and accuracy of the MLP, and coverage,
accuracy on decided and Recall* of the hybrid when its MLP class uses the same cut (the
band 0.20 / 0.80 stays frozen, so the grid stays inside it). Marked: 0.50, the macro-F1
and accuracy optima of the seed mean, and the prior-shift cut 1 / (1 + w) of E5 (F16).
The optima are read on validation, so their scores are optimistic; test is never loaded.
"""

from __future__ import annotations

import numpy as np

from atlas_hybrid import hybrid, metrics
from atlas_hybrid.experiments import common
from atlas_hybrid.experiments.common import ExperimentInputs, SeedTask, run_tasks
from atlas_hybrid.experiments.e5_weighting import analytic_threshold, train_pos_weight
from atlas_hybrid.expert import ExpertSystem
from atlas_hybrid.features import scale_splits
from atlas_hybrid.tables import markdown_rows

MLP_KEYS = ("macro_f1", "accuracy", "predicted_signal")
HYBRID_KEYS = ("coverage", "accuracy_on_decided", "recall_star")
KEYS = (*MLP_KEYS, *HYBRID_KEYS)
STD_KEYS = ("macro_f1", "accuracy", "recall_star")


def threshold_grid(lo: float, hi: float, step: float) -> tuple[float, ...]:
    """lo, lo + step, ..., hi, rounded so that 0.50 is on the grid exactly."""
    n = round((hi - lo) / step)
    return tuple(round(lo + i * step, 6) for i in range(n + 1))


def scores_at(y: np.ndarray, p: np.ndarray, expert: np.ndarray, t: float) -> dict:
    """MLP and hybrid scores when the MLP class is p >= t."""
    s = metrics.probability_scores(y, p, threshold=t)
    h = metrics.review_scores(y, hybrid.decide(p, expert, threshold=t).decision)
    return {
        "macro_f1": s["macro_f1"],
        "accuracy": s["accuracy"],
        "predicted_signal": float((p >= t).mean()),
        **{k: h[k] for k in HYBRID_KEYS},
    }


def curve(rows: dict[float, list[dict]]) -> list[dict]:
    """Seed mean and std of every key at each threshold."""
    out = []
    for t, per_seed in rows.items():
        s = metrics.seed_summary(per_seed, KEYS)
        row = {"threshold": t, **{k: s[k]["mean"] for k in KEYS}}
        row |= {f"{k}_std": s[k]["std"] for k in STD_KEYS}
        out.append(row)
    return out


def argmax_threshold(points: list[dict], key: str) -> float:
    """Threshold with the largest seed-mean `key`; the lowest such threshold on a tie."""
    best = max(points, key=lambda r: (r[key], -r["threshold"]))
    return best["threshold"]


def run(inputs: ExperimentInputs) -> dict:
    cfg, label = inputs.cfg, inputs.label
    _, x = scale_splits({"train": inputs.train, "val": inputs.val}, inputs.features)
    y_train, y_val = inputs.train[label].to_numpy(), inputs.val[label].to_numpy()
    tasks = [
        SeedTask(x["train"], y_train, x["val"], y_val, inputs.baseline, inputs.train_cfg, s)
        for s in cfg.seeds
    ]
    runs = run_tasks(tasks, workers=cfg.workers)
    expert = ExpertSystem.fit(inputs.train, inputs.expert).infer(inputs.val).decision
    grid = threshold_grid(*cfg.threshold_range, cfg.threshold_step)
    t_prior = analytic_threshold(train_pos_weight(y_train))

    def rows_at(t: float) -> list[dict]:
        return [{"seed": r.seed, **scores_at(y_val, r.p_val, expert, t)} for r in runs]

    points = curve({t: rows_at(t) for t in grid})
    marks = {
        "brief": metrics.THRESHOLD,
        "macro_f1_optimum": argmax_threshold(points, "macro_f1"),
        "accuracy_optimum": argmax_threshold(points, "accuracy"),
        "prior_shift": t_prior,
    }
    at = {name: rows_at(t) for name, t in marks.items()}
    brief = at["brief"]
    return {
        "setup": {
            "seeds": list(cfg.seeds),
            "n_val": len(y_val),
            "grid": [grid[0], grid[-1], cfg.threshold_step],
            "band": [hybrid.LOW, hybrid.HIGH],
            "pos_weight": train_pos_weight(y_train),
        },
        "marks": marks,
        "at_marks": {
            name: {
                "threshold": marks[name],
                **{k: v["mean"] for k, v in metrics.seed_summary(r, KEYS).items()},
            }
            for name, r in at.items()
        },
        "deltas_vs_brief": {
            name: {k: common.paired_delta(r, brief, k, cfg) for k in STD_KEYS}
            for name, r in at.items()
            if name != "brief"
        },
        "curve": points,
    }


def render(results: dict) -> str:
    s = results["setup"]
    lines = [
        "# E12 Class threshold sweep (validation only; the main table keeps 0.50)",
        "",
        f"Baseline MLP, seeds {s['seeds'][0]} to {s['seeds'][-1]}, {s['n_val']} val events. "
        f"Threshold t from {s['grid'][0]} to {s['grid'][1]} in steps of {s['grid'][2]}; the "
        f"hybrid uses p >= t as the MLP class and keeps the band {s['band'][0]} / "
        f"{s['band'][1]}. Prior-shift cut 1/(1+w), w = {s['pos_weight']} (E5). Optima are "
        "read on validation, so their scores are optimistic.",
        "",
        "## Marked thresholds, seed means",
        "",
        markdown_rows([{"mark": k, **v} for k, v in results["at_marks"].items()]),
        "",
        "## Paired deltas against t = 0.50",
        "",
    ]
    rows = [
        {
            "mark": name,
            "metric": k,
            "mean_delta": d["mean_delta"],
            "ci95": f"[{d['ci95'][0]:.4f}, {d['ci95'][1]:.4f}]",
            "verdict": d["verdict"],
        }
        for name, ds in results["deltas_vs_brief"].items()
        for k, d in ds.items()
    ]
    lines += [markdown_rows(rows), "", "## Curve, seed means", ""]
    lines += [markdown_rows(results["curve"])]
    return "\n".join(lines) + "\n"
