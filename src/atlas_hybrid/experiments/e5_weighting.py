"""E5 class weighting: positive-class loss weight #bg/#sig against the unweighted baseline (D34).

Study row only: the main table keeps the unweighted loss (D17). Weighting by w shifts the
logit by about log w, so the unweighted model at t = 1 / (1 + w) is the no-training
counterpart; it is a prior-shift check with an analytic threshold, not tuned on val.
"""

from __future__ import annotations

import numpy as np

from atlas_hybrid import hybrid, metrics
from atlas_hybrid.experiments import common
from atlas_hybrid.experiments.common import ExperimentInputs, SeedRun
from atlas_hybrid.expert import ExpertSystem
from atlas_hybrid.features import scale_splits
from atlas_hybrid.tables import markdown_rows

HYBRID_KEYS = ("coverage", "accuracy_on_decided", "recall_star")
SCORE_KEYS = ("macro_f1", "accuracy", "roc_auc")
TEST_NOTE = "test scored once at the config seed for the approved D34 study row; no choice uses it"


def train_pos_weight(y: np.ndarray) -> float:
    """#background / #signal, the weight that balances the two classes in the loss."""
    y = np.asarray(y)
    n_pos = int((y == 1).sum())
    if n_pos == 0:
        raise ValueError("no signal events to weight against")
    return float((y == 0).sum() / n_pos)


def analytic_threshold(pos_weight: float) -> float:
    """p >= t on an unweighted model mimics p >= 0.5 on a model weighted by `pos_weight`."""
    return 1.0 / (1.0 + pos_weight)


def hybrid_row(y: np.ndarray, p: np.ndarray, expert: np.ndarray) -> dict:
    """Review-table scores of the hybrid at the frozen thresholds."""
    s = metrics.review_scores(y, hybrid.decide(p, expert).decision)
    return {k: s[k] for k in (*HYBRID_KEYS, "reviews")}


def scored_rows(runs: list[SeedRun], y: np.ndarray, expert: np.ndarray) -> list[dict]:
    """Per-seed val scores at 0.50 plus the hybrid scores, one flat row per seed."""
    rows = common.seed_rows(runs, y)
    return [{**row, **hybrid_row(y, r.p_val, expert)} for row, r in zip(rows, runs, strict=True)]


def threshold_rows(runs: list[SeedRun], y: np.ndarray, t: float) -> list[dict]:
    """Per-seed val macro-F1 and accuracy of the same probabilities at threshold `t`."""
    out = []
    for r in runs:
        s = metrics.probability_scores(y, r.p_val, threshold=t)
        out.append(
            {
                "seed": r.seed,
                "macro_f1": s["macro_f1"],
                "accuracy": s["accuracy"],
                "predicted_signal": float((r.p_val >= t).mean()),
            }
        )
    return out


def _test_row(run: SeedRun, y: np.ndarray, expert: np.ndarray) -> dict:
    p = run.p_extra["test"]
    return {
        **metrics.probability_scores(y, p),
        "hybrid": hybrid_row(y, p, expert),
    }


def run(inputs: ExperimentInputs) -> dict:
    cfg, label = inputs.cfg, inputs.label
    frames = {"train": inputs.train, "val": inputs.val}
    if inputs.test is not None:
        frames["test"] = inputs.test
    _, x = scale_splits(frames, inputs.features)
    y_train, y_val = inputs.train[label].to_numpy(), inputs.val[label].to_numpy()
    w = train_pos_weight(y_train)
    t = analytic_threshold(w)

    extra = (("test", x["test"]),) if "test" in x else ()
    seeds = (*cfg.seeds, inputs.seed)
    tasks = [
        common.SeedTask(
            x["train"],
            y_train,
            x["val"],
            y_val,
            inputs.baseline,
            inputs.train_cfg,
            s,
            pos_weight=pw,
            extra=extra if s == inputs.seed else (),
        )
        for pw in (None, w)
        for s in seeds
    ]
    runs = common.run_tasks(tasks, workers=cfg.workers)
    n = len(seeds)
    plain_all, weighted_all = runs[:n], runs[n:]
    # The config seed is the last of each block; it is scored for the test row only and
    # is excluded from every validation seed statistic below.
    plain, weighted = plain_all[:-1], weighted_all[:-1]

    system = ExpertSystem.fit(inputs.train, inputs.expert)
    expert_val = system.infer(inputs.val).decision
    rows_u = scored_rows(plain, y_val, expert_val)
    rows_w = scored_rows(weighted, y_val, expert_val)
    rows_t = threshold_rows(plain, y_val, t)

    def d(a: list[dict], b: list[dict], key: str) -> dict:
        return common.paired_delta(a, b, key, cfg)

    deltas = {
        "weighted_minus_unweighted": {k: d(rows_w, rows_u, k) for k in (*SCORE_KEYS, *HYBRID_KEYS)},
        "unweighted_at_t_minus_unweighted": {"macro_f1": d(rows_t, rows_u, "macro_f1")},
        "weighted_minus_unweighted_at_t": {"macro_f1": d(rows_w, rows_t, "macro_f1")},
    }

    test = None
    if inputs.test is not None:
        y_test = inputs.test[label].to_numpy()
        expert_test = system.infer(inputs.test).decision
        test = {
            "seed": inputs.seed,
            "unweighted": _test_row(plain_all[-1], y_test, expert_test),
            "weighted": _test_row(weighted_all[-1], y_test, expert_test),
            "test_note": TEST_NOTE,
        }

    return {
        "setup": {
            "pos_weight": w,
            "analytic_threshold": t,
            "n_train": len(y_train),
            "n_seeds": len(plain),
        },
        "per_seed": {"unweighted": rows_u, "weighted": rows_w, "unweighted_at_t": rows_t},
        "summary": {
            "unweighted": metrics.seed_summary(rows_u, (*SCORE_KEYS, *HYBRID_KEYS)),
            "weighted": metrics.seed_summary(rows_w, (*SCORE_KEYS, *HYBRID_KEYS)),
            "unweighted_at_t": metrics.seed_summary(rows_t, ("macro_f1", "accuracy")),
        },
        "deltas": deltas,
        "test": test,
    }


def _fmt_summary(s: dict, keys: tuple[str, ...]) -> dict:
    return {k: f"{s[k]['mean']:.4f} +- {s[k]['std']:.4f}" for k in keys if k in s}


def render(results: dict) -> str:
    setup = results["setup"]
    lines = [
        "# E5 Class weighting",
        "",
        f"Positive-class loss weight w = #bg/#sig = {setup['pos_weight']} on train, "
        f"{setup['n_seeds']} seeds, baseline config. Unweighted at t = 1/(1+w) = "
        f"{setup['analytic_threshold']} is the prior-shift check (not tuned). Study row "
        "only (D34): the main table keeps the unweighted loss.",
        "",
        "## Validation, mean +- std over seeds",
        "",
    ]
    rows = []
    for name, s in results["summary"].items():
        rows.append({"model": name, **_fmt_summary(s, (*SCORE_KEYS, *HYBRID_KEYS))})
    lines += [markdown_rows(rows), "", "## Paired deltas on validation", ""]
    drows = []
    for group, ms in results["deltas"].items():
        for k, v in ms.items():
            drows.append(
                {
                    "comparison": group,
                    "metric": k,
                    "mean_delta": v["mean_delta"],
                    "ci95": f"[{v['ci95'][0]:.4f}, {v['ci95'][1]:.4f}]",
                    "in_seed_std": v["in_seed_std"],
                    "verdict": v["verdict"],
                }
            )
    lines += [markdown_rows(drows)]
    test = results["test"]
    if test is not None:
        trows = []
        for name in ("unweighted", "weighted"):
            r = test[name]
            trows.append(
                {
                    "model": name,
                    "macro_f1": r["macro_f1"],
                    "accuracy": r["accuracy"],
                    "roc_auc": r["roc_auc"],
                    **{f"hybrid_{k}": r["hybrid"][k] for k in (*HYBRID_KEYS, "reviews")},
                }
            )
        lines += [
            "",
            f"## Test (seed {test['seed']})",
            "",
            test["test_note"],
            "",
            markdown_rows(trows),
        ]
    return "\n".join(lines) + "\n"
