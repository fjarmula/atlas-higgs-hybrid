"""E7: 30-feature MLP and hybrid, a diagnostic outside the main table.

Asks whether the four brief features cost accuracy: the same baseline MLP is trained on
all 30 DER_*/PRI_* columns and on the 4 features, then wrapped in the frozen hybrid.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from atlas_hybrid import features, hybrid, metrics
from atlas_hybrid.data import ID
from atlas_hybrid.experiments import common
from atlas_hybrid.experiments.common import ExperimentInputs, SeedRun, SeedTask
from atlas_hybrid.expert import ExpertSystem
from atlas_hybrid.tables import markdown_rows

SETS = ("4 features", "30 features")
DELTA_KEYS = ("macro_f1", "accuracy", "roc_auc", "coverage", "accuracy_on_decided", "recall_star")
TEST_NOTE = (
    "diagnostic outside the main table; test scored once at the config seed; no choice uses it"
)


def align_full(full: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Rows of `full` in the order of `events["EventId"]`; fails if an event is missing.

    The scaler and the MLP see rows by position, so a silent reorder would pair features
    with the wrong labels.
    """
    indexed = full.set_index(ID)
    if indexed.index.duplicated().any():
        raise ValueError("full frame has duplicate EventId")
    missing = ~events[ID].isin(indexed.index)
    if missing.any():
        raise ValueError(f"{int(missing.sum())} events missing from the full frame")
    return indexed.loc[events[ID]].reset_index()


def hybrid_row(y: np.ndarray, p: np.ndarray, expert: np.ndarray) -> dict:
    """Review-table scores of the hybrid decision for probabilities `p`."""
    return metrics.review_scores(y, hybrid.decide(p, expert).decision)


def _per_seed(runs: list[SeedRun], y: np.ndarray, expert: np.ndarray) -> list[dict]:
    rows = common.seed_rows(runs, y)
    return [
        {**row, **hybrid_row(y, run.p_val, expert)} for row, run in zip(rows, runs, strict=True)
    ]


def _test_row(y: np.ndarray, decision: np.ndarray) -> dict:
    return metrics.review_scores(y, decision)


def run(inputs: ExperimentInputs) -> dict:
    if inputs.full is None or inputs.test is None:
        raise ValueError("E7 needs the full-feature frame and the test split")
    cols = tuple(inputs.full_cols)
    splits = {"train": inputs.train, "val": inputs.val, "test": inputs.test}
    label = inputs.label
    y = {k: v[label].to_numpy() for k, v in splits.items()}

    full = {k: align_full(inputs.full, v) for k, v in splits.items()}
    _, x30 = features.scale_splits(full, cols)
    _, x4 = features.scale_splits(splits, inputs.features)
    x = {"30 features": x30, "4 features": x4}

    seeds = tuple(inputs.cfg.seeds)
    tasks = [
        SeedTask(
            x[name]["train"],
            y["train"],
            x[name]["val"],
            y["val"],
            inputs.baseline,
            inputs.train_cfg,
            s,
        )
        for name in SETS
        for s in seeds
    ] + [
        SeedTask(
            x[name]["train"],
            y["train"],
            x[name]["val"],
            y["val"],
            inputs.baseline,
            inputs.train_cfg,
            inputs.seed,
            extra=(("test", x[name]["test"]),),
        )
        for name in SETS
    ]
    runs = common.run_tasks(tasks, workers=inputs.cfg.workers)
    n = len(seeds)
    by_set = {name: runs[i * n : (i + 1) * n] for i, name in enumerate(SETS)}
    final = dict(zip(SETS, runs[2 * n :], strict=True))

    system = ExpertSystem.fit(inputs.train, inputs.expert)
    expert = {k: system.infer(splits[k]).decision for k in ("val", "test")}

    per_seed = {name: _per_seed(by_set[name], y["val"], expert["val"]) for name in SETS}
    summary = {
        name: metrics.seed_summary(rows, ("macro_f1", "accuracy", "roc_auc") + DELTA_KEYS[3:])
        for name, rows in per_seed.items()
    }
    deltas = {
        k: common.paired_delta(per_seed["30 features"], per_seed["4 features"], k, inputs.cfg)
        for k in DELTA_KEYS
    }

    p_test = {name: final[name].p_extra["test"] for name in SETS}
    test = {
        "MLP (4 features)": _test_row(y["test"], hybrid.mlp_class(p_test["4 features"])),
        "MLP (30 features)": _test_row(y["test"], hybrid.mlp_class(p_test["30 features"])),
        "Expert R1-R4": _test_row(y["test"], expert["test"]),
        "Hybrid (4 features)": _test_row(
            y["test"], hybrid.decide(p_test["4 features"], expert["test"]).decision
        ),
        "Hybrid (30 features)": _test_row(
            y["test"], hybrid.decide(p_test["30 features"], expert["test"]).decision
        ),
    }
    return {
        "setup": {
            "n_features": {"30 features": len(cols), "4 features": len(inputs.features)},
            "features_30": list(cols),
            "features_4": list(inputs.features),
            "seeds": list(seeds),
            "config_seed": inputs.seed,
        },
        "per_seed": per_seed,
        "summary": summary,
        "deltas": deltas,
        "test": test,
        "test_probability_scores": {
            name: metrics.probability_scores(y["test"], p_test[name]) for name in SETS
        },
        "test_note": TEST_NOTE,
    }


def render(results: dict) -> str:
    s = results["setup"]
    lines = [
        "# E7 30-feature MLP and hybrid (diagnostic)",
        "",
        f"Baseline MLP on {s['n_features']['30 features']} features vs the "
        f"{s['n_features']['4 features']} brief features, {len(s['seeds'])} seeds, validation "
        "split; frozen expert R1-R4 and hybrid thresholds. Deltas are 30 minus 4 features, "
        "paired by seed.",
        "",
        "## Validation summary (mean over seeds)",
        "",
    ]
    keys = ("macro_f1", "accuracy", "roc_auc", *DELTA_KEYS[3:])
    rows = []
    for name, summ in results["summary"].items():
        rows.append(
            {"inputs": name}
            | {k: f"{summ[k]['mean']:.4f} (std {summ[k]['std']:.4f})" for k in keys}
        )
    lines += [markdown_rows(rows), "", "## Paired deltas (30 minus 4)", ""]
    lines += [
        markdown_rows(
            [
                {
                    "metric": k,
                    "mean_delta": d["mean_delta"],
                    "ci95": f"[{d['ci95'][0]:.4f}, {d['ci95'][1]:.4f}]",
                    "in_seed_std": d["in_seed_std"],
                    "verdict": d["verdict"],
                }
                for k, d in results["deltas"].items()
            ]
        ),
        "",
        "## Test (diagnostic)",
        "",
        results["test_note"] + ".",
        "",
        markdown_rows([{"system": k, **v} for k, v in results["test"].items()]),
        "",
        markdown_rows([{"system": k, **v} for k, v in results["test_probability_scores"].items()]),
        "",
    ]
    return "\n".join(lines)
