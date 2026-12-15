"""E4 derived inputs: do log and ratio transforms of the 4 brief features help the MLP?

D33: a study row only. A variant is promoted only if its 10-seed mean macro-F1 gain over
the raw inputs is outside the seed noise. Only the 4 brief features are used; every
scaler is fitted on train.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from atlas_hybrid import features as feat
from atlas_hybrid import hybrid, metrics
from atlas_hybrid.experiments.common import (
    ExperimentInputs,
    SeedTask,
    paired_delta,
    run_tasks,
    seed_rows,
)
from atlas_hybrid.expert import ExpertSystem
from atlas_hybrid.tables import markdown_rows

TAU, LEP, MET, MASS = "PRI_tau_pt", "PRI_lep_pt", "PRI_met", "DER_mass_vis"
BRIEF = (TAU, LEP, MET, MASS)
LOG1P = tuple(f"log1p_{f}" for f in BRIEF)
EXTRA = ("log_tau_lep_ratio", "log1p_pt_sum")
RAW = "raw"
TEST_NOTE = (
    "test scored once for the val-selected variant and the raw baseline at the config seed; "
    "no choice uses it"
)


def derived_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Copy of `frame` plus log1p of each brief feature, a log pT ratio and a log1p pT sum.

    NaN propagates, so the scaler imputes the train median in the derived column too.
    """
    out = frame.copy()
    for f in BRIEF:
        out[f"log1p_{f}"] = np.log1p(frame[f])
    out["log_tau_lep_ratio"] = np.log(frame[TAU] / frame[LEP])
    out["log1p_pt_sum"] = np.log1p(frame[TAU] + frame[LEP])
    return out


def variant_columns(features: tuple[str, ...]) -> dict[str, tuple[str, ...]]:
    """Input columns per variant; "raw" is the baseline input set."""
    return {
        RAW: tuple(features),
        "log1p": LOG1P,
        "log1p+ratio+sum": LOG1P + EXTRA,
        "raw+log1p+ratio+sum": BRIEF + LOG1P + EXTRA,
    }


def select_variant(rows: list[dict]) -> str:
    """Name of the non-raw variant with the highest mean val macro-F1."""
    cand = [r for r in rows if r["variant"] != RAW]
    return max(cand, key=lambda r: r["val"]["macro_f1"]["mean"])["variant"]


def run(inputs: ExperimentInputs) -> dict:
    cfg = inputs.cfg
    if inputs.test is None:
        raise ValueError("E4 scores the approved test row; the test split is missing")
    frames = {
        "train": derived_frame(inputs.train),
        "val": derived_frame(inputs.val),
        "test": derived_frame(inputs.test),
    }
    columns = variant_columns(inputs.features)
    y_train = inputs.train[inputs.label].to_numpy()
    y_val = inputs.val[inputs.label].to_numpy()
    y_test = inputs.test[inputs.label].to_numpy()

    # The config seed also gets a run for test predictions, even if it is not a study seed.
    seeds = tuple(cfg.seeds) + (() if inputs.seed in cfg.seeds else (inputs.seed,))
    keys = [(v, s) for v in columns for s in seeds]
    scaled = {v: feat.scale_splits(frames, cols)[1] for v, cols in columns.items()}
    tasks = [
        SeedTask(
            scaled[v]["train"],
            y_train,
            scaled[v]["val"],
            y_val,
            inputs.baseline,
            inputs.train_cfg,
            s,
            extra=(("test", scaled[v]["test"]),) if s == inputs.seed else (),
        )
        for v, s in keys
    ]
    runs = dict(zip(keys, run_tasks(tasks, workers=cfg.workers), strict=True))

    # Validation statistics use cfg.seeds only; an extra config-seed run feeds the test row.
    per = {v: seed_rows([runs[(v, s)] for s in cfg.seeds], y_val) for v in columns}
    variants = []
    for v, cols in columns.items():
        row = {
            "variant": v,
            "columns": list(cols),
            "n_inputs": len(cols),
            "val": metrics.seed_summary(per[v]),
            "predicted_signal": float(np.mean([r["predicted_signal"] for r in per[v]])),
        }
        if v != RAW:
            for key in ("macro_f1", "roc_auc"):
                row[f"delta_{key}"] = paired_delta(per[v], per[RAW], key, cfg)
        variants.append(row)

    chosen = select_variant(variants)
    sel_row = next(r for r in variants if r["variant"] == chosen)
    d = sel_row["delta_macro_f1"]
    selected = {
        "variant": chosen,
        "val_macro_f1_mean": sel_row["val"]["macro_f1"]["mean"],
        "delta_macro_f1": d["mean_delta"],
        "verdict": d["verdict"],
        "promote": d["verdict"] == "outside noise" and d["mean_delta"] > 0,
    }

    expert_test = ExpertSystem.fit(inputs.train, inputs.expert).infer(inputs.test).decision
    test_rows = []
    for v in (RAW, chosen):
        p = runs[(v, inputs.seed)].p_extra["test"]
        test_rows.append(
            {
                "variant": v,
                "seed": inputs.seed,
                "probability": metrics.probability_scores(y_test, p),
                "hybrid": metrics.review_scores(y_test, hybrid.decide(p, expert_test).decision),
            }
        )

    return {
        "setup": {
            "features": list(inputs.features),
            "seeds": list(cfg.seeds),
            "config_seed": inputs.seed,
            "seed_std": cfg.seed_std,
            "noise_factor": cfg.noise_factor,
            "baseline_hidden": list(inputs.baseline.hidden),
            "n_train": len(inputs.train),
            "n_val": len(inputs.val),
        },
        "variants": variants,
        "selected": selected,
        "test": {"test_note": TEST_NOTE, "rows": test_rows},
    }


def render(results: dict) -> str:
    s = results["setup"]
    lines = [
        "# E4 Derived inputs from the 4 brief features",
        "",
        f"Baseline MLP {s['baseline_hidden']}, {len(s['seeds'])} seeds, inputs scaled on train "
        f"({s['n_train']} events); validation {s['n_val']} events. A gain counts only above "
        f"{s['noise_factor']} x {s['seed_std']} (seed std).",
        "",
        "## Validation, mean over seeds",
        "",
    ]
    rows = []
    for v in results["variants"]:
        dm, da = v.get("delta_macro_f1"), v.get("delta_roc_auc")
        rows.append(
            {
                "variant": v["variant"],
                "inputs": v["n_inputs"],
                "macro_f1": v["val"]["macro_f1"]["mean"],
                "std": v["val"]["macro_f1"]["std"],
                "roc_auc": v["val"]["roc_auc"]["mean"],
                "predicted_signal": v["predicted_signal"],
                "d_macro_f1": dm["mean_delta"] if dm else "",
                "in_seed_std": dm["in_seed_std"] if dm else "",
                "verdict": dm["verdict"] if dm else "",
                "d_roc_auc": da["mean_delta"] if da else "",
                "verdict_auc": da["verdict"] if da else "",
            }
        )
    lines += [markdown_rows(rows), "## Selected on validation", ""]
    sel = results["selected"]
    lines += [
        f"Variant {sel['variant']}: val macro-F1 {sel['val_macro_f1_mean']}, delta vs raw "
        f"{sel['delta_macro_f1']} ({sel['verdict']}), promote: {sel['promote']}.",
        "",
        "## Test",
        "",
        results["test"]["test_note"] + ".",
        "",
    ]
    t_rows = []
    for r in results["test"]["rows"]:
        t_rows.append(
            {
                "variant": r["variant"],
                "seed": r["seed"],
                **{f"mlp_{k}": v for k, v in r["probability"].items()},
                **{f"hybrid_{k}": v for k, v in r["hybrid"].items() if k != "n"},
            }
        )
    lines.append(markdown_rows(t_rows))
    return "\n".join(lines)
