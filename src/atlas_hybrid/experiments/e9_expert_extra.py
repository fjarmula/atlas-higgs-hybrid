"""E9: the expert and the hybrid with one extra column (C6c, D41), outside the main table.

Two readable rule variants, both R1 to R4 plus two rules fitted on train: one over
DER_pt_h, the column E8 ranks first for the MLP, and one over the lepton-MET transverse
mass, the column whose train regions are purest. R1 to R4 must fire on the same events as
before. Each variant is compared on validation with the best-labelling bounds of F10 at
the same coverage and with MLP confidence at the same number of decided events. The MLP
and hybrid with 4 + the E8 feature get one test row, scored once at the config seed.
"""

from __future__ import annotations

import pandas as pd

from atlas_hybrid import features, hybrid, metrics, rules, study, tables
from atlas_hybrid.experiments import common
from atlas_hybrid.experiments.common import ExperimentInputs, SeedTask
from atlas_hybrid.experiments.e6_rules import (
    FROZEN_NAME,
    ORACLE_BINS,
    ORACLE_BINS_3D,
    PAIR,
    check_frozen_rules,
    top_confident_accuracy,
)
from atlas_hybrid.experiments.e7_full import align_full
from atlas_hybrid.rules import UNCERTAIN, ExpertSystem

SPLITS = ("train", "val", "test")
TEST_NOTE = (
    "feature chosen by E8 on val and rules fixed from train before any val or test score; "
    "test scored once at the config seed; outside the main table (D41)"
)


def extra_columns(inputs: ExperimentInputs) -> tuple[str, ...]:
    """Columns the variants or the MLP need that the 4-feature splits do not carry."""
    used = [fs.feature for _, c in inputs.cfg.e9_variants for fs in c.facts]
    used.append(inputs.cfg.e9_feature)
    return tuple(c for c in dict.fromkeys(used) if c not in inputs.features)


def attach(frame: pd.DataFrame, full: pd.DataFrame, cols: tuple[str, ...]) -> pd.DataFrame:
    """`frame` with `cols` from the full table, matched by EventId (rows keep their order)."""
    aligned = align_full(full, frame)
    return frame.reset_index(drop=True).assign(**{c: aligned[c].to_numpy() for c in cols})


def references(
    train: pd.DataFrame,
    val: pd.DataFrame,
    label: str,
    coverage: float,
    triples: tuple[tuple[str, ...], ...],
) -> dict:
    """F10 best-labelling bounds at `coverage` (train): mass x tau pT, and each triple."""
    out = {}
    for feats, bins in ((PAIR, ORACLE_BINS), *((t, ORACLE_BINS_3D) for t in triples)):
        (r,) = study.oracle_curve(train, val, feats, label, bins, (coverage,))
        out[" x ".join(feats)] = {
            "val_coverage": r["val_coverage"],
            "val_accuracy": r["val_accuracy"],
            "cells": r["cells"],
        }
    return out


def run(inputs: ExperimentInputs) -> dict:
    if inputs.full is None or inputs.test is None:
        raise ValueError("E9 needs the full-feature frame and the test split")
    cfg = inputs.cfg
    if not cfg.e9_feature or not cfg.e9_variants:
        raise ValueError("E9 needs [experiments.e9] feature and variants")
    label = inputs.label
    cols = extra_columns(inputs)
    frames = {
        k: attach(f, inputs.full, cols)
        for k, f in zip(SPLITS, (inputs.train, inputs.val, inputs.test), strict=True)
    }
    y = {k: f[label].to_numpy() for k, f in frames.items()}

    frozen_ids = tuple(r.id for r in inputs.expert.rules)
    variants = [(FROZEN_NAME, inputs.expert), *cfg.e9_variants]
    fitted = {name: ExpertSystem.fit(frames["train"], c) for name, c in variants}
    inferred = {name: {k: s.infer(f) for k, f in frames.items()} for name, s in fitted.items()}
    for name, _ in variants[1:]:
        check_frozen_rules(inferred[FROZEN_NAME]["val"], inferred[name]["val"], frozen_ids)

    mlp_sets = {
        "4 features": tuple(inputs.features),
        f"4 + {cfg.e9_feature}": (*inputs.features, cfg.e9_feature),
    }
    tasks = []
    for feats in mlp_sets.values():
        _, x = features.scale_splits(frames, feats)
        tasks.append(
            SeedTask(
                x["train"],
                y["train"],
                x["val"],
                y["val"],
                inputs.baseline,
                inputs.train_cfg,
                inputs.seed,
                extra=(("test", x["test"]),),
            )
        )
    runs = common.run_tasks(tasks, workers=cfg.workers)
    p = {
        name: {"val": r.p_val, "test": r.p_extra["test"]}
        for name, r in zip(mlp_sets, runs, strict=True)
    }

    triples = tuple((*PAIR, c) for c in cols)
    setup, support, val, refs, hybrid_val = {}, {}, {}, {}, {}
    for name, system in fitted.items():
        inf = inferred[name]
        train_cov = float((inf["train"].decision != UNCERTAIN).mean())
        setup[name] = {
            "train_coverage": train_cov,
            "rules": [r.describe() for r in system.rules],
            "cuts": {fc.feature: list(fc.cuts) for fc in system.facts},
        }
        support[name] = (
            rules.support_table(system, frames["train"], label)
            .loc[lambda t: t["kind"] == "rule"]
            .to_dict("records")
        )
        val[name] = metrics.review_scores(y["val"], inf["val"].decision)
        decided = val[name]["decided"]
        refs[name] = {
            "oracle": references(frames["train"], frames["val"], label, train_cov, triples),
            "mlp": {m: top_confident_accuracy(p[m]["val"], y["val"], decided) for m in mlp_sets},
        }
        hyb = hybrid.decide(p["4 features"]["val"], inf["val"].decision)
        hybrid_val[name] = {**metrics.review_scores(y["val"], hyb.decision)}

    frozen = {k: inferred[FROZEN_NAME][k].decision for k in ("val", "test")}

    def mlp_rows(split: str) -> dict:
        out = {}
        for m in mlp_sets:
            pm = p[m][split]
            out[f"MLP ({m})"] = {
                **metrics.review_scores(y[split], hybrid.mlp_class(pm)),
                **metrics.probability_scores(y[split], pm),
            }
            out[f"Hybrid R1-R4 ({m})"] = metrics.review_scores(
                y[split], hybrid.decide(pm, frozen[split]).decision
            )
        return out

    test = {
        f"Expert {name}": metrics.review_scores(y["test"], inferred[name]["test"].decision)
        for name in fitted
    }
    test |= mlp_rows("test")
    return {
        "setup": {
            "seed": inputs.seed,
            "feature": cfg.e9_feature,
            "extra_columns": list(cols),
            "frozen_rules": list(frozen_ids),
            "systems": setup,
        },
        "support": support,
        "val": val,
        "references": refs,
        "hybrid_val": hybrid_val,
        "mlp_val": mlp_rows("val"),
        "test": test,
        "test_note": TEST_NOTE,
    }


def _f(v: float | None) -> str:
    return "" if v is None else f"{v:.3f}"


def _frame(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows).astype(object)


def render(results: dict) -> str:
    s = results["setup"]
    out = [
        "# E9 Expert and hybrid with one extra column (outside the main table)",
        "",
        f"Frozen expert: {', '.join(s['frozen_rules'])}. Variants add two rules over an "
        f"extra column, cuts fitted on train. MLP seed {s['seed']}; the MLP row uses 4 + "
        f"{s['feature']} (E8's top column). {results['test_note']}.",
        "",
        "## Setup",
        "",
        tables.markdown(
            _frame(
                [
                    {
                        "System": name,
                        "Train coverage": f"{v['train_coverage']:.3f}",
                        "Cuts": "; ".join(f"{k} {c}" for k, c in v["cuts"].items()),
                        "Rules": "; ".join(v["rules"]),
                    }
                    for name, v in s["systems"].items()
                ]
            )
        ),
        "## Rule support (train)",
        "",
    ]
    for name, rows in results["support"].items():
        out += [
            f"### {name}",
            "",
            tables.markdown(
                _frame(
                    [
                        {
                            "Rule": r["name"],
                            "Condition": r["condition"],
                            "Class": r["class"],
                            "n": r["n"],
                            "Purity": r["purity"],
                        }
                        for r in rows
                    ]
                )
            ),
        ]
    ref_rows = []
    for name, r in results["references"].items():
        row = {
            "System": name,
            "Coverage": _f(results["val"][name]["coverage"]),
            "Accuracy on decided": _f(results["val"][name]["accuracy_on_decided"]),
        }
        for k, o in r["oracle"].items():
            row[f"Bound {k}"] = f"{_f(o['val_accuracy'])} at {_f(o['val_coverage'])}"
        for k, a in r["mlp"].items():
            row[f"MLP ({k})"] = _f(a)
        ref_rows.append(row)
    out += [
        "## Validation",
        "",
        tables.markdown(tables.results_table(results["val"])),
        "## Equal-coverage references (validation)",
        "",
        "Bound: best labelling of train-binned cells (F10) at the system's train coverage. "
        "MLP: accuracy on the same number of its most confident events.",
        "",
        tables.markdown(_frame(ref_rows)),
        "## Hybrid with the 4-feature MLP (validation)",
        "",
        tables.markdown(tables.results_table(results["hybrid_val"])),
        "## MLP and hybrid with the extra column (validation)",
        "",
        tables.markdown(_frame([{"System": k, **v} for k, v in results["mlp_val"].items()])),
        "## Test (scored once)",
        "",
        tables.markdown(_frame([{"System": k, **v} for k, v in results["test"].items()])),
    ]
    return "\n".join(out) + "\n"
