"""E6: MET rules added to the frozen expert, reported outside the main table (D35).

A variant may only rename unnamed intervals and add rules, so the frozen rules R1 to R4
must fire on exactly the same validation events. Each system is compared on validation
with two equal-coverage oracle references and with the baseline MLP at the same coverage.
The test split is scored once, after every choice was made on train and validation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from atlas_hybrid import hybrid, metrics, study, tables
from atlas_hybrid.experiments import common
from atlas_hybrid.experiments.common import ExperimentInputs, SeedTask
from atlas_hybrid.expert import UNCERTAIN, ExpertSystem, Inference, support_table
from atlas_hybrid.features import scale_splits

FROZEN_NAME = "R1-R4"
PAIR = ("DER_mass_vis", "PRI_tau_pt")
TRIPLE = (*PAIR, "PRI_met")
# Same granularity as the P5 oracle probe, so E6 references match F10.
ORACLE_BINS = 10
ORACLE_BINS_3D = 6
TEST_NOTE = (
    "rule variants fixed from train before any val or test score; "
    "test scored once; outside the main table (D35)"
)


def check_frozen_rules(frozen: Inference, variant: Inference, frozen_ids: tuple[str, ...]) -> None:
    """Raise unless the variant fires the frozen rules on exactly the same events.

    Renaming an unnamed interval and adding rules are allowed; anything that moves a frozen
    rule's region would make the variant more than the frozen expert plus new rules.
    """
    missing = [i for i in frozen_ids if i not in variant.fired.columns]
    if missing:
        raise ValueError(f"variant has no frozen rules {missing}")
    a = frozen.fired[list(frozen_ids)].to_numpy()
    b = variant.fired[list(frozen_ids)].to_numpy()
    changed = [i for j, i in enumerate(frozen_ids) if not np.array_equal(a[:, j], b[:, j])]
    if changed:
        raise ValueError(f"variant changes the events fired by frozen rules {changed}")


def top_confident_accuracy(p: np.ndarray, y: np.ndarray, n: int) -> float | None:
    """Accuracy of the MLP on the n events it is most sure of.

    Confidence is |p - 0.50|, ties keep row order (stable sort), so the choice is
    reproducible. This is the MLP at the same number of decided events as a system.
    """
    if n == 0:
        return None
    order = np.argsort(-np.abs(p - metrics.THRESHOLD), kind="stable")[:n]
    return float((hybrid.mlp_class(p[order]) == y[order]).mean())


def system_setup(system: ExpertSystem, inf_train: Inference) -> dict:
    """Train coverage, readable rules and the cuts of the fact columns its rules read.

    A variant may define facts it never uses (E9 shares one fact list between variants);
    listing those cuts would suggest the rules read that column.
    """
    used = {c.split(":")[0] for r in system.rules for c in r.conditions}
    return {
        "train_coverage": float((inf_train.decision != UNCERTAIN).mean()),
        "rules": [r.describe() for r in system.rules],
        "cuts": {fc.feature: list(fc.cuts) for fc in system.facts if fc.feature in used},
    }


def rule_support(system: ExpertSystem, train: pd.DataFrame, label: str) -> list[dict]:
    """Per-rule support on the training split, as records."""
    return support_table(system, train, label).loc[lambda t: t["kind"] == "rule"].to_dict("records")


def run(inputs: ExperimentInputs) -> dict:
    if inputs.test is None:
        raise ValueError("E6 scores the test split, so the registry must load it")
    frozen_ids = tuple(r.id for r in inputs.expert.rules)
    variants = [(FROZEN_NAME, inputs.expert), *inputs.cfg.expert_variants]
    label = inputs.label
    y_train = inputs.train[label].to_numpy()
    y_val = inputs.val[label].to_numpy()
    y_test = inputs.test[label].to_numpy()

    fitted = {name: ExpertSystem.fit(inputs.train, cfg) for name, cfg in variants}
    inferred = {
        name: {"train": s.infer(inputs.train), "val": s.infer(inputs.val)}
        for name, s in fitted.items()
    }
    frozen_val = inferred[FROZEN_NAME]["val"]
    for name, _ in variants[1:]:
        check_frozen_rules(frozen_val, inferred[name]["val"], frozen_ids)

    _, x = scale_splits(
        {"train": inputs.train, "val": inputs.val, "test": inputs.test}, inputs.features
    )
    (mlp_run,) = common.run_tasks(
        [
            SeedTask(
                x["train"],
                y_train,
                x["val"],
                y_val,
                inputs.baseline,
                inputs.train_cfg,
                inputs.seed,
                extra=(("test", x["test"]),),
            )
        ],
        workers=inputs.cfg.workers,
    )
    p_val, p_test = mlp_run.p_val, mlp_run.p_extra["test"]

    setup, support, val, references, hybrid_val = {}, {}, {}, {}, {}
    for name, system in fitted.items():
        inf = inferred[name]
        setup[name] = system_setup(system, inf["train"])
        train_cov = setup[name]["train_coverage"]
        support[name] = rule_support(system, inputs.train, label)
        val[name] = metrics.review_scores(y_val, inf["val"].decision)

        ref_2d, ref_3d = (
            study.oracle_curve(inputs.train, inputs.val, feats, label, bins, (train_cov,))[0]
            for feats, bins in ((PAIR, ORACLE_BINS), (TRIPLE, ORACLE_BINS_3D))
        )
        references[name] = {
            "oracle_2d": {
                "val_coverage": ref_2d["val_coverage"],
                "val_accuracy": ref_2d["val_accuracy"],
            },
            "oracle_3d": {
                "val_coverage": ref_3d["val_coverage"],
                "val_accuracy": ref_3d["val_accuracy"],
            },
            "mlp": {
                "val_coverage": val[name]["coverage"],
                "val_accuracy": top_confident_accuracy(p_val, y_val, val[name]["decided"]),
            },
        }

        hyb = hybrid.decide(p_val, inf["val"].decision)
        hybrid_val[name] = {
            **metrics.review_scores(y_val, hyb.decision),
            "reasons": hyb.reason_counts(),
        }

    test = {}
    for name, system in fitted.items():
        expert_test = system.infer(inputs.test).decision
        hyb_test = hybrid.decide(p_test, expert_test).decision
        test[name] = {
            "expert": metrics.review_scores(y_test, expert_test),
            "hybrid": metrics.review_scores(y_test, hyb_test),
        }

    return {
        "setup": {"seed": inputs.seed, "frozen_rules": list(frozen_ids), "systems": setup},
        "support": support,
        "val": val,
        "references": references,
        "hybrid_val": hybrid_val,
        "test": test,
        "test_note": TEST_NOTE,
    }


def render(results: dict) -> str:
    setup = results["setup"]
    out = [
        "# E6 MET rules as an expert variant (outside the main table)",
        "",
        f"Frozen expert: {', '.join(setup['frozen_rules'])}. Each variant keeps those rules "
        "and adds named MET rules over the same cuts, fitted on train. MLP seed "
        f"{setup['seed']}. Variants are outside the main table (D35); test is scored once.",
        "",
        "## Setup",
        "",
        tables.markdown_rows(
            [
                {
                    "System": name,
                    "Train coverage": f"{s['train_coverage']:.3f}",
                    "Rules": "; ".join(s["rules"]),
                }
                for name, s in setup["systems"].items()
            ]
        ),
        "## Rule support (train)",
        "",
    ]
    for name, rows in results["support"].items():
        out += [
            f"### {name}",
            "",
            tables.markdown_rows(
                [
                    {
                        "Rule": r["name"],
                        "Condition": r["condition"],
                        "Class": r["class"],
                        "n": r["n"],
                        "Signal": r["signal"],
                        "Background": r["background"],
                        "Purity": r["purity"],
                    }
                    for r in rows
                ]
            ),
        ]
    out += [
        "## Validation",
        "",
        tables.markdown(tables.results_table(results["val"])),
        "## Equal-coverage references (validation)",
        "",
        tables.markdown_rows(
            [
                {
                    "System": name,
                    "Oracle 2D coverage": _f(r["oracle_2d"]["val_coverage"]),
                    "Oracle 2D accuracy": _f(r["oracle_2d"]["val_accuracy"]),
                    "Oracle 3D coverage": _f(r["oracle_3d"]["val_coverage"]),
                    "Oracle 3D accuracy": _f(r["oracle_3d"]["val_accuracy"]),
                    "MLP coverage": _f(r["mlp"]["val_coverage"]),
                    "MLP accuracy": _f(r["mlp"]["val_accuracy"]),
                }
                for name, r in results["references"].items()
            ]
        ),
        "## Hybrid (validation)",
        "",
        tables.markdown(tables.results_table(results["hybrid_val"])),
        "## Test (scored once)",
        "",
        tables.markdown(
            tables.results_table(
                {
                    f"{name} {kind}": scores
                    for name, kinds in results["test"].items()
                    for kind, scores in kinds.items()
                }
            )
        ),
    ]
    return "\n".join(out) + "\n"


def _f(v: float | None) -> str:
    return "" if v is None else f"{v:.3f}"
