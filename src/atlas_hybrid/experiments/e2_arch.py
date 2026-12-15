"""E2 architecture grid: does capacity matter on the 4 features? Validation only."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from atlas_hybrid import features, metrics, mlp
from atlas_hybrid.experiments import common
from atlas_hybrid.experiments.common import ExperimentInputs, ExperimentsConfig
from atlas_hybrid.tables import markdown_rows

METRICS = ("macro_f1", "accuracy", "roc_auc")


@dataclass(frozen=True)
class GridConfig:
    name: str
    kind: str  # "plain" or "residual"
    depth: int
    width: int
    model_cfg: mlp.MLPConfig
    build: mlp.Builder


def grid_configs(baseline: mlp.MLPConfig, cfg: ExperimentsConfig) -> list[GridConfig]:
    """Plain grid first, then the residual LayerNorm models; every other field is the baseline's."""
    out = [
        GridConfig(
            f"plain {d}x{w}", "plain", d, w, replace(baseline, hidden=(w,) * d), mlp.build_mlp
        )
        for d in cfg.arch_depths
        for w in cfg.arch_widths
    ]
    out += [
        GridConfig(
            f"residual {d}x{w}",
            "residual",
            d,
            w,
            replace(baseline, hidden=(w,) * d),
            mlp.build_residual_mlp,
        )
        for d in cfg.residual_depths
        for w in cfg.residual_widths
    ]
    return out


def baseline_name(grid: list[GridConfig], baseline: mlp.MLPConfig) -> str:
    """The plain config whose hidden layers equal the baseline's; the reference for deltas."""
    for g in grid:
        if g.kind == "plain" and g.model_cfg.hidden == baseline.hidden:
            return g.name
    raise ValueError(f"baseline hidden {baseline.hidden} is not in the plain grid")


def select_best(rows: list[dict]) -> dict:
    """Highest mean val macro-F1; ties go to fewer parameters, then to the name."""
    return min(rows, key=lambda r: (-r["macro_f1"]["mean"], r["n_parameters"], r["name"]))


def _range(rows: list[dict], key: str) -> dict:
    v = [r[key]["mean"] for r in rows]
    return {"min": min(v), "max": max(v), "range": max(v) - min(v)}


def run(inputs: ExperimentInputs) -> dict:
    cfg = inputs.cfg
    grid = grid_configs(inputs.baseline, cfg)
    ref = baseline_name(grid, inputs.baseline)
    _, scaled = features.scale_splits({"train": inputs.train, "val": inputs.val}, inputs.features)
    y_train = inputs.train[inputs.label].to_numpy()
    y_val = inputs.val[inputs.label].to_numpy()
    tasks = [
        common.SeedTask(
            scaled["train"],
            y_train,
            scaled["val"],
            y_val,
            g.model_cfg,
            inputs.train_cfg,
            s,
            build=g.build,
        )
        for g in grid
        for s in cfg.arch_seeds
    ]
    runs = common.run_tasks(tasks, workers=cfg.workers)
    n = len(cfg.arch_seeds)
    per_seed = {
        g.name: common.seed_rows(runs[i * n : (i + 1) * n], y_val) for i, g in enumerate(grid)
    }
    rows = []
    for i, g in enumerate(grid):
        r = per_seed[g.name]
        rows.append(
            {
                "name": g.name,
                "kind": g.kind,
                "depth": g.depth,
                "width": g.width,
                "n_parameters": runs[i * n].n_parameters,
                "best_epoch": float(np.mean([x["best_epoch"] for x in r])),
                **metrics.seed_summary(r, METRICS),
                "vs_baseline": {
                    k: common.paired_delta(r, per_seed[ref], k, cfg)
                    for k in ("macro_f1", "roc_auc")
                },
            }
        )
    best = select_best(rows)
    return {
        "baseline_config": ref,
        "seeds": list(cfg.arch_seeds),
        "n_configs": len(grid),
        "configs": rows,
        "best_on_val": {
            "name": best["name"],
            "n_parameters": best["n_parameters"],
            "macro_f1": best["macro_f1"]["mean"],
            "vs_baseline": best["vs_baseline"],
        },
        "range_macro_f1": _range(rows, "macro_f1"),
        "range_roc_auc": _range(rows, "roc_auc"),
    }


def render(results: dict) -> str:
    rows = sorted(results["configs"], key=lambda r: (-r["macro_f1"]["mean"], r["name"]))
    table = markdown_rows(
        [
            {
                "config": r["name"],
                "params": r["n_parameters"],
                "best epoch": r["best_epoch"],
                "macro-F1": r["macro_f1"]["mean"],
                "std": r["macro_f1"]["std"],
                "accuracy": r["accuracy"]["mean"],
                "AUC": r["roc_auc"]["mean"],
                "AUC std": r["roc_auc"]["std"],
                "dF1 vs base": r["vs_baseline"]["macro_f1"]["mean_delta"],
                "F1 verdict": r["vs_baseline"]["macro_f1"]["verdict"],
                "dAUC vs base": r["vs_baseline"]["roc_auc"]["mean_delta"],
                "AUC verdict": r["vs_baseline"]["roc_auc"]["verdict"],
            }
            for r in rows
        ]
    )
    plain = [r for r in results["configs"] if r["kind"] == "plain"]
    depths = sorted({r["depth"] for r in plain})
    widths = sorted({r["width"] for r in plain})
    cell = {(r["depth"], r["width"]): r["macro_f1"]["mean"] for r in plain}
    pivot = markdown_rows(
        [{"depth": d, **{f"w={w}": cell.get((d, w), "") for w in widths}} for d in depths]
    )
    b = results["best_on_val"]
    f1, auc = b["vs_baseline"]["macro_f1"], b["vs_baseline"]["roc_auc"]
    rf, ra = results["range_macro_f1"], results["range_roc_auc"]
    return "\n".join(
        [
            "# E2 Architecture grid",
            "",
            f"Validation only, {len(results['seeds'])} seeds per config, {results['n_configs']} "
            f"configs, 4 features scaled on train. Deltas are paired by seed against "
            f"`{results['baseline_config']}`.",
            "",
            table,
            "",
            "Mean val macro-F1, plain grid (rows depth, columns width):",
            "",
            pivot,
            "",
            f"Best on val: `{b['name']}` ({b['n_parameters']} parameters), macro-F1 "
            f"{b['macro_f1']}, delta vs baseline {f1['mean_delta']} ({f1['verdict']}), "
            f"AUC delta {auc['mean_delta']} ({auc['verdict']}). It is the maximum of "
            f"{results['n_configs']} configs selected on val, so its delta is optimistic.",
            "",
            f"Range over configs of mean macro-F1: {rf['range']} ({rf['min']} to {rf['max']}). "
            f"Range of mean AUC: {ra['range']} ({ra['min']} to {ra['max']}).",
            "",
        ]
    )
