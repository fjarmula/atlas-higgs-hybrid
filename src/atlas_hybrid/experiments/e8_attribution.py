"""E8: which of the 26 extra columns carry the 30-feature gain (C6c, outside the main table).

Inputs are prepared exactly as in E7: every DER_*/PRI_* column joined by EventId, -999 as
NaN, then the train-fitted Scaler (train median imputation, z-scoring). No missing
indicator is added, so a jet column that is undefined by construction (fewer jets than it
needs) and a failed DER_mass_MMC both become the train median; only PRI_jet_num tells the
model the value was absent. Validation only: test is never loaded.

Three views, all with the baseline MLP and paired by seed against the 4 brief features:
add-one (4 + each extra), physics groups (4 + group, and 30 minus group), and greedy
forward selection on validation macro-F1.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from atlas_hybrid import features, metrics
from atlas_hybrid.experiments import common
from atlas_hybrid.experiments.common import ExperimentInputs, SeedTask
from atlas_hybrid.experiments.e7_full import align_full
from atlas_hybrid.tables import markdown_rows

KEYS = ("macro_f1", "accuracy", "roc_auc")
DELTA_KEYS = ("macro_f1", "roc_auc")
BASE = "4 features"
FULL = "30 features"


def canonical(base: tuple[str, ...], cols: tuple[str, ...], chosen: set[str]) -> tuple[str, ...]:
    """The brief features first, then the chosen extras in column order.

    One order per set, so a set reached by two routes (add-one and forward step 1) is the
    same training run and gives the same numbers.
    """
    return base + tuple(c for c in cols if c in chosen and c not in base)


def check_groups(groups: tuple[tuple[str, tuple[str, ...]], ...], extras: tuple[str, ...]) -> None:
    """Groups must be disjoint and use only extra columns."""
    seen: set[str] = set()
    for name, members in groups:
        unknown = set(members) - set(extras)
        if unknown:
            raise ValueError(f"group {name}: not extra columns {sorted(unknown)}")
        if seen & set(members):
            raise ValueError(f"group {name} overlaps another group")
        seen |= set(members)


class _Runner:
    """Trains each (feature set, seed) once and keeps its validation scores."""

    def __init__(self, inputs: ExperimentInputs, frames: dict[str, pd.DataFrame]):
        self.inputs = inputs
        self.frames = frames
        self.y = {k: v[inputs.label].to_numpy() for k, v in frames.items()}
        self.cache: dict[tuple[tuple[str, ...], int], dict] = {}

    def rows(self, sets: list[tuple[str, ...]], seeds: tuple[int, ...]) -> list[list[dict]]:
        todo = [(s, seed) for s in dict.fromkeys(sets) for seed in seeds]
        todo = [k for k in todo if k not in self.cache]
        scaled = {s: features.scale_splits(self.frames, s)[1] for s, _ in dict.fromkeys(todo)}
        tasks = [
            SeedTask(
                scaled[s]["train"],
                self.y["train"],
                scaled[s]["val"],
                self.y["val"],
                self.inputs.baseline,
                self.inputs.train_cfg,
                seed,
            )
            for s, seed in todo
        ]
        runs = common.run_tasks(tasks, workers=self.inputs.cfg.workers)
        for key, row in zip(todo, common.seed_rows(runs, self.y["val"]), strict=True):
            self.cache[key] = row
        return [[self.cache[(s, seed)] for seed in seeds] for s in sets]


def _entry(rows: list[dict], base_rows: list[dict], cfg: common.ExperimentsConfig) -> dict:
    return {
        "summary": metrics.seed_summary(rows, KEYS),
        "deltas": {k: common.paired_delta(rows, base_rows, k, cfg) for k in DELTA_KEYS},
    }


def _mean(rows: list[dict], key: str) -> float:
    return float(np.mean([r[key] for r in rows]))


def run(inputs: ExperimentInputs) -> dict:
    if inputs.full is None:
        raise ValueError("E8 needs the full-feature frame")
    cols = tuple(inputs.full_cols)
    base = tuple(inputs.features)
    extras = tuple(c for c in cols if c not in base)
    cfg = inputs.cfg
    groups = cfg.feature_groups
    check_groups(groups, extras)
    frames = {
        k: align_full(inputs.full, v) for k, v in (("train", inputs.train), ("val", inputs.val))
    }
    runner = _Runner(inputs, frames)
    seeds = tuple(cfg.attribution_seeds)

    def cset(chosen: set[str]) -> tuple[str, ...]:
        return canonical(base, cols, chosen)

    full_set = cset(set(extras))
    add_sets = [cset({f}) for f in extras]
    group_sets = [cset(set(m)) for _, m in groups]
    drop_sets = [cset(set(extras) - set(m)) for _, m in groups]
    base_rows, full_rows, *rest = runner.rows(
        [base, full_set, *add_sets, *group_sets, *drop_sets], seeds
    )
    add_rows = rest[: len(extras)]
    group_rows = rest[len(extras) : len(extras) + len(groups)]
    drop_rows = rest[len(extras) + len(groups) :]

    missing = frames["train"][list(extras)].isna().mean()
    add_one = {
        f: {"train_missing": float(missing[f]), **_entry(r, base_rows, cfg)}
        for f, r in zip(extras, add_rows, strict=True)
    }
    group_out = {
        name: {
            "members": list(m),
            "add_to_4": _entry(g, base_rows, cfg),
            "drop_from_30": _entry(d, full_rows, cfg),
        }
        for (name, m), g, d in zip(groups, group_rows, drop_rows, strict=True)
    }

    # Greedy forward selection: at each step keep the extra with the best mean val
    # macro-F1 (AUC breaks ties). Selection on val makes the curve slightly optimistic.
    fseeds = tuple(cfg.forward_seeds)
    fbase, ffull = runner.rows([base, full_set], fseeds)
    chosen: list[str] = []
    steps = []
    for _ in range(cfg.forward_steps):
        cands = [f for f in extras if f not in chosen]
        rows = runner.rows([cset({*chosen, f}) for f in cands], fseeds)
        scored = [
            (f, _mean(r, "macro_f1"), _mean(r, "roc_auc")) for f, r in zip(cands, rows, strict=True)
        ]
        best = max(scored, key=lambda t: (t[1], t[2]))
        chosen.append(best[0])
        top = sorted(scored, key=lambda t: (-t[1], -t[2]))[:5]
        steps.append(
            {
                "added": best[0],
                "features": [*base, *chosen],
                "macro_f1": best[1],
                "roc_auc": best[2],
                "candidates": len(cands),
                "runner_up": [{"feature": f, "macro_f1": m, "roc_auc": a} for f, m, a in top[1:]],
            }
        )

    return {
        "setup": {
            "features_4": list(base),
            "extras": list(extras),
            "seeds": list(seeds),
            "forward_seeds": list(fseeds),
            "forward_steps": cfg.forward_steps,
            "groups": {name: list(m) for name, m in groups},
            "missing": "NaN -> train median (Scaler), no indicator; as E7",
            "seed_std_config": cfg.seed_std,
            "noise_factor": cfg.noise_factor,
        },
        "reference": {
            BASE: metrics.seed_summary(base_rows, KEYS),
            FULL: metrics.seed_summary(full_rows, KEYS),
            "30 minus 4": {
                k: common.paired_delta(full_rows, base_rows, k, cfg) for k in DELTA_KEYS
            },
        },
        "add_one": add_one,
        "groups": group_out,
        "forward": {
            "reference": {
                BASE: {k: _mean(fbase, k) for k in DELTA_KEYS},
                FULL: {k: _mean(ffull, k) for k in DELTA_KEYS},
            },
            "steps": steps,
        },
    }


def ranked_add_one(results: dict) -> list[tuple[str, dict]]:
    """Add-one entries, largest mean macro-F1 gain first (AUC gain breaks ties)."""
    return sorted(
        results["add_one"].items(),
        key=lambda kv: (
            -kv[1]["deltas"]["macro_f1"]["mean_delta"],
            -kv[1]["deltas"]["roc_auc"]["mean_delta"],
        ),
    )


def _delta_cells(d: dict) -> dict:
    return {
        "dF1": d["macro_f1"]["mean_delta"],
        "dF1 / seed std": d["macro_f1"]["in_seed_std"],
        "F1 verdict": d["macro_f1"]["verdict"],
        "dAUC": d["roc_auc"]["mean_delta"],
        "dAUC / seed std": d["roc_auc"]["in_seed_std"],
    }


def render(results: dict) -> str:
    s = results["setup"]
    ref = results["reference"]
    lines = [
        "# E8 Feature attribution (validation only, outside the main table)",
        "",
        f"Baseline MLP, seeds {s['seeds']}, paired by seed against the 4 brief features. "
        f"Inputs as E7: {s['missing']}. A gain is outside noise above "
        f"{s['noise_factor']} x {s['seed_std_config']} (F8); 'seed std' columns divide by "
        f"{s['seed_std_config']} for both metrics.",
        "",
        "## Reference",
        "",
        markdown_rows(
            [
                {"inputs": name}
                | {k: f"{ref[name][k]['mean']:.4f} (std {ref[name][k]['std']:.4f})" for k in KEYS}
                for name in (BASE, FULL)
            ]
        ),
        "",
        "## Add one feature to the 4 (ranked by macro-F1 gain)",
        "",
        markdown_rows(
            [
                {"feature": f, "train missing": e["train_missing"]} | _delta_cells(e["deltas"])
                for f, e in ranked_add_one(results)
            ]
        ),
        "",
        "## Physics groups",
        "",
        "`4 + group`: gain over the 4 features. `30 - group`: change when the group is "
        "removed from all 30 (negative = the others cannot replace it).",
        "",
        markdown_rows(
            [
                {"group": name, "members": ", ".join(g["members"]), "set": "4 + group"}
                | _delta_cells(g["add_to_4"]["deltas"])
                for name, g in results["groups"].items()
            ]
            + [
                {"group": name, "members": "", "set": "30 - group"}
                | _delta_cells(g["drop_from_30"]["deltas"])
                for name, g in results["groups"].items()
            ]
        ),
        "",
        f"## Greedy forward selection (seeds {s['forward_seeds']}, val macro-F1)",
        "",
    ]
    fref = results["forward"]["reference"]
    rows = [{"step": 0, "added": "(4 features)", **fref[BASE]}]
    rows += [
        {"step": i + 1, "added": st["added"], "macro_f1": st["macro_f1"], "roc_auc": st["roc_auc"]}
        for i, st in enumerate(results["forward"]["steps"])
    ]
    rows += [{"step": "all", "added": "(30 features)", **fref[FULL]}]
    lines += [markdown_rows(rows), ""]
    return "\n".join(lines)
