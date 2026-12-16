"""E16: where errors and reviews sit in feature space, and per-rule purity by split (C8, D51).

Descriptive only; no model is fitted and no choice reads it.
- Signal fraction per training decile of each input (the evidence behind D19).
- Purity of each frozen rule on train, val and test (R1 to R4 refitted on train exactly as
  in `atlas expert`; the cuts are the frozen ones).
- The saved seed-42 baseline hybrid on val and test, broken down by visible-mass interval
  (the expert's own cuts), by whether the MMC mass is missing, and by jet count. MMC and
  jet count are read only to describe events; no system uses them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from atlas_hybrid import hybrid
from atlas_hybrid.experiments.common import ExperimentInputs
from atlas_hybrid.expert import UNCERTAIN, ExpertSystem
from atlas_hybrid.tables import markdown_rows

MASS = "DER_mass_vis"
MMC = "DER_mass_MMC"
JETS = "PRI_jet_num"
N_DECILES = 10
SPLITS = ("val", "test")


def decile_fractions(train: pd.DataFrame, feature: str, label: str) -> list[dict]:
    """Signal fraction in each training decile of `feature` (quantile edges from train)."""
    x = train[feature].to_numpy(dtype=float)
    edges = np.quantile(x, np.linspace(0, 1, N_DECILES + 1))
    idx = np.clip(np.searchsorted(edges[1:-1], x, side="right"), 0, N_DECILES - 1)
    y = train[label].to_numpy()
    return [
        {
            "decile": i + 1,
            "lower": float(edges[i]),
            "upper": float(edges[i + 1]),
            "n": int((idx == i).sum()),
            "signal_fraction": float(y[idx == i].mean()),
        }
        for i in range(N_DECILES)
    ]


def rule_purity(system: ExpertSystem, frames: dict[str, pd.DataFrame], label: str) -> list[dict]:
    """Share of each rule's firing events that belong to its concluded class, per split."""
    rows = []
    fired = {k: system.infer(f).fired for k, f in frames.items()}
    for rule in system.rules:
        row = {"rule": rule.id, "class": rule.conclusion}
        for k, f in frames.items():
            mask = fired[k][rule.id].to_numpy()
            y = f[label].to_numpy()[mask]
            row[f"{k}_n"] = int(mask.sum())
            row[f"{k}_purity"] = float((y == rule.conclusion).mean()) if mask.any() else None
        rows.append(row)
    return rows


def profile(frame: pd.DataFrame, groups: pd.Series, order: list[str]) -> list[dict]:
    """Per group: size, signal fraction, MLP accuracy, expert and hybrid coverage and
    accuracy on decided, and reviewed positives (count and share of all reviewed positives)."""
    reviewed_pos = (frame["hybrid"] == hybrid.REVIEW) & (frame["label"] == 1)
    total_rp = int(reviewed_pos.sum())
    rows = []
    for g in order:
        d = frame[groups == g]
        if d.empty:
            continue
        ex = d[d["expert"] != UNCERTAIN]
        hy = d[d["hybrid"] != hybrid.REVIEW]
        rp = int(reviewed_pos[groups == g].sum())
        rows.append(
            {
                "group": g,
                "n": len(d),
                "signal_fraction": float(d["label"].mean()),
                "mlp_accuracy": float((d["mlp"] == d["label"]).mean()),
                "expert_coverage": len(ex) / len(d),
                "expert_accuracy": float((ex["expert"] == ex["label"]).mean()) if len(ex) else None,
                "hybrid_coverage": len(hy) / len(d),
                "hybrid_accuracy": float((hy["hybrid"] == hy["label"]).mean()) if len(hy) else None,
                "reviewed_positives": rp,
                "share_of_reviewed_positives": rp / total_rp if total_rp else None,
            }
        )
    return rows


def mass_names(system: ExpertSystem) -> list[str]:
    """One name per visible-mass interval, in order; an interval without a fact is "no fact"."""
    fc = next(f for f in system.facts if f.feature == MASS)
    return [lvl or "no fact" for lvl in fc.levels]


def mass_groups(frame: pd.DataFrame, system: ExpertSystem) -> pd.Series:
    """Visible-mass interval of each event under the expert's fitted cuts."""
    fc = next(f for f in system.facts if f.feature == MASS)
    names = mass_names(system)
    idx = fc.interval_index(frame[MASS].to_numpy(dtype=float))
    return pd.Series([names[i] if i >= 0 else None for i in idx], index=frame.index)


def run(inputs: ExperimentInputs) -> dict:
    if inputs.saved is None or inputs.full is None or inputs.test is None:
        raise ValueError("E16 needs saved outputs, the full columns and the test split")
    label = inputs.label
    system = ExpertSystem.fit(inputs.train, inputs.expert)
    frames = {"train": inputs.train, "val": inputs.val, "test": inputs.test}
    extra = inputs.full[["EventId", MMC, JETS]]
    ev = inputs.saved["hybrid"].merge(extra, on="EventId", how="left", validate="one_to_one")
    if ev[JETS].isna().any():
        raise ValueError("saved events missing from the full table")

    regions = {}
    for split in SPLITS:
        d = ev[ev["split"] == split].sort_values("EventId").reset_index(drop=True)
        mmc = pd.Series(np.where(d[MMC].isna(), "MMC missing", "MMC present"), index=d.index)
        jets = d[JETS].astype(int).clip(upper=2).map({0: "0 jets", 1: "1 jet", 2: ">= 2 jets"})
        regions[split] = {
            "mass": profile(d, mass_groups(d, system), mass_names(system)),
            "mmc": profile(d, mmc, ["MMC present", "MMC missing"]),
            "jets": profile(d, jets, ["0 jets", "1 jet", ">= 2 jets"]),
        }
    return {
        "setup": {
            "source": "saved per-event outputs of the baseline hybrid (seed 42)",
            "mass_cuts": list(next(f for f in system.facts if f.feature == MASS).cuts),
        },
        "deciles_train": {f: decile_fractions(inputs.train, f, label) for f in inputs.features},
        "rule_purity": rule_purity(system, frames, label),
        "regions": regions,
    }


def render(results: dict) -> str:
    lines = [
        "# E16 Regions, deciles and per-rule purity (descriptive)",
        "",
        "Decile signal fractions use the training split only. Rule purity: R1 to R4 with the "
        "frozen cuts, per split. Regions: the saved seed-42 baseline hybrid, by visible-mass "
        f"interval (cuts {results['setup']['mass_cuts']} GeV), MMC availability and jet count.",
        "",
        "## Signal fraction per training decile",
        "",
    ]
    for f, rows in results["deciles_train"].items():
        fr = [r["signal_fraction"] for r in rows]
        lines.append(f"- {f}: {min(fr):.3f} to {max(fr):.3f}; " + ", ".join(f"{v:.3f}" for v in fr))
    lines += ["", "## Rule purity by split", "", markdown_rows(results["rule_purity"])]
    for split, groups in results["regions"].items():
        for key, rows in groups.items():
            lines += [f"## {split}: by {key}", "", markdown_rows(rows)]
    return "\n".join(lines)
