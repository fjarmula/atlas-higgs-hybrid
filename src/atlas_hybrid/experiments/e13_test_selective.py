"""E13: the E1 comparison on the saved test outputs (hybrid vs MLP confidence, C8, D51).

E1 measured, on validation over ten seeds, that the hybrid decides fewer events right than
the MLP's own confidence at equal coverage. This stage repeats the comparison on the test
split with the seed-42 models of the main table, from their saved per-event outputs: the
hybrid is recomputed from p and the expert code at each band, nothing is refitted, and no
choice reads the result. The main table is unchanged.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from atlas_hybrid import hybrid, metrics
from atlas_hybrid.experiments.common import ExperimentInputs
from atlas_hybrid.experiments.e1_band import FROZEN_HALFWIDTH, N_BOOT, band_row, paired_bootstrap
from atlas_hybrid.tables import markdown_rows

RUNS = (("baseline", "hybrid"), ("tuned", "tuned_hybrid"))
SPLITS = ("val", "test")


def aurc(y: np.ndarray, p: np.ndarray) -> float:
    """Area under the risk-coverage curve of the MLP ranked by |p - 0.5| (lower is better):
    the mean, over n = 1..N, of the error rate on the n most confident events."""
    order = np.argsort(-np.abs(p - metrics.THRESHOLD), kind="stable")
    err = (hybrid.mlp_class(p[order]) != y[order]).astype(float)
    return float((np.cumsum(err) / np.arange(1, len(y) + 1)).mean())


def true_positives(y: np.ndarray, p: np.ndarray, expert: np.ndarray, h: float) -> dict:
    """Accepted true positives of the hybrid and of the MLP at the same number decided."""
    decision = hybrid.decide(p, expert, low=0.5 - h, high=0.5 + h).decision
    n = int((decision != hybrid.REVIEW).sum())
    top = np.argsort(-np.abs(p - metrics.THRESHOLD), kind="stable")[:n]
    return {
        "hybrid": int(((decision == 1) & (y == 1)).sum()),
        "mlp": int(((hybrid.mlp_class(p[top]) == 1) & (y[top] == 1)).sum()),
    }


def selective_gap(frame: pd.DataFrame, bands: tuple[float, ...], n_boot: int, seed: int) -> dict:
    """Band sweep, paired bootstrap at the frozen band, AURC and true-positive counts."""
    y = frame["label"].to_numpy()
    p = frame["p"].to_numpy(dtype=float)
    expert = frame["expert"].to_numpy()
    frozen = hybrid.decide(p, expert).decision
    saved = frame["hybrid"].to_numpy()
    # The saved column must be what the policy gives; otherwise the rescoring is not the table.
    if not np.array_equal(frozen, saved):
        raise ValueError("recomputed hybrid differs from the saved hybrid column")
    sweep = [band_row(y, p, expert, h) for h in bands]
    rng = np.random.default_rng(seed)
    return {
        "n": len(y),
        "per_band": sweep,
        "negative_bands": int(sum(r["delta_accuracy"] < 0 for r in sweep)),
        "frozen_bootstrap": paired_bootstrap(y, p, expert, FROZEN_HALFWIDTH, n_boot, rng),
        "true_positives": true_positives(y, p, expert, FROZEN_HALFWIDTH),
        "aurc_mlp": aurc(y, p),
    }


def run(inputs: ExperimentInputs) -> dict:
    if inputs.saved is None:
        raise ValueError("E13 needs the saved per-event outputs (registry needs_saved)")
    bands = tuple(inputs.cfg.band_halfwidths)
    out = {}
    for name, key in RUNS:
        events = inputs.saved[key]
        out[name] = {
            split: selective_gap(
                events[events["split"] == split].sort_values("EventId"), bands, N_BOOT, inputs.seed
            )
            for split in SPLITS
        }
    return {
        "setup": {
            "source": "saved per-event outputs of the main-table models (seed 42)",
            "bands": list(bands),
            "frozen_halfwidth": FROZEN_HALFWIDTH,
            "n_bootstrap": N_BOOT,
            "bootstrap_seed": inputs.seed,
        },
        "runs": out,
    }


def render(results: dict) -> str:
    s = results["setup"]
    lines = [
        "# E13 Hybrid vs MLP confidence at equal coverage, saved outputs (val and test)",
        "",
        "Seed-42 models of the main table, rescored from their saved per-event outputs; the "
        "hybrid is recomputed from p and the expert code at each band (h = 0.30 reproduces the "
        "saved column, checked). MLP reference: the same number of events by largest "
        f"|p - 0.5|. Paired bootstrap at the frozen band, {s['n_bootstrap']} resamples, seed "
        f"{s['bootstrap_seed']}. Nothing is refitted; the main table is unchanged.",
        "",
        "## Frozen band (0.20 / 0.80)",
        "",
    ]
    rows = []
    for name, splits in results["runs"].items():
        for split, r in splits.items():
            b = r["frozen_bootstrap"]
            row = next(
                x for x in r["per_band"] if abs(x["halfwidth"] - s["frozen_halfwidth"]) < 1e-9
            )
            rows.append(
                {
                    "hybrid": name,
                    "split": split,
                    "coverage": row["coverage"],
                    "hybrid acc": row["accuracy"],
                    "MLP acc": row["mlp_accuracy"],
                    "diff": b["observed_diff"],
                    "ci95": f"[{b['ci95'][0]:.4f}, {b['ci95'][1]:.4f}]",
                    "bands with diff < 0": f"{r['negative_bands']} of {len(r['per_band'])}",
                    "TP hybrid": r["true_positives"]["hybrid"],
                    "TP MLP": r["true_positives"]["mlp"],
                    "AURC MLP": r["aurc_mlp"],
                }
            )
    lines += [markdown_rows(rows), "## Band sweep, baseline hybrid", ""]
    for split, r in results["runs"]["baseline"].items():
        lines += [f"### {split}", ""]
        lines.append(
            markdown_rows(
                [
                    {
                        "band": r_["halfwidth"],
                        "coverage": r_["coverage"],
                        "hybrid acc": r_["accuracy"],
                        "MLP acc": r_["mlp_accuracy"],
                        "delta acc": r_["delta_accuracy"],
                        "hybrid recall*": r_["recall_star"],
                        "MLP recall*": r_["mlp_recall_star"],
                    }
                    for r_ in r["per_band"]
                ]
            )
        )
    return "\n".join(lines)
