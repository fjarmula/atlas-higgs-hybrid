"""E1: hybrid against the MLP's own confidence at equal coverage, and a band sweep.

The question is whether the expert adds anything beyond what the MLP's confidence already
gives. Fair reference: the MLP alone deciding the same number of events, chosen by largest
|p - 0.5|. Validation only; the frozen band (0.20, 0.80) is marked, never changed.
"""

from __future__ import annotations

import numpy as np

from atlas_hybrid import hybrid, metrics
from atlas_hybrid.experiments.common import (
    ExperimentInputs,
    ExperimentsConfig,
    SeedTask,
    run_tasks,
    verdict,
)
from atlas_hybrid.expert import UNCERTAIN, ExpertSystem
from atlas_hybrid.features import scale_splits
from atlas_hybrid.tables import markdown_rows

FROZEN_HALFWIDTH = 0.30
N_BOOT = 1000


def mlp_selective(y: np.ndarray, p: np.ndarray, n: int) -> dict:
    """The MLP alone on its `n` most confident events (stable sort, as study.selective_curve):
    accuracy on those and recall* (accepted true positives / all positives)."""
    n = max(1, min(int(n), len(y)))
    top = np.argsort(-np.abs(p - metrics.THRESHOLD), kind="stable")[:n]
    pred = hybrid.mlp_class(p[top])
    n_pos = int((y == 1).sum())
    return {
        "accuracy": float((pred == y[top]).mean()),
        "recall_star": float(((pred == 1) & (y[top] == 1)).sum() / n_pos) if n_pos else None,
    }


def _decide(p: np.ndarray, expert: np.ndarray, h: float) -> hybrid.HybridOutput:
    return hybrid.decide(p, expert, low=0.5 - h, high=0.5 + h)


def band_row(y: np.ndarray, p: np.ndarray, expert: np.ndarray, h: float) -> dict:
    """Hybrid at band 0.5 -/+ h against the MLP at the same number of decided events."""
    out = _decide(p, expert, h)
    s = metrics.review_scores(y, out.decision)
    ref = mlp_selective(y, p, s["decided"])
    return {
        "halfwidth": h,
        "coverage": s["coverage"],
        "accuracy": s["accuracy_on_decided"],
        "recall_star": s["recall_star"],
        "reviews": s["reviews"],
        "mlp_accuracy": ref["accuracy"],
        "mlp_recall_star": ref["recall_star"],
        "delta_accuracy": s["accuracy_on_decided"] - ref["accuracy"],
        "delta_recall_star": s["recall_star"] - ref["recall_star"],
    }


def expert_row(y: np.ndarray, p: np.ndarray, expert: np.ndarray) -> dict:
    """Expert alone against the MLP at the expert's coverage."""
    s = metrics.review_scores(y, expert, uncertain=UNCERTAIN)
    ref = mlp_selective(y, p, s["decided"])
    return {
        "coverage": s["coverage"],
        "accuracy": s["accuracy_on_decided"],
        "recall_star": s["recall_star"],
        "mlp_accuracy": ref["accuracy"],
        "mlp_recall_star": ref["recall_star"],
        "delta_accuracy": s["accuracy_on_decided"] - ref["accuracy"],
        "delta_recall_star": s["recall_star"] - ref["recall_star"],
    }


def paired_bootstrap(
    y: np.ndarray,
    p: np.ndarray,
    expert: np.ndarray,
    h: float,
    n_boot: int,
    rng: np.random.Generator,
) -> dict:
    """Resample events; in each resample recompute the hybrid accuracy and the MLP accuracy
    at the hybrid's coverage in that resample, so coverage variation is part of the interval."""
    out = _decide(p, expert, h)
    decision = out.decision
    decided = decision != hybrid.REVIEW
    hyb_correct = decided & (decision == y)
    mlp_correct = hybrid.mlp_class(p) == y
    conf = np.abs(p - metrics.THRESHOLD)

    def diff(idx: np.ndarray) -> float:
        n = int(decided[idx].sum())
        if n == 0:
            return float("nan")
        hyb = hyb_correct[idx].sum() / n
        top = np.argsort(-conf[idx], kind="stable")[:n]
        return float(hyb - mlp_correct[idx][top].mean())

    observed = diff(np.arange(len(y)))
    diffs = np.array([diff(rng.integers(0, len(y), len(y))) for _ in range(n_boot)])
    diffs = diffs[~np.isnan(diffs)]
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {
        "halfwidth": h,
        "n_resamples": int(len(diffs)),
        "observed_diff": observed,
        "mean_diff": float(diffs.mean()),
        "ci95": [float(lo), float(hi)],
    }


def _mean(rows: list[dict], key: str) -> float:
    return float(np.mean([r[key] for r in rows]))


def per_band_summary(
    per_seed: list[dict], bands: tuple[float, ...], cfg: ExperimentsConfig
) -> list[dict]:
    rows = []
    for h in bands:
        sel = [r for r in per_seed if r["halfwidth"] == h]
        d = np.array([r["delta_accuracy"] for r in sel])
        mean = float(d.mean())
        rows.append(
            {
                "halfwidth": h,
                "frozen": h == FROZEN_HALFWIDTH,
                **{
                    k: _mean(sel, k)
                    for k in (
                        "coverage",
                        "accuracy",
                        "recall_star",
                        "reviews",
                        "mlp_accuracy",
                        "mlp_recall_star",
                    )
                },
                "delta_accuracy_mean": mean,
                "delta_accuracy_std": float(d.std(ddof=1)) if len(d) > 1 else 0.0,
                "delta_recall_star_mean": _mean(sel, "delta_recall_star"),
                "verdict": verdict(mean, cfg),
            }
        )
    return rows


def run(inputs: ExperimentInputs) -> dict:
    cfg = inputs.cfg
    label = inputs.label
    _, x = scale_splits({"train": inputs.train, "val": inputs.val}, inputs.features)
    y_tr = inputs.train[label].to_numpy()
    y = inputs.val[label].to_numpy()
    seeds = list(cfg.seeds)
    train_seeds = seeds if inputs.seed in seeds else [*seeds, inputs.seed]
    tasks = [
        SeedTask(x["train"], y_tr, x["val"], y, inputs.baseline, inputs.train_cfg, s)
        for s in train_seeds
    ]
    runs = {r.seed: r for r in run_tasks(tasks, workers=cfg.workers)}
    expert = ExpertSystem.fit(inputs.train, inputs.expert).infer(inputs.val).decision

    per_seed, expert_rows = [], []
    for s in seeds:
        p = runs[s].p_val
        per_seed += [{"seed": s, **band_row(y, p, expert, h)} for h in cfg.band_halfwidths]
        expert_rows.append({"seed": s, **expert_row(y, p, expert)})
    d = np.array([r["delta_accuracy"] for r in expert_rows])
    expert_vs_mlp = {
        "per_seed": expert_rows,
        "mean_delta_accuracy": float(d.mean()),
        "std_delta_accuracy": float(d.std(ddof=1)) if len(d) > 1 else 0.0,
        "mean_delta_recall_star": _mean(expert_rows, "delta_recall_star"),
        "verdict": verdict(float(d.mean()), cfg),
    }
    boot = paired_bootstrap(
        y,
        runs[inputs.seed].p_val,
        expert,
        FROZEN_HALFWIDTH,
        N_BOOT,
        np.random.default_rng(inputs.seed),
    )
    return {
        "setup": {
            "split": "validation",
            "n_val": int(len(y)),
            "seeds": seeds,
            "halfwidths": list(cfg.band_halfwidths),
            "frozen_halfwidth": FROZEN_HALFWIDTH,
            "noise_threshold": cfg.noise_factor * cfg.seed_std,
            "bootstrap_seed": inputs.seed,
            "bootstrap_resamples": N_BOOT,
        },
        "per_band": per_band_summary(per_seed, tuple(cfg.band_halfwidths), cfg),
        "expert_vs_mlp": expert_vs_mlp,
        "frozen_band_bootstrap": boot,
        "per_seed": per_seed,
    }


def render(results: dict) -> str:
    s = results["setup"]
    fmt = lambda r: {  # noqa: E731
        "band": f"{r['halfwidth']:.2f}" + (" (frozen)" if r["frozen"] else ""),
        "coverage": r["coverage"],
        "hybrid acc": r["accuracy"],
        "hybrid recall*": r["recall_star"],
        "reviews": r["reviews"],
        "MLP acc": r["mlp_accuracy"],
        "MLP recall*": r["mlp_recall_star"],
        "delta acc": r["delta_accuracy_mean"],
        "delta acc std": r["delta_accuracy_std"],
        "delta recall*": r["delta_recall_star_mean"],
        "verdict": r["verdict"],
    }
    e = results["expert_vs_mlp"]
    b = results["frozen_band_bootstrap"]
    erows = [
        {
            "seed": r["seed"],
            "coverage": r["coverage"],
            "expert acc": r["accuracy"],
            "MLP acc": r["mlp_accuracy"],
            "delta acc": r["delta_accuracy"],
            "expert recall*": r["recall_star"],
            "MLP recall*": r["mlp_recall_star"],
        }
        for r in e["per_seed"]
    ]
    return "\n".join(
        [
            "# E1 Hybrid vs MLP confidence at equal coverage",
            "",
            f"Validation only ({s['n_val']} events), {len(s['seeds'])} seeds. MLP reference: "
            "the MLP alone deciding the same number of events, by largest |p - 0.5|. "
            "Band = 0.5 -/+ halfwidth; halfwidth 0.30 is the frozen band (0.20, 0.80). "
            "Verdict uses "
            f"{s['noise_threshold']} (2 x the macro-F1 seed std) as a yardstick for accuracy.",
            "",
            "## Band sweep (means over seeds)",
            "",
            markdown_rows([fmt(r) for r in results["per_band"]]),
            "",
            "## Expert alone vs MLP at the expert's coverage",
            "",
            markdown_rows(erows),
            "",
            f"Mean delta accuracy {e['mean_delta_accuracy']} (std {e['std_delta_accuracy']}), "
            f"mean delta recall* {e['mean_delta_recall_star']}, {e['verdict']}.",
            "",
            f"## Paired bootstrap at the frozen band (seed {s['bootstrap_seed']}, "
            f"{b['n_resamples']} resamples)",
            "",
            f"Hybrid minus MLP accuracy at equal coverage: observed {b['observed_diff']}, "
            f"bootstrap mean {b['mean_diff']}, 95% interval [{b['ci95'][0]}, {b['ci95'][1]}].",
            "",
        ]
    )
