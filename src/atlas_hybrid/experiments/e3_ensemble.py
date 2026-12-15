"""E3: average the probabilities of disjoint seed ensembles of the baseline MLP.

Averaging over seeds is the cheapest variance reduction, so each ensemble is compared with
its own members (paired by construction) and with the full seed mean. The verdict uses the
fixed seed-std threshold from the config, not the spread of the ensembles themselves.
"""

from __future__ import annotations

import numpy as np

from atlas_hybrid import features, metrics
from atlas_hybrid.experiments import common
from atlas_hybrid.experiments.common import ExperimentInputs, ExperimentsConfig
from atlas_hybrid.tables import markdown_rows


def ensemble_proba(probs: list[np.ndarray]) -> np.ndarray:
    """Mean of member probabilities; every member scores the same events in the same order."""
    if not probs:
        raise ValueError("an ensemble needs at least one member")
    return np.mean(np.stack(probs), axis=0)


def _ensemble_seeds(seeds: tuple[int, ...], k: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Two disjoint ensembles of k seeds: the first k seeds, then the next k."""
    if k < 1 or len(seeds) < 2 * k:
        raise ValueError(f"two disjoint ensembles of {k} need at least {2 * k} seeds")
    return tuple(seeds[:k]), tuple(seeds[k : 2 * k])


def _ensemble_record(
    name: str,
    seeds: tuple[int, ...],
    y_val: np.ndarray,
    p: np.ndarray,
    members: list[dict],
    cfg: ExperimentsConfig,
) -> dict:
    scores = metrics.probability_scores(y_val, p)
    member_f1 = float(np.mean([m["macro_f1"] for m in members]))
    member_auc = float(np.mean([m["roc_auc"] for m in members]))
    delta_f1 = scores["macro_f1"] - member_f1
    return {
        "name": name,
        "seeds": list(seeds),
        **scores,
        "predicted_signal": float((p >= metrics.THRESHOLD).mean()),
        "member_macro_f1": member_f1,
        "member_roc_auc": member_auc,
        "delta_macro_f1": delta_f1,
        "delta_roc_auc": scores["roc_auc"] - member_auc,
        "verdict": common.verdict(delta_f1, cfg),
    }


def run(inputs: ExperimentInputs) -> dict:
    cfg = inputs.cfg
    k = cfg.ensemble_size
    seeds = tuple(cfg.seeds)
    # Checked before any training, so a bad config fails fast.
    ens_seeds = _ensemble_seeds(seeds, k)

    _, x = features.scale_splits({"train": inputs.train, "val": inputs.val}, inputs.features)
    y_train = inputs.train[inputs.label].to_numpy()
    y_val = inputs.val[inputs.label].to_numpy()
    tasks = [
        common.SeedTask(
            x["train"], y_train, x["val"], y_val, inputs.baseline, inputs.train_cfg, seed
        )
        for seed in seeds
    ]
    runs = common.run_tasks(tasks, workers=cfg.workers)

    rows = common.seed_rows(runs, y_val)
    summary = metrics.seed_summary(rows)
    run_by_seed = {r.seed: r for r in runs}
    row_by_seed = {r["seed"]: r for r in rows}

    ensembles = [
        _ensemble_record(
            name,
            members,
            y_val,
            ensemble_proba([run_by_seed[s].p_val for s in members]),
            [row_by_seed[s] for s in members],
            cfg,
        )
        for name, members in zip(("A", "B"), ens_seeds, strict=True)
    ]

    ens_f1 = float(np.mean([e["macro_f1"] for e in ensembles]))
    ens_auc = float(np.mean([e["roc_auc"] for e in ensembles]))
    delta_f1 = ens_f1 - summary["macro_f1"]["mean"]
    mean_delta = {
        "delta_macro_f1": delta_f1,
        "delta_roc_auc": ens_auc - summary["roc_auc"]["mean"],
        "verdict": common.verdict(delta_f1, cfg),
    }

    return {
        "setup": {
            "seeds": list(seeds),
            "ensemble_size": k,
            "features": list(inputs.features),
            "split": "validation",
        },
        "per_seed": rows,
        "summary": summary,
        "ensembles": ensembles,
        "mean_delta": mean_delta,
    }


def render(results: dict) -> str:
    setup = results["setup"]
    k = setup["ensemble_size"]
    n_seeds = len(setup["seeds"])
    features_text = ", ".join(setup["features"])
    summary_rows = [{"metric": m, **v} for m, v in results["summary"].items()]
    ensemble_rows = [
        {
            "ensemble": e["name"],
            "seeds": ", ".join(str(s) for s in e["seeds"]),
            "macro_f1": e["macro_f1"],
            "accuracy": e["accuracy"],
            "roc_auc": e["roc_auc"],
            "predicted_signal": e["predicted_signal"],
            "member_macro_f1": e["member_macro_f1"],
            "member_roc_auc": e["member_roc_auc"],
            "delta_macro_f1": e["delta_macro_f1"],
            "delta_roc_auc": e["delta_roc_auc"],
            "verdict": e["verdict"],
        }
        for e in results["ensembles"]
    ]
    md = results["mean_delta"]
    lines = [
        f"# E3 Seed ensemble of {k} baseline MLPs",
        "",
        f"Setup: {n_seeds} seeds, {k}-seed ensembles A (first {k} seeds) and B (next {k}), "
        f"probabilities averaged, validation split only. Features: {features_text}.",
        "",
        "## Per seed",
        "",
        markdown_rows(results["per_seed"]),
        "",
        "## Summary over seeds",
        "",
        markdown_rows(summary_rows),
        "",
        "## Ensembles",
        "",
        markdown_rows(ensemble_rows),
        "",
        f"Mean delta of the two ensembles minus the {n_seeds}-seed mean: "
        f"macro-F1 {md['delta_macro_f1']:+.4f}, roc_auc {md['delta_roc_auc']:+.4f} "
        f"({md['verdict']}).",
    ]
    return "\n".join(lines) + "\n"
