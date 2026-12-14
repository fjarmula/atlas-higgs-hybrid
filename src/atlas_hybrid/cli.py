"""Command line entry point: `uv run atlas <stage>`. File I/O lives here, logic does not."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch

from atlas_hybrid import data, hybrid, metrics, mlp, plots, rules, tables
from atlas_hybrid.config import DEFAULT_CONFIG, Config, load_config
from atlas_hybrid.features import Scaler


def _write_json(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n")


def _save_figure(fig, path_stem: Path) -> None:
    """PDF for the paper, PNG for quick review. No timestamps, so reruns give identical files."""
    path_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path_stem.with_suffix(".pdf"), metadata={"CreationDate": None})
    fig.savefig(path_stem.with_suffix(".png"), dpi=150)
    plt.close(fig)


def run_data(cfg: Config) -> None:
    data.download(cfg.data)
    table = data.build_event_table(data.read_raw(cfg.data), cfg)
    cfg.data.processed_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(cfg.data.processed_path, index=False)
    card = data.data_card(table, cfg)
    _write_json(card, cfg.root / "results" / "data_card.json")
    for name, s in card["splits"].items():
        print(f"{name:>5}: n={s['n']:>5}  signal={s['signal']:>5}  frac={s['signal_fraction']}")


def run_eda(cfg: Config) -> None:
    """Exploratory figures from the training split only."""
    table = pd.read_csv(cfg.data.processed_path)
    train = table[table[data.SPLIT] == "train"]
    out = cfg.root / "results" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    figures = {
        "eda_feature_distributions": plots.feature_distributions(train, cfg.data.features),
        "eda_signal_fraction_map": plots.signal_fraction_map(
            train, "DER_mass_vis", "PRI_tau_pt", bins=10
        ),
    }
    for name, fig in figures.items():
        _save_figure(fig, out / name)
    print(f"eda: {len(train)} training events -> {out}")


def _splits(cfg: Config) -> dict[str, pd.DataFrame]:
    table = pd.read_csv(cfg.data.processed_path)
    return {name: table[table[data.SPLIT] == name].reset_index(drop=True) for name in data.SPLITS}


def run_baseline(cfg: Config) -> None:
    """Train the frozen baseline once; save its curves, settings and probabilities."""
    parts = _splits(cfg)
    scaler = Scaler.fit(parts["train"], cfg.data.features)
    x = {k: scaler.transform(v) for k, v in parts.items()}
    y = {k: v[data.LABEL].to_numpy() for k, v in parts.items()}

    result = mlp.train_mlp(
        x["train"], y["train"], x["val"], y["val"], cfg.baseline, cfg.train, cfg.seed
    )

    out = cfg.root / "results" / "baseline"
    out.mkdir(parents=True, exist_ok=True)
    result.history.to_csv(out / "loss_history.csv", index=False)
    _save_figure(
        plots.loss_curves(result.history, result.best_epoch),
        cfg.root / "results" / "figures" / "baseline_loss",
    )
    val_p = mlp.predict_proba(result.model, x["val"])
    summary = {
        "seed": cfg.seed,
        "mlp": asdict(cfg.baseline),
        "train": asdict(cfg.train),
        "scaler": scaler.to_dict(),
        "n_parameters": mlp.n_parameters(result.model),
        "epochs_run": len(result.history),
        "best_epoch": result.best_epoch,
        "val": metrics.probability_scores(y["val"], val_p),
    }
    _write_json(summary, out / "summary.json")

    # Per-event outputs are regenerable and feed C4; they stay out of git (results/runs/).
    runs = cfg.root / "results" / "runs" / "baseline"
    runs.mkdir(parents=True, exist_ok=True)
    torch.save(result.model.state_dict(), runs / "model.pt")
    preds = pd.concat(
        [
            parts[k][[data.ID, data.LABEL]].assign(split=k, p=mlp.predict_proba(result.model, x[k]))
            for k in ("val", "test")
        ]
    )
    preds.to_csv(runs / "predictions.csv", index=False)
    print(json.dumps({k: summary[k] for k in ("epochs_run", "best_epoch", "val")}, indent=2))


def run_expert(cfg: Config) -> None:
    """Fit cut values on train, write the rule support table, run the engine on every split.

    Scores are reported for train and validation only; test outputs are saved unscored
    for the C4 evaluation.
    """
    parts = _splits(cfg)
    system = rules.ExpertSystem.fit(parts["train"], cfg.expert)
    out = cfg.root / "results" / "expert"
    out.mkdir(parents=True, exist_ok=True)
    support = rules.support_table(system, parts["train"], data.LABEL)
    support.to_csv(out / "support.csv", index=False)
    (out / "support.md").write_text(tables.markdown(support))

    inferred = {k: system.infer(v) for k, v in parts.items()}
    scored = {}
    for k in ("train", "val"):
        inf = inferred[k]
        scored[k] = {
            **metrics.decided_scores(parts[k][data.LABEL].to_numpy(), inf.decision),
            "status": {s: int((inf.status == s).sum()) for s in rules.STATUSES},
            "fired": {r: int(inf.fired[r].sum()) for r in inf.fired.columns},
        }
    summary = {
        "cuts_gev": {fc.feature: list(fc.cuts) for fc in system.facts},
        "rules": {r.id: {"rule": r.describe(), "reason": r.reason} for r in system.rules},
        **scored,
    }
    _write_json(summary, out / "summary.json")

    runs = cfg.root / "results" / "runs" / "expert"
    runs.mkdir(parents=True, exist_ok=True)
    traces = pd.concat(
        [
            pd.concat([parts[k][[data.ID, data.LABEL]], inferred[k].to_frame()], axis=1).assign(
                split=k
            )
            for k in ("val", "test")
        ]
    )
    traces.to_csv(runs / "predictions.csv", index=False)
    print(json.dumps(scored, indent=2))


def run_hybrid(cfg: Config) -> None:
    """Final test evaluation of the fixed baseline MLP, expert and hybrid (first three rows).

    Nothing is fitted or selected here; validation numbers are written for context only.
    """
    runs = cfg.root / "results" / "runs"
    features = list(cfg.data.features)
    events = hybrid.join_predictions(
        pd.read_csv(runs / "baseline" / "predictions.csv"),
        pd.read_csv(runs / "expert" / "predictions.csv"),
        pd.read_csv(cfg.data.processed_path),
        features,
    )
    scored = {}
    for k in ("val", "test"):
        ev = events[events[data.SPLIT] == k]
        y = ev[data.LABEL].to_numpy()
        scored[k] = {
            "rows": {
                "Baseline MLP": metrics.review_scores(y, ev["mlp"].to_numpy()),
                "Expert": metrics.review_scores(y, ev["expert"].to_numpy()),
                "Baseline hybrid": metrics.review_scores(y, ev["hybrid"].to_numpy()),
            },
            "hybrid_reasons": {r: int((ev["reason"] == r).sum()) for r in hybrid.REASONS},
        }
    summary = {
        "thresholds": {"mlp": metrics.THRESHOLD, "low": hybrid.LOW, "high": hybrid.HIGH},
        **scored,
    }
    out = cfg.root / "results" / "hybrid"
    _write_json(summary, out / "summary.json")
    for k in ("val", "test"):
        (out / f"table_{k}.md").write_text(tables.markdown(tables.results_table(scored[k]["rows"])))
    cases = hybrid.pick_worked_cases(events)
    (out / "worked_cases.md").write_text(
        "# Worked cases (test split)\n\n"
        + hybrid.CASE_RULE
        + "\n\n"
        + tables.markdown(hybrid.worked_cases_table(cases, features))
    )

    # Per-event decisions feed the review-queue analysis in C6; regenerable, not tracked.
    (runs / "hybrid").mkdir(parents=True, exist_ok=True)
    events.to_csv(runs / "hybrid" / "predictions.csv", index=False)
    print((out / "table_test.md").read_text())
    print(json.dumps({k: scored[k]["hybrid_reasons"] for k in scored}, indent=2))


STAGES = {
    "data": run_data,
    "eda": run_eda,
    "baseline": run_baseline,
    "expert": run_expert,
    "hybrid": run_hybrid,
}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="atlas")
    parser.add_argument("stage", choices=sorted(STAGES))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args(argv)
    STAGES[args.stage](load_config(args.config))


if __name__ == "__main__":
    main()
