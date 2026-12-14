"""Command line entry point: `uv run atlas <stage>`. File I/O lives here, logic does not."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from atlas_hybrid import data, findings, hybrid, metrics, mlp, plots, rules, study, tables, tuning
from atlas_hybrid.config import DEFAULT_CONFIG, Config, load_config
from atlas_hybrid.experiments.common import ExperimentInputs
from atlas_hybrid.experiments.registry import REGISTRY
from atlas_hybrid.features import Scaler, scale_splits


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


def _model_inputs(
    cfg: Config,
) -> tuple[dict[str, pd.DataFrame], Scaler, dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Splits, the training-fitted scaler, scaled inputs and labels per split."""
    parts = _splits(cfg)
    scaler, x = scale_splits(parts, cfg.data.features)
    y = {k: v[data.LABEL].to_numpy() for k, v in parts.items()}
    return parts, scaler, x, y


def _save_predictions(
    model: torch.nn.Module,
    parts: dict[str, pd.DataFrame],
    x: dict[str, np.ndarray],
    path: Path,
) -> None:
    """Per-event val and test probabilities, keyed by EventId and split."""
    path.parent.mkdir(parents=True, exist_ok=True)
    preds = pd.concat(
        [
            parts[k][[data.ID, data.LABEL]].assign(split=k, p=mlp.predict_proba(model, x[k]))
            for k in ("val", "test")
        ]
    )
    preds.to_csv(path, index=False)


def run_baseline(cfg: Config) -> None:
    """Train the frozen baseline once; save its curves, settings and probabilities.

    One thread, as in every other training stage: thread count can change float
    reduction order and so the saved numbers.
    """
    torch.set_num_threads(1)
    parts, scaler, x, y = _model_inputs(cfg)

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
    _save_predictions(result.model, parts, x, runs / "predictions.csv")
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


def run_tune(cfg: Config) -> None:
    """TPE search and the random-search control; every trial goes to results/tuning/.

    One thread, seeded samplers and the config seed for every trial make the trial log
    byte-identical on rerun. Nothing here reads the test split.
    """
    torch.set_num_threads(1)
    _, _, x, y = _model_inputs(cfg)
    objective = tuning.mlp_objective(
        x["train"], y["train"], x["val"], y["val"], cfg.train, cfg.seed
    )
    trials = pd.concat(
        [
            tuning.run_search(name, cfg.tuning, cfg.baseline, objective, cfg.seed, log=print)
            for name in tuning.SAMPLERS
        ],
        ignore_index=True,
    )
    out = cfg.root / "results" / "tuning"
    out.mkdir(parents=True, exist_ok=True)
    trials.to_csv(out / "trials.csv", index=False)
    tuning.best_so_far(trials).to_csv(out / "best_so_far.csv", index=False)
    best = {
        name: tuning.select_best(trials[trials["sampler"] == name]).to_dict()
        for name in tuning.SAMPLERS
    }
    summary = {
        "seed": cfg.seed,
        "space": asdict(cfg.tuning),
        "selected_by": "tpe",
        "baseline_trial_macro_f1": float(trials.loc[trials["trial"] == 0, "macro_f1"].iloc[0]),
        "best": best,
    }
    _write_json(summary, out / "summary.json")
    print(json.dumps(best, indent=2))


def _five_rows(events: dict[str, pd.DataFrame], split: str) -> dict[str, np.ndarray]:
    """Decisions of the five systems on one split, in table order."""
    base = events["baseline"][events["baseline"][data.SPLIT] == split]
    tuned = events["tuned"][events["tuned"][data.SPLIT] == split]
    if not base[data.ID].equals(tuned[data.ID]):
        raise ValueError("baseline and tuned predictions cover different events")
    return {
        "y": base[data.LABEL].to_numpy(),
        "Baseline MLP": base["mlp"].to_numpy(),
        "Expert": base["expert"].to_numpy(),
        "Baseline hybrid": base["hybrid"].to_numpy(),
        "Tuned MLP": tuned["mlp"].to_numpy(),
        "Tuned hybrid": tuned["hybrid"].to_numpy(),
    }


def run_final(cfg: Config) -> None:
    """Retrain the TPE-selected config with the config seed; write the five-row table.

    The tuned probabilities go through the same frozen hybrid policy as the baseline's.
    The test split is scored here once, after every choice was made on validation.
    """
    torch.set_num_threads(1)
    selected = json.loads((cfg.root / "results" / "tuning" / "summary.json").read_text())
    row = pd.Series(selected["best"][selected["selected_by"]])
    model_cfg = tuning.row_config(row, cfg.baseline.activation)
    parts, scaler, x, y = _model_inputs(cfg)
    result = mlp.train_mlp(
        x["train"], y["train"], x["val"], y["val"], model_cfg, cfg.train, cfg.seed
    )
    val = metrics.probability_scores(y["val"], mlp.predict_proba(result.model, x["val"]))
    if val["macro_f1"] != row["macro_f1"]:
        raise RuntimeError("retrained model does not reproduce its tuning trial")

    out = cfg.root / "results" / "tuned"
    out.mkdir(parents=True, exist_ok=True)
    result.history.to_csv(out / "loss_history.csv", index=False)
    _write_json(
        {
            "seed": cfg.seed,
            "trial": int(row["trial"]),
            "mlp": asdict(model_cfg),
            "train": asdict(cfg.train),
            "n_parameters": mlp.n_parameters(result.model),
            "epochs_run": len(result.history),
            "best_epoch": result.best_epoch,
            "val": val,
        },
        out / "summary.json",
    )
    runs = cfg.root / "results" / "runs"
    (runs / "tuned").mkdir(parents=True, exist_ok=True)
    torch.save(result.model.state_dict(), runs / "tuned" / "model.pt")
    _save_predictions(result.model, parts, x, runs / "tuned" / "predictions.csv")

    expert = pd.read_csv(runs / "expert" / "predictions.csv")
    table = pd.read_csv(cfg.data.processed_path)
    features = list(cfg.data.features)
    events = {
        name: hybrid.join_predictions(
            pd.read_csv(runs / name / "predictions.csv"), expert, table, features
        )
        for name in ("baseline", "tuned")
    }
    scored = {}
    for k in ("val", "test"):
        decisions = _five_rows(events, k)
        y_k = decisions.pop("y")
        scored[k] = {
            "rows": {s: metrics.review_scores(y_k, d) for s, d in decisions.items()},
            "outcomes": {s: metrics.outcome_counts(y_k, d) for s, d in decisions.items()},
        }
    final = cfg.root / "results" / "final"
    _write_json(scored, final / "summary.json")
    for k in ("val", "test"):
        (final / f"table_{k}.md").write_text(
            tables.markdown(tables.results_table(scored[k]["rows"]))
        )
    _save_figure(
        plots.outcome_bars(scored["test"]["outcomes"]),
        cfg.root / "results" / "figures" / "outcomes_test",
    )
    (runs / "tuned_hybrid").mkdir(parents=True, exist_ok=True)
    events["tuned"].to_csv(runs / "tuned_hybrid" / "predictions.csv", index=False)
    print((final / "table_test.md").read_text())


def run_probe(cfg: Config) -> None:
    """Ceiling probe: train and validation only; the test split is dropped on load."""
    torch.set_num_threads(1)
    parts = {k: v for k, v in _splits(cfg).items() if k != "test"}
    results = study.run_probe(
        parts,
        study.read_full_raw(cfg.data.raw_path, cfg.data.partition, cfg.data.missing_value),
        tuning_summary=json.loads((cfg.root / "results" / "tuning" / "summary.json").read_text()),
        expert=cfg.expert,
        features=cfg.data.features,
        label=data.LABEL,
        study=cfg.study,
        baseline=cfg.baseline,
        train_cfg=cfg.train,
        seed=cfg.seed,
    )
    out = cfg.root / "results" / "study"
    _write_json(results, out / "probes.json")
    (out / "probes.md").write_text(study.render_markdown(results))
    print(f"probe: wrote {out}")
    for name, s in results["p1_reference"]["scores"].items():
        print(f"{name:>35}: {s}")


def run_experiment(cfg: Config, name: str) -> None:
    """One C5c experiment. The test split is loaded only for an approved variant row."""
    torch.set_num_threads(1)
    spec = REGISTRY[name]
    parts = _splits(cfg)
    if not spec.scores_test:
        del parts["test"]
    full, full_cols = None, ()
    if spec.needs_full:
        raw = study.read_full_raw(cfg.data.raw_path, cfg.data.partition, cfg.data.missing_value)
        events = pd.concat(parts.values(), ignore_index=True)
        full, cols = study.join_full_features(events, raw, data.LABEL, data.SPLIT)
        full_cols = tuple(cols)
    inputs = ExperimentInputs(
        train=parts["train"],
        val=parts["val"],
        test=parts.get("test"),
        full=full,
        full_cols=full_cols,
        features=cfg.data.features,
        label=data.LABEL,
        split=data.SPLIT,
        baseline=cfg.baseline,
        train_cfg=cfg.train,
        expert=cfg.expert,
        seed=cfg.seed,
        cfg=cfg.experiments,
    )
    results = study.rounded(spec.run(inputs))
    out = cfg.root / "results" / "study"
    _write_json(results, out / f"{name}.json")
    (out / f"{name}.md").write_text(spec.render(results))
    print((out / f"{name}.md").read_text())


def run_findings(cfg: Config) -> None:
    """C6: review queue and bootstrap intervals from the saved per-event outputs.

    Reads the decisions `atlas hybrid` and `atlas final` saved; trains and selects nothing.
    """
    runs = cfg.root / "results" / "runs"
    features = list(cfg.data.features)
    events = {
        "baseline": pd.read_csv(runs / "hybrid" / "predictions.csv"),
        "tuned": pd.read_csv(runs / "tuned_hybrid" / "predictions.csv"),
    }
    queue = {
        f"{name.capitalize()} hybrid": {
            k: findings.review_queue(ev[ev[data.SPLIT] == k].reset_index(drop=True), features)
            for k in ("val", "test")
        }
        for name, ev in events.items()
    }
    queue = study.rounded(queue)
    study_out = cfg.root / "results" / "study"
    _write_json(queue, study_out / "c6_review_queue.json")
    (study_out / "c6_review_queue.md").write_text(findings.render_review_queue(queue, features))

    decisions = _five_rows(events, "test")
    y = decisions.pop("y")
    boot = study.rounded(findings.bootstrap_table(y, decisions, cfg.study.n_bootstrap, cfg.seed))
    final = cfg.root / "results" / "final"
    _write_json(boot, final / "bootstrap_test.json")
    md = findings.render_bootstrap(boot)
    (final / "bootstrap_test.md").write_text(md)
    print(md)


def run_figures(cfg: Config) -> None:
    """C6 paper figures, drawn only from tracked result files; trains nothing."""
    res = cfg.root / "results"

    def load(name: str) -> dict:
        return json.loads((res / "study" / f"{name}.json").read_text())

    tuning_summary = json.loads((res / "tuning" / "summary.json").read_text())
    figures = {
        "c6_tuning_best_so_far": plots.tuning_best_so_far(
            pd.read_csv(res / "tuning" / "best_so_far.csv"),
            tuning_summary["baseline_trial_macro_f1"],
        ),
        "c6_band_sweep": plots.band_sweep(load("e1")),
        "c6_architecture_grid": plots.architecture_grid(load("e2"), cfg.experiments.seed_std),
        "c6_expert_vs_oracle": plots.expert_vs_oracle(load("probes"), load("e6")),
        "c6_features_4_vs_30": plots.features_4_vs_30(load("e7")),
        "c6c_feature_attribution": plots.feature_attribution(load("e8"), cfg.experiments.seed_std),
    }
    for name, fig in figures.items():
        _save_figure(fig, res / "figures" / name)
    print(f"figures: {', '.join(figures)}")


STAGES = {
    "data": run_data,
    "eda": run_eda,
    "baseline": run_baseline,
    "expert": run_expert,
    "hybrid": run_hybrid,
    "tune": run_tune,
    "final": run_final,
    "probe": run_probe,
    "findings": run_findings,
    "figures": run_figures,
    **{name: (lambda cfg, n=name: run_experiment(cfg, n)) for name in REGISTRY},
}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="atlas")
    parser.add_argument("stage", choices=sorted(STAGES))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args(argv)
    STAGES[args.stage](load_config(args.config))


if __name__ == "__main__":
    main()
