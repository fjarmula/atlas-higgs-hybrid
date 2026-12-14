"""Command line entry point: `uv run atlas <stage>`. File I/O lives here, logic does not."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch

from atlas_hybrid import data, metrics, mlp, plots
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


STAGES = {"data": run_data, "eda": run_eda, "baseline": run_baseline}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="atlas")
    parser.add_argument("stage", choices=sorted(STAGES))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args(argv)
    STAGES[args.stage](load_config(args.config))


if __name__ == "__main__":
    main()
