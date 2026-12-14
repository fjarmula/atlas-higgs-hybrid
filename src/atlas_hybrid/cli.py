"""Command line entry point: `uv run atlas <stage>`. File I/O lives here, logic does not."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from atlas_hybrid import data, plots
from atlas_hybrid.config import DEFAULT_CONFIG, Config, load_config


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


STAGES = {"data": run_data, "eda": run_eda}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="atlas")
    parser.add_argument("stage", choices=sorted(STAGES))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args(argv)
    STAGES[args.stage](load_config(args.config))


if __name__ == "__main__":
    main()
