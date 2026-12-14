"""Command line entry point: `uv run atlas <stage>`. File I/O lives here, logic does not."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from atlas_hybrid import data
from atlas_hybrid.config import DEFAULT_CONFIG, Config, load_config


def _write_json(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n")


def run_data(cfg: Config) -> None:
    data.download(cfg.data)
    table = data.build_event_table(data.read_raw(cfg.data), cfg)
    cfg.data.processed_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(cfg.data.processed_path, index=False)
    card = data.data_card(table, cfg)
    _write_json(card, cfg.root / "results" / "data_card.json")
    for name, s in card["splits"].items():
        print(f"{name:>5}: n={s['n']:>5}  signal={s['signal']:>5}  frac={s['signal_fraction']}")


STAGES = {"data": run_data}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="atlas")
    parser.add_argument("stage", choices=sorted(STAGES))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args(argv)
    STAGES[args.stage](load_config(args.config))


if __name__ == "__main__":
    main()
