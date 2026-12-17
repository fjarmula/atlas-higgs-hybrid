"""Stage C7: what the report notebook shows, rebuilt from the outputs of the `make` stages.

The notebook calls only these functions. Tables are recomputed from the per-event outputs
under `results/runs/` (written by `atlas hybrid` and `atlas final`) and checked against
the tracked summaries; figures are drawn from tracked files by the same `plots` functions
the CLI uses. Nothing here trains, tunes or selects.
"""

from __future__ import annotations

import contextlib
import json
from pathlib import Path

import pandas as pd
from matplotlib.figure import Figure

from atlas_hybrid import data, hybrid, plots, tables
from atlas_hybrid.config import Config


def _json(path: Path) -> dict:
    return json.loads(path.read_text())


def _study(res: Path, name: str) -> dict:
    return _json(res / "study" / f"{name}.json")


def data_card(cfg: Config) -> pd.DataFrame:
    """Split sizes and class counts from the tracked data card."""
    card = _json(cfg.root / "results" / "data_card.json")
    return pd.DataFrame.from_dict(card["splits"], orient="index").rename_axis("split").reset_index()


def rule_base(cfg: Config) -> pd.DataFrame:
    """The frozen rules with their train support, as written by `atlas expert`."""
    return pd.read_csv(cfg.root / "results" / "expert" / "support.csv")


def table_events(cfg: Config) -> dict[str, pd.DataFrame]:
    """Per-event decisions of the baseline and tuned pipelines (from `results/runs/`)."""
    runs = cfg.root / "results" / "runs"
    return {
        "baseline": pd.read_csv(runs / "hybrid" / "predictions.csv"),
        "tuned": pd.read_csv(runs / "tuned_hybrid" / "predictions.csv"),
    }


def five_row_table(cfg: Config, split: str = "test") -> pd.DataFrame:
    """The five-row results table recomputed from per-event decisions.

    Raises if it differs from `results/final/summary.json`, so the notebook can only show
    the numbers the pipeline wrote.
    """
    scored = hybrid.table_scores(table_events(cfg), (split,))[split]
    tracked = _json(cfg.root / "results" / "final" / "summary.json")[split]
    if json.loads(json.dumps(scored)) != tracked:
        raise ValueError(f"recomputed {split} table differs from results/final/summary.json")
    return tables.results_table(scored["rows"])


def outcome_counts(cfg: Config, split: str = "test") -> dict[str, dict[str, int]]:
    return hybrid.table_scores(table_events(cfg), (split,))[split]["outcomes"]


def worked_cases(cfg: Config) -> pd.DataFrame:
    """Cases A (accepted on agreement) and B (sent to review on disagreement), test split."""
    events = table_events(cfg)["baseline"]
    return hybrid.worked_cases_table(hybrid.pick_worked_cases(events), list(cfg.data.features))


def tuning_summary(cfg: Config) -> pd.DataFrame:
    """Baseline trial against the best TPE and random trials (validation), and the test
    rows of the baseline and tuned MLP and hybrid."""
    res = cfg.root / "results"
    tuning = _json(res / "tuning" / "summary.json")
    keys = ("trial", "depth", "width", "dropout", "lr", "batch_size", "weight_decay")
    rows = [
        {"run": "baseline (trial 0)", "val macro_f1": tuning["baseline_trial_macro_f1"]},
        *(
            {
                "run": f"best {name}",
                **{k: best[k] for k in keys},
                "val macro_f1": best["macro_f1"],
            }
            for name, best in tuning["best"].items()
        ),
    ]
    out = pd.DataFrame(rows)
    out["selected"] = out["run"] == f"best {tuning['selected_by']}"
    return out


def loss_figure(cfg: Config) -> Figure:
    res = cfg.root / "results" / "baseline"
    summary = _json(res / "summary.json")
    return plots.loss_curves(pd.read_csv(res / "loss_history.csv"), summary["best_epoch"])


def outcome_figure(cfg: Config) -> Figure:
    return plots.outcome_bars(outcome_counts(cfg))


def eda_figures(cfg: Config) -> dict[str, Figure]:
    """Exploratory figures from the training split only, as `atlas eda` draws them."""
    table = pd.read_csv(cfg.data.processed_path)
    train = table[table[data.SPLIT] == "train"]
    return {
        "eda_feature_distributions": plots.feature_distributions(train, cfg.data.features),
        "eda_signal_fraction_map": plots.signal_fraction_map(
            train, "DER_mass_vis", "PRI_tau_pt", bins=10
        ),
    }


def study_figures(cfg: Config) -> dict[str, Figure]:
    """The C6, C6c and C7 study figures, drawn only from tracked result files."""
    res = cfg.root / "results"
    tuning = _json(res / "tuning" / "summary.json")
    return {
        "c6_tuning_best_so_far": plots.tuning_best_so_far(
            pd.read_csv(res / "tuning" / "best_so_far.csv"), tuning["baseline_trial_macro_f1"]
        ),
        "c6_band_sweep": plots.band_sweep(_study(res, "e1")),
        "c6_architecture_grid": plots.architecture_grid(
            _study(res, "e2"), cfg.experiments.seed_std
        ),
        "c6_expert_vs_oracle": plots.expert_vs_oracle(_study(res, "probes"), _study(res, "e6")),
        "c6_features_4_vs_30": plots.features_4_vs_30(_study(res, "e7")),
        "c6c_feature_attribution": plots.feature_attribution(
            _study(res, "e8"), cfg.experiments.seed_std
        ),
        "c7_calibration": plots.calibration(_study(res, "e10")),
        "c7_data_scaling": plots.data_scaling(_study(res, "e11")),
        "c7_threshold_sweep": plots.threshold_sweep(_study(res, "e12")),
    }


def show_figures_inline() -> bool:
    """Show returned figures inline when the report runs in a Jupyter or VS Code kernel.

    `plots` selects the Agg backend so the CLI never needs a display; a kernel then shows a
    figure only as `<Figure ...>` text. Inside a kernel this turns on the inline backend
    (retina PNGs) and returns True. Outside one, for example `python notebooks/report.py`,
    it does nothing and returns False.
    """
    try:
        from IPython import get_ipython
    except ImportError:
        return False
    shell = get_ipython()
    if shell is None or not hasattr(shell, "kernel"):
        return False
    shell.run_line_magic("config", 'InlineBackend.figure_formats = ["retina"]')
    shell.run_line_magic("matplotlib", "inline")
    return True


def study_markdown(cfg: Config, name: str) -> str:
    """A tracked study table (`results/study/<name>.md`) as written by its stage."""
    return (cfg.root / "results" / "study" / f"{name}.md").read_text()


def study_tables(cfg: Config, name: str) -> dict[str, pd.DataFrame]:
    """The pipe tables of a tracked study file, keyed by their `## ` heading.

    A second table under the same heading is keyed `<heading> (2)`, and so on.

    Parsed from the same `.md` the stage wrote, so the notebook shows those exact values
    as data frames instead of printed text. Columns that are all numbers become numeric.
    """
    out: dict[str, pd.DataFrame] = {}
    heading = None
    rows: list[list[str]] = []
    for line in [*study_markdown(cfg, name).splitlines(), ""]:
        if line.startswith("|"):
            rows.append([c.strip() for c in line.strip().strip("|").split("|")])
            continue
        if rows and heading is not None:
            header, *body = [r for r in rows if not set("".join(r)) <= set("-: ")]
            key, n = heading, 1
            while key in out:
                n += 1
                key = f"{heading} ({n})"
            out[key] = _numeric(pd.DataFrame(body, columns=header))
        rows = []
        if line.startswith("## "):
            heading = line[3:].strip()
    return out


def _numeric(frame: pd.DataFrame) -> pd.DataFrame:
    for col in frame.columns:
        with contextlib.suppress(ValueError):
            frame[col] = pd.to_numeric(frame[col])
    return frame
