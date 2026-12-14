"""Exploratory figures for designing rules. Functions return figures and never touch disk.

Callers must pass training rows only; nothing here looks at the `split` column.
"""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib

matplotlib.use("Agg")  # headless-safe; the CLI saves files, nobody calls plt.show

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.figure import Figure

from atlas_hybrid.data import LABEL

SIGNAL_COLOR = "#257de0"  # dataviz palette slot 1 (blue)
BACKGROUND_COLOR = "#f47230"  # slot 2 (orange)
INK = "#666666"
# Orange (background-rich) -> neutral gray -> blue (signal-rich), matching the line colors.
SIGNAL_CMAP = LinearSegmentedColormap.from_list(
    "bkg_sig", [BACKGROUND_COLOR, "#eeeeee", SIGNAL_COLOR]
)
MIN_CELL_EVENTS = 30


def _style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=INK)


def feature_distributions(train: pd.DataFrame, features: Sequence[str]) -> Figure:
    """Normalized step histograms of signal vs background, one panel per feature."""
    fig = Figure(figsize=(8, 6), layout="constrained")
    axes = fig.subplots(2, 2).ravel()
    for ax, feat in zip(axes, features, strict=True):
        values = train[feat]
        hi = values.quantile(0.99)
        bins = np.linspace(values.min(), hi, 41)
        for lab, color, name in ((1, SIGNAL_COLOR, "signal"), (0, BACKGROUND_COLOR, "background")):
            x = values[train[LABEL] == lab].dropna()
            ax.hist(x, bins=bins, density=True, histtype="step", color=color, lw=1.5, label=name)
        ax.set_xlim(bins[0], hi)
        ax.set_xlabel(f"{feat} [GeV]")
        ax.set_ylabel("normalized events")
        _style(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=2, frameon=False)
    return fig


def signal_fraction_map(train: pd.DataFrame, x: str, y: str, bins: int = 10) -> Figure:
    """Mean label per 2D bin (quantile edges from the training rows), with event counts."""
    d = train[[x, y, LABEL]].dropna()
    qs = np.linspace(0, 1, bins + 1)
    xe = np.unique(d[x].quantile(qs).to_numpy())
    ye = np.unique(d[y].quantile(qs).to_numpy())
    count, _, _ = np.histogram2d(d[x], d[y], bins=[xe, ye])
    sig, _, _ = np.histogram2d(d[x], d[y], bins=[xe, ye], weights=d[LABEL])
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = np.where(count >= MIN_CELL_EVENTS, sig / count, np.nan)
    center = float(d[LABEL].mean())
    # Quantile edges make unequal widths, so draw cells by index and label ticks with edges.
    fig = Figure(figsize=(8, 6.5), layout="constrained")
    ax = fig.subplots()
    # A fraction lives in [0, 1]; centring on the training mean makes "above prior" blue.
    norm = TwoSlopeNorm(vcenter=center, vmin=0.0, vmax=1.0)
    mesh = ax.pcolormesh(frac.T, cmap=SIGNAL_CMAP, norm=norm)
    for i in range(count.shape[0]):
        for j in range(count.shape[1]):
            if count[i, j] >= MIN_CELL_EVENTS:
                ax.text(
                    i + 0.5, j + 0.5, f"{int(count[i, j])}", ha="center", va="center", fontsize=7
                )
    ax.set_xticks(range(len(xe)), [f"{v:.0f}" for v in xe], rotation=45)
    ax.set_yticks(range(len(ye)), [f"{v:.0f}" for v in ye])
    ax.set_xlabel(f"{x} [GeV]")
    ax.set_ylabel(f"{y} [GeV]")
    cbar = fig.colorbar(mesh, ax=ax)
    cbar.set_label(
        f"signal fraction (training mean {center:.2f}; cells < {MIN_CELL_EVENTS} masked)"
    )
    _style(ax)
    return fig


def loss_curves(history: pd.DataFrame, best_epoch: int) -> Figure:
    """Train and validation loss per epoch, with the epoch whose weights were kept."""
    fig = Figure(figsize=(6, 4), layout="constrained")
    ax = fig.subplots()
    ax.plot(history["epoch"], history["train_loss"], color=INK, lw=1.5, label="train")
    ax.plot(history["epoch"], history["val_loss"], color=SIGNAL_COLOR, lw=1.5, label="validation")
    ax.axvline(best_epoch, color=INK, ls="--", lw=1.0, label=f"best (epoch {best_epoch})")
    ax.set_xlabel("epoch")
    ax.set_ylabel("binary cross-entropy")
    ax.legend(frameon=False)
    _style(ax)
    return fig


OUTCOME_COLORS = {"correct": SIGNAL_COLOR, "incorrect": BACKGROUND_COLOR, "review": "#bbbbbb"}


def outcome_bars(counts: dict[str, dict[str, int]]) -> Figure:
    """Horizontal stacked bars: share of events correct, incorrect and in review per system.

    `counts` maps system name to `metrics.outcome_counts`; systems are drawn top to bottom
    in the order given.
    """
    systems = list(counts)
    fig = Figure(figsize=(7, 0.6 * len(systems) + 1.4), layout="constrained")
    ax = fig.subplots()
    ypos = np.arange(len(systems))[::-1]
    left = np.zeros(len(systems))
    for outcome, color in OUTCOME_COLORS.items():
        share = np.array([counts[s][outcome] / sum(counts[s].values()) for s in systems])
        ax.barh(ypos, share, left=left, color=color, edgecolor="white", lw=1.0, label=outcome)
        for y, x0, w in zip(ypos, left, share, strict=True):
            if w >= 0.06:
                ax.text(x0 + w / 2, y, f"{w:.2f}", ha="center", va="center", fontsize=8)
        left += share
    ax.set_yticks(ypos, systems)
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of events")
    fig.legend(loc="outside upper center", ncol=3, frameon=False)
    _style(ax)
    return fig
