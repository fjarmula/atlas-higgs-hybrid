"""Exploratory figures for designing rules. Functions return figures and never touch disk.

Callers must pass training rows only; nothing here looks at the `split` column.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Sequence

import matplotlib

matplotlib.use("Agg")  # headless-safe; the CLI saves files, nobody calls plt.show

import numpy as np
import pandas as pd
from matplotlib.colors import Normalize, to_hex, to_rgb
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from atlas_hybrid.data import LABEL

# Every colour comes from one perceptually uniform map that keeps its order in grayscale
# (D50). Greys (INK, REVIEW_COLOR) are neutral marks, not data colours.
SEQUENTIAL_CMAP = "inferno"
# Series stop at 0.75: the pale yellow end has too little contrast on a white page.
SERIES_RANGE = (0.10, 0.75)
SIGNAL_COLOR = to_hex(matplotlib.colormaps[SEQUENTIAL_CMAP](0.25))  # dark purple
BACKGROUND_COLOR = to_hex(matplotlib.colormaps[SEQUENTIAL_CMAP](0.65))  # orange-red
INK = "#666666"
REVIEW_COLOR = "#bbbbbb"
MIN_CELL_EVENTS = 30

# Paper figures are drawn at the width they are printed (D54): one column of the two-column
# A4 layout is about 3.3 in, the full text width about 6.85 in. At print size, 8 pt labels
# and 7 pt ticks stay readable; a figure drawn at 7 in and shrunk to a column was 3 to 4 pt.
COLUMN_IN = 3.3
TEXT_IN = 6.85
PRINT_RC = {
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "lines.linewidth": 1.3,
    "lines.markersize": 4,
}


def _print_size(fn: Callable[..., Figure]) -> Callable[..., Figure]:
    """Build the figure under PRINT_RC; fonts are fixed when each artist is created."""

    @functools.wraps(fn)
    def wrapped(*args, **kwargs) -> Figure:
        with matplotlib.rc_context(PRINT_RC):
            return fn(*args, **kwargs)

    return wrapped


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
    # A fraction lives in [0, 1] and is sequential, so one fixed scale keeps maps comparable.
    cmap = matplotlib.colormaps[SEQUENTIAL_CMAP]
    norm = Normalize(vmin=0.0, vmax=1.0)
    mesh = ax.pcolormesh(frac.T, cmap=cmap, norm=norm)
    for i in range(count.shape[0]):
        for j in range(count.shape[1]):
            if count[i, j] >= MIN_CELL_EVENTS:
                ax.text(
                    i + 0.5,
                    j + 0.5,
                    f"{int(count[i, j])}",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color=_text_color(cmap(norm(frac[i, j]))),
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


@_print_size
def loss_curves(history: pd.DataFrame, best_epoch: int) -> Figure:
    """Train and validation loss per epoch, with the epoch whose weights were kept."""
    fig = Figure(figsize=(COLUMN_IN, 2.3), layout="constrained")
    ax = fig.subplots()
    ax.plot(history["epoch"], history["train_loss"], color=INK, lw=1.5, label="train")
    ax.plot(history["epoch"], history["val_loss"], color=SIGNAL_COLOR, lw=1.5, label="validation")
    ax.axvline(best_epoch, color=INK, ls="--", lw=1.0, label=f"best (epoch {best_epoch})")
    ax.set_xlabel("epoch")
    ax.set_ylabel("binary cross-entropy")
    ax.legend(frameon=False)
    _style(ax)
    return fig


OUTCOME_COLORS = {"correct": SIGNAL_COLOR, "incorrect": BACKGROUND_COLOR, "review": REVIEW_COLOR}


@_print_size
def outcome_bars(counts: dict[str, dict[str, int]]) -> Figure:
    """Horizontal stacked bars: number of events correct, incorrect and in review per system.

    `counts` maps system name to `metrics.outcome_counts`; systems are drawn top to bottom
    in the order given.
    """
    systems = list(counts)
    fig = Figure(figsize=(COLUMN_IN, 0.38 * len(systems) + 0.9), layout="constrained")
    ax = fig.subplots()
    ypos = np.arange(len(systems))[::-1]
    totals = [sum(counts[s].values()) for s in systems]
    if len(set(totals)) != 1:
        raise ValueError("every system must be scored on the same events")
    left = np.zeros(len(systems))
    for outcome, color in OUTCOME_COLORS.items():
        n = np.array([counts[s][outcome] for s in systems], dtype=float)
        ax.barh(ypos, n, left=left, color=color, edgecolor="white", lw=1.0, label=outcome)
        for y, x0, w in zip(ypos, left, n, strict=True):
            if w >= 0.08 * totals[0]:
                ax.text(
                    x0 + w / 2,
                    y,
                    f"{int(w):,}",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color=_text_color(color),
                )
        left += n
    ax.set_yticks(ypos, systems)
    ax.set_xlim(0, totals[0])
    ax.set_xlabel(f"test events (of {totals[0]:,})")
    fig.legend(loc="outside upper center", ncol=3, frameon=False)
    _style(ax)
    return fig


@_print_size
def tuning_best_so_far(best_so_far: pd.DataFrame, baseline_macro_f1: float) -> Figure:
    """Best-so-far validation macro-F1 per trial for TPE and random search, plus raw scores."""
    fig = Figure(figsize=(COLUMN_IN, 2.4), layout="constrained")
    ax = fig.subplots()
    for sampler, color, name in (
        ("tpe", SIGNAL_COLOR, "TPE"),
        ("random", BACKGROUND_COLOR, "random search"),
    ):
        d = best_so_far[best_so_far["sampler"] == sampler].sort_values("trial")
        ax.plot(d["trial"], d["macro_f1"], "o", color=color, ms=3, alpha=0.3, lw=0)
        ax.step(d["trial"], d["best_so_far"], where="post", color=color, lw=1.6, label=name)
    ax.axhline(baseline_macro_f1, color=INK, ls="--", lw=1.0, label="baseline config")
    ax.set_ylim(baseline_macro_f1 - 0.02, None)
    ax.set_xlabel("trial")
    ax.set_ylabel("validation macro-F1")
    ax.legend(frameon=False, loc="lower right")
    _style(ax)
    return fig


@_print_size
def band_sweep(e1: dict) -> Figure:
    """Accuracy on decided events vs coverage as the review band widens, hybrid vs MLP."""
    rows = e1["per_band"]
    cov = [r["coverage"] for r in rows]
    fig = Figure(figsize=(COLUMN_IN, 3.4), layout="constrained")
    ax = fig.subplots()
    ax.plot(
        cov,
        [r["mlp_accuracy"] for r in rows],
        "o-",
        color=SIGNAL_COLOR,
        ms=4,
        lw=1.5,
        label="MLP confidence, same coverage",
    )
    ax.plot(
        cov,
        [r["accuracy"] for r in rows],
        "o-",
        color=BACKGROUND_COLOR,
        ms=4,
        lw=1.5,
        label="hybrid",
    )
    for r in rows:
        if r["frozen"]:
            ax.scatter(
                [r["coverage"]],
                [r["accuracy"]],
                s=90,
                facecolors="none",
                edgecolors=INK,
                linewidths=1.5,
                zorder=5,
                label="policy band 0.20 to 0.80 (h = 0.30)",
            )
        if any(abs(r["halfwidth"] - h) < 1e-9 for h in (0.0, 0.45)):
            # h = 0.30 is named by the circle's legend entry. h = 0 is at the right edge,
            # so its label runs leftwards; h = 0.45 is the leftmost point, so its label runs
            # rightwards under the nearly flat hybrid curve.
            offset, align = ((-4, -12), "right") if r["halfwidth"] == 0.0 else ((0, -12), "left")
            ax.annotate(
                f"h = {r['halfwidth']:.2f}",
                (r["coverage"], r["accuracy"]),
                xytext=offset,
                ha=align,
                textcoords="offset points",
                fontsize=7,
                color=INK,
            )
    seeds = e1["expert_vs_mlp"]["per_seed"]
    ax.scatter(
        [float(np.mean([s["coverage"] for s in seeds]))],
        [float(np.mean([s["accuracy"] for s in seeds]))],
        marker="s",
        s=40,
        color=INK,
        zorder=4,
        label="expert R1-R4",
    )
    ax.margins(y=0.12)
    ax.set_xlabel("coverage (share of events decided)")
    ax.set_ylabel("accuracy on decided (validation)")
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.0), borderaxespad=0.2)
    _style(ax)
    return fig


def architecture_grid(e2: dict, seed_std: float) -> Figure:
    """Validation macro-F1 against parameter count for plain and residual MLPs, with noise band."""
    configs = e2["configs"]
    fig = Figure(figsize=(8, 4.8), layout="constrained")
    ax = fig.subplots()
    base = next(c for c in configs if c["name"] == e2["baseline_config"])["macro_f1"]["mean"]
    ax.axhspan(
        base - 2 * seed_std,
        base + 2 * seed_std,
        color=INK,
        alpha=0.18,
        lw=0,
        label="baseline 2x32 +/- 2 seed std",
    )
    plain = [c for c in configs if c["kind"] == "plain"]
    depths = sorted({c["depth"] for c in plain})
    shades = _sequential(len(depths))
    markers = "osD^v"
    for i, depth in enumerate(depths):
        rows = sorted((c for c in plain if c["depth"] == depth), key=lambda c: c["width"])
        ax.errorbar(
            [c["n_parameters"] for c in rows],
            [c["macro_f1"]["mean"] for c in rows],
            yerr=[c["macro_f1"]["std"] for c in rows],
            color=shades[i],
            marker=markers[i % len(markers)],
            ms=4,
            lw=1.2,
            capsize=2,
            label=f"plain, depth {depth}",
        )
    res = [c for c in configs if c["kind"] == "residual"]
    if res:
        ax.errorbar(
            [c["n_parameters"] for c in res],
            [c["macro_f1"]["mean"] for c in res],
            yerr=[c["macro_f1"]["std"] for c in res],
            # INK and its own marker: the depth series already use the inferno range.
            color=INK,
            marker="X",
            ms=7,
            lw=0,
            elinewidth=1.2,
            capsize=2,
            label="residual",
        )
    ax.set_xscale("log")
    ax.set_xlabel("trainable parameters")
    ax.set_ylabel("validation macro-F1 (mean of 5 seeds)")
    fig.legend(frameon=False, fontsize=8, ncol=3, loc="outside upper center")
    _style(ax)
    return fig


def _sequential(n: int) -> list:
    """`n` ordered colours from inferno, trimmed so none is near-black or pale yellow."""
    cmap = matplotlib.colormaps[SEQUENTIAL_CMAP]
    return [cmap(v) for v in np.linspace(*SERIES_RANGE, n)]


def _text_color(rgba) -> str:
    """Black or white label, whichever contrasts more with the cell colour (relative luminance)."""
    r, g, b = (c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in to_rgb(rgba))
    luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return "black" if luminance > 0.18 else "white"


def expert_vs_oracle(probes: dict, e6: dict) -> Figure:
    """Accuracy on decided vs coverage: MLP confidence, oracles, expert variants and hybrids."""
    fig = Figure(figsize=(7.5, 5), layout="constrained")
    ax = fig.subplots()
    mlp = probes["p4_selective"]["baseline_mlp"]
    ax.plot(
        [r["target_coverage"] for r in mlp],
        [r["accuracy"] for r in mlp],
        color=SIGNAL_COLOR,
        lw=2,
        label="MLP confidence",
    )
    curves = probes["p5_oracle"]["curves"]
    styles = (
        ("2D mass x tau_pt", "-", 1.5, 1.0, "oracle: mass x tau_pt"),
        ("3D mass x tau_pt x PRI_met", "--", 1.5, 1.0, "oracle: + MET"),
        ("3D mass x tau_pt x PRI_lep_pt", ":", 1.0, 0.5, "oracle: + lepton pt"),
    )
    for key, ls, lw, alpha, label in styles:
        if key in curves:
            ax.plot(
                [r["val_coverage"] for r in curves[key]],
                [r["val_accuracy"] for r in curves[key]],
                color=INK,
                ls=ls,
                lw=lw,
                alpha=alpha,
                label=label,
            )
    for key, (dx, dy) in {"R1-R4": (-8, 6), "R1-R4+R5": (8, 4), "R1-R4+R5+R6": (8, -3)}.items():
        if key in e6["val"]:
            ax.scatter(
                e6["val"][key]["coverage"],
                e6["val"][key]["accuracy_on_decided"],
                color=BACKGROUND_COLOR,
                s=45,
                zorder=4,
            )
            ax.annotate(
                key,
                (e6["val"][key]["coverage"], e6["val"][key]["accuracy_on_decided"]),
                xytext=(dx, dy),
                textcoords="offset points",
                ha="right" if dx < 0 else "left",
                fontsize=8,
                color=INK,
                bbox={"fc": "white", "ec": "none", "alpha": 0.8, "pad": 1},
            )
        if key in e6["hybrid_val"]:
            ax.scatter(
                e6["hybrid_val"][key]["coverage"],
                e6["hybrid_val"][key]["accuracy_on_decided"],
                facecolors="white",
                edgecolors=BACKGROUND_COLOR,
                linewidths=1.8,
                s=45,
                zorder=4,
            )
    ax.scatter([], [], color=BACKGROUND_COLOR, s=45, label="expert alone")
    ax.scatter(
        [],
        [],
        facecolors="white",
        edgecolors=BACKGROUND_COLOR,
        linewidths=1.8,
        s=45,
        label="hybrid",
    )
    ax.set_xlim(0.35, 1.02)
    ax.set_xlabel("coverage (share of events decided)")
    ax.set_ylabel("accuracy on decided (validation)")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    _style(ax)
    return fig


FEATURE_METRICS = (
    ("macro_f1", "macro-F1"),
    ("accuracy", "accuracy"),
    ("roc_auc", "AUC"),
    ("coverage", "hybrid\ncoverage"),
    ("accuracy_on_decided", "hybrid acc.\non decided"),
    ("recall_star", "hybrid\nRecall*"),
)


def features_4_vs_30(e7: dict) -> Figure:
    """Grouped bars of six validation metrics for the 4-feature and 30-feature models."""
    summary = e7["summary"]
    fig = Figure(figsize=(9, 4.5), layout="constrained")
    ax = fig.subplots()
    x = np.arange(len(FEATURE_METRICS))
    width = 0.38
    for offset, key, color in (
        (-width / 2, "4 features", BACKGROUND_COLOR),
        (width / 2, "30 features", SIGNAL_COLOR),
    ):
        means = np.array([summary[key][m]["mean"] for m, _ in FEATURE_METRICS])
        stds = np.array([summary[key][m]["std"] for m, _ in FEATURE_METRICS])
        ax.bar(
            x + offset,
            means,
            width,
            yerr=stds,
            color=color,
            capsize=2,
            label=key,
            error_kw={"ecolor": INK, "lw": 1.0},
        )
        for xi, mu, sd in zip(x + offset, means, stds, strict=True):
            ax.text(xi, mu + sd + 0.012, f"{mu:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x, [label for _, label in FEATURE_METRICS])
    ax.set_ylim(0, 1)
    ax.set_ylabel("validation, mean of 10 seeds")
    ax.legend(frameon=False, loc="upper right", ncol=2)
    _style(ax)
    return fig


@_print_size
def feature_attribution(e8: dict, seed_std: float) -> Figure:
    """Add-one gains per extra column (left) and the greedy forward-selection curve (right)."""
    setup = e8["setup"]
    group_of = {f: g for g, cols in setup["groups"].items() for f in cols}
    groups = list(setup["groups"])
    palette = dict(zip(groups, _sequential(len(groups)), strict=False))
    # Neighbouring inferno shades are close, so each group also gets its own hatch.
    hatches = dict(zip(groups, ("", "//", "..", "xx", "\\\\", "++"), strict=False))
    rows = sorted(
        (
            (
                f,
                v["deltas"]["macro_f1"]["mean_delta"],
                v["deltas"]["macro_f1"]["std_delta"],
            )
            for f, v in e8["add_one"].items()
        ),
        key=lambda r: r[1],
    )  # ascending: barh draws the first row at the bottom, so the largest ends on top
    fig = Figure(figsize=(TEXT_IN, 4.6), layout="constrained")
    ax, bx = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1, 1.1]})
    y = np.arange(len(rows))
    ax.barh(
        y,
        [r[1] for r in rows],
        xerr=[r[2] for r in rows],
        color=[palette[group_of[r[0]]] for r in rows],
        hatch=[hatches[group_of[r[0]]] for r in rows],
        edgecolor="white",
        error_kw={"ecolor": INK, "lw": 1.0, "capsize": 2},
    )
    ax.set_yticks(y, [r[0] for r in rows])
    ax.axvline(
        setup["noise_factor"] * seed_std,
        color=INK,
        ls="--",
        lw=1.0,
    )
    handles = [
        Patch(facecolor=palette[g], hatch=hatches[g], edgecolor="white", label=g) for g in groups
    ]
    handles.append(
        Line2D([], [], color=INK, ls="--", lw=1.0, label=f"{setup['noise_factor']:g} x seed std")
    )
    ax.legend(handles=handles, frameon=False, loc="lower right")
    ax.set_xlabel("gain in validation macro-F1 over the 4 inputs")
    _style(ax)

    fwd = e8["forward"]
    ref4 = fwd["reference"]["4 features"]["macro_f1"]
    ref30 = fwd["reference"]["30 features"]["macro_f1"]
    steps = fwd["steps"]
    xs = np.arange(len(steps) + 1)
    bx.plot(
        xs,
        [ref4] + [s["macro_f1"] for s in steps],
        color=SIGNAL_COLOR,
        marker="o",
        lw=1.4,
    )
    bx.axhline(ref30, color=INK, ls="--", lw=1.0)
    bx.axhline(ref4, color=INK, ls=":", lw=1.0)
    bx.text(xs[-1], ref30, "30 features", ha="right", va="bottom", color=INK)
    bx.text(xs[-1], ref4, "4 features", ha="right", va="bottom", color=INK)
    bx.set_xticks(xs, ["4 features"] + [s["added"] for s in steps], rotation=35, ha="right")
    bx.set_ylabel("validation macro-F1 (mean of 3 seeds)")
    bx.set_title("forward selection (optimistic)", color=INK)
    _style(bx)
    return fig


@_print_size
def calibration(e10: dict) -> Figure:
    """Reliability of the baseline MLP (all seeds pooled) with the frozen band shaded."""
    rows = [r for r in e10["reliability_pooled"] if r["n"]]
    low, high = e10["setup"]["band"]
    m = e10["mean"]
    fig = Figure(figsize=(COLUMN_IN, 3.1), layout="constrained")
    ax = fig.subplots()
    for i, (lo, hi) in enumerate(((0.0, low), (high, 1.0))):
        ax.axvspan(
            lo,
            hi,
            color=INK,
            alpha=0.08,
            lw=0,
            label=f"p <= {low:.2f} or p >= {high:.2f}" if i == 0 else None,
        )
    ax.plot([0, 1], [0, 1], color=INK, ls="--", lw=1.0, label="perfect calibration")
    ax.plot(
        [r["mean_p"] for r in rows],
        [r["signal_fraction"] for r in rows],
        "o-",
        color=SIGNAL_COLOR,
        label="baseline MLP, validation",
    )
    ax.text(
        0.98,
        0.04,
        f"ECE {m['raw']['ece_width']:.3f}\ntemperature {m['fitted_temperature']:.3f}\n"
        f"accuracy outside\nthe band {m['raw']['band_accuracy']:.3f}\n"
        f"({m['raw']['band_fraction']:.1%} of events)",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=7,
        color=INK,
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("mean predicted p in bin")
    ax.set_ylabel("signal fraction in bin")
    ax.legend(frameon=False, loc="upper left")
    _style(ax)
    return fig


@_print_size
def data_scaling(e11: dict) -> Figure:
    """Val macro-F1 and AUC against training-set size: MLP (mean +- std), HGB, best k-NN."""
    s = e11["setup"]
    sizes = [s["sizes"][k] for k in e11["mlp"]]
    fig = Figure(figsize=(0.75 * TEXT_IN, 2.5), layout="constrained")
    axes = fig.subplots(1, 2)
    for ax, key, name in zip(axes, ("macro_f1", "roc_auc"), ("macro-F1", "ROC AUC"), strict=True):
        ax.errorbar(
            sizes,
            [v[key]["mean"] for v in e11["mlp"].values()],
            yerr=[v[key]["std"] for v in e11["mlp"].values()],
            fmt="o-",
            color=SIGNAL_COLOR,
            ms=4,
            lw=1.5,
            capsize=2,
            label=f"MLP (seeds {s['mlp_seeds'][0]} to {s['mlp_seeds'][-1]})",
        )
        ax.plot(
            [s["sizes"][k] for k in e11["hgb"]],
            [v[key] for v in e11["hgb"].values()],
            "s-",
            color=BACKGROUND_COLOR,
            ms=4,
            lw=1.5,
            label="HGB",
        )
        best = max(e11["knn"].items(), key=lambda kv: kv[1][key])
        ax.scatter(
            [s["sizes"]["all"]],
            [best[1][key]],
            marker="D",
            color=INK,
            zorder=4,
            label=f"k-NN, best k = {best[0]}",
        )
        ax.axvline(s["n_train_frozen"], color=INK, ls=":", lw=1.0)
        ax.text(
            s["n_train_frozen"],
            1.0,
            f" {s['n_train_frozen']:,} (training split)",
            transform=ax.get_xaxis_transform(),
            ha="left",
            va="top",
            fontsize=7,
            color=INK,
        )
        ax.set_xscale("log")
        ax.set_xlabel("training events")
        ax.set_ylabel(f"validation {name}")
        _style(ax)
    axes[0].legend(frameon=False, loc="lower right")
    return fig


@_print_size
def threshold_sweep(e12: dict) -> Figure:
    """MLP (top) and hybrid (bottom) scores against the class threshold, seed means."""
    pts = e12["curve"]
    t = [r["threshold"] for r in pts]
    marks = e12["marks"]
    fig = Figure(figsize=(COLUMN_IN, 4.6), layout="constrained")
    ax, bx = fig.subplots(2, 1, sharex=True)
    # Five shades, one per quantity. Neighbouring shades are given to different panels so
    # the three lines that share a panel sit far apart on inferno; markers separate them too.
    s0, s1, s2, s3, s4 = _sequential(5)
    styles = iter(((s1, "o"), (s3, "s"), (s0, "o"), (s2, "s"), (s4, "^")))
    for a, keys in (
        (ax, (("macro_f1", "MLP macro-F1"), ("accuracy", "MLP accuracy"))),
        (
            bx,
            (
                ("coverage", "hybrid coverage"),
                ("accuracy_on_decided", "hybrid accuracy on decided"),
                ("recall_star", "hybrid Recall*"),
            ),
        ),
    ):
        for (key, name), (color, marker) in zip(keys, styles, strict=False):
            y = np.array([r[key] for r in pts])
            a.plot(t, y, color=color, marker=marker, ms=3.5, markevery=6, label=name)
            if f"{key}_std" in pts[0]:
                sd = np.array([r[f"{key}_std"] for r in pts])
                a.fill_between(t, y - sd, y + sd, color=color, alpha=0.2, lw=0)
        for name, style in (("brief", "-"), ("macro_f1_optimum", "--"), ("prior_shift", ":")):
            a.axvline(marks[name], color=INK, ls=style, lw=1.0)
        a.legend(frameon=False, loc="lower left")
        _style(a)
    # Room under the Recall* curve for the legend.
    bx.set_ylim(0.0, 0.95)
    mark_handles = [
        Line2D([], [], color=INK, ls="-", lw=1.0, label="t = 0.50 (results table)"),
        Line2D(
            [],
            [],
            color=INK,
            ls="--",
            lw=1.0,
            label=f"macro-F1 optimum t = {marks['macro_f1_optimum']:.2f} (on validation)",
        ),
        Line2D(
            [],
            [],
            color=INK,
            ls=":",
            lw=1.0,
            label=f"prior shift 1/(1+w) = {marks['prior_shift']:.3f} (class weighting)",
        ),
    ]
    fig.legend(handles=mark_handles, loc="outside upper center", ncol=1, frameon=False)
    ax.set_ylabel("validation score")
    bx.set_ylabel("validation score")
    bx.set_xlabel("class threshold t (MLP class is p >= t)")
    return fig
