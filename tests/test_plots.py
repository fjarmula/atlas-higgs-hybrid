import numpy as np
import pandas as pd

from atlas_hybrid import plots

FEATURES = ["PRI_tau_pt", "PRI_lep_pt", "PRI_met", "DER_mass_vis"]


def _train(n: int = 3000) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    label = rng.integers(0, 2, n)
    frame = {f: rng.gamma(2.0, 30.0, n) + 20 * label for f in FEATURES}
    return pd.DataFrame({**frame, "label": label})


def test_feature_distributions_has_one_panel_per_feature():
    fig = plots.feature_distributions(_train(), FEATURES)
    assert len(fig.axes) == 4


def test_signal_fraction_map_has_map_and_colorbar():
    fig = plots.signal_fraction_map(_train(), "DER_mass_vis", "PRI_tau_pt", bins=5)
    assert len(fig.axes) == 2  # map + colorbar


def test_signal_fraction_map_masks_sparse_cells():
    fig = plots.signal_fraction_map(_train(200), "DER_mass_vis", "PRI_tau_pt", bins=10)
    mesh = fig.axes[0].collections[0]
    assert np.ma.getmaskarray(mesh.get_array()).all()  # 200/100 cells: all under 30


def test_loss_curves_has_two_lines_and_best_epoch_marker():
    history = pd.DataFrame(
        {
            "epoch": [1, 2, 3, 4],
            "train_loss": [0.6, 0.5, 0.45, 0.4],
            "val_loss": [0.6, 0.5, 0.48, 0.5],
        }
    )
    fig = plots.loss_curves(history, best_epoch=3)
    assert len(fig.axes) == 1
    assert len(fig.axes[0].lines) == 3  # train, val, vline


def test_outcome_bars_one_bar_segment_per_system_and_outcome():
    counts = {
        "A": {"correct": 6, "incorrect": 2, "review": 2},
        "B": {"correct": 5, "incorrect": 5, "review": 0},
    }
    fig = plots.outcome_bars(counts)
    ax = fig.axes[0]
    assert len(ax.patches) == 6
    assert [t.get_text() for t in ax.get_yticklabels()] == ["A", "B"]


def test_tuning_best_so_far_has_step_line_and_dots_per_sampler_plus_baseline():
    rows = [(s, t, 0.73 + 0.001 * t, 0.73 + 0.001 * t) for s in ("tpe", "random") for t in range(5)]
    df = pd.DataFrame(rows, columns=["sampler", "trial", "macro_f1", "best_so_far"])
    fig = plots.tuning_best_so_far(df, 0.73)
    ax = fig.axes[0]
    assert len(fig.axes) == 1
    assert len(ax.lines) == 5  # 2 dot series, 2 step lines, baseline
    assert ax.get_ylim()[0] == 0.73 - 0.02


def _e1() -> dict:
    rows = [
        {
            "halfwidth": h,
            "coverage": 0.95 - h,
            "accuracy": 0.78 + h / 10,
            "mlp_accuracy": 0.79 + h / 10,
            "frozen": h == 0.3,
        }
        for h in (0.0, 0.15, 0.3, 0.45)
    ]
    seeds = [{"coverage": 0.6, "accuracy": 0.8}, {"coverage": 0.62, "accuracy": 0.82}]
    return {"per_band": rows, "expert_vs_mlp": {"per_seed": seeds}}


def test_band_sweep_marks_frozen_band_and_expert_point():
    fig = plots.band_sweep(_e1())
    ax = fig.axes[0]
    labels = [t.get_text() for t in ax.get_legend().get_texts()]
    assert "policy band 0.20 to 0.80 (h = 0.30)" in labels
    assert "expert R1-R4" in labels
    assert len(ax.lines) == 2


def _stat(mean: float) -> dict:
    return {"mean": mean, "std": 0.003, "min": mean - 0.005, "max": mean + 0.005}


def test_architecture_grid_has_line_per_depth_and_residual_series():
    configs = [
        {
            "name": f"plain {d}x{w}",
            "kind": "plain",
            "depth": d,
            "width": w,
            "n_parameters": d * w * w,
            "macro_f1": _stat(0.74),
        }
        for d in (1, 2)
        for w in (16, 32)
    ]
    configs.append(
        {
            "name": "residual 2x64",
            "kind": "residual",
            "depth": 2,
            "width": 64,
            "n_parameters": 9000,
            "macro_f1": _stat(0.75),
        }
    )
    fig = plots.architecture_grid({"configs": configs, "baseline_config": "plain 2x32"}, 0.0027)
    ax = fig.axes[0]
    assert ax.get_xscale() == "log"
    assert len(ax.containers) == 3  # depth 1, depth 2, residual
    assert len(ax.patches) == 1  # baseline band


def test_expert_vs_oracle_draws_curves_and_expert_hybrid_points():
    curve = [
        {"val_coverage": 0.4, "val_accuracy": 0.9},
        {"val_coverage": 0.9, "val_accuracy": 0.8},
    ]
    probes = {
        "p4_selective": {
            "baseline_mlp": [
                {"target_coverage": 0.4, "accuracy": 0.92},
                {"target_coverage": 0.9, "accuracy": 0.82},
            ]
        },
        "p5_oracle": {
            "curves": {
                "2D mass x tau_pt": curve,
                "3D mass x tau_pt x PRI_met": curve,
                "3D mass x tau_pt x PRI_lep_pt": curve,
            }
        },
    }
    point = {"coverage": 0.6, "accuracy_on_decided": 0.81}
    keys = ("R1-R4", "R1-R4+R5", "R1-R4+R5+R6")
    e6 = {"val": dict.fromkeys(keys, point), "hybrid_val": dict.fromkeys(keys, point)}
    ax = plots.expert_vs_oracle(probes, e6).axes[0]
    assert len(ax.lines) == 4  # MLP + three oracle curves
    assert ax.get_xlim()[0] == 0.35
    assert sum(len(c.get_offsets()) for c in ax.collections) == 6  # 3 expert + 3 hybrid


def test_features_4_vs_30_draws_two_bars_for_each_of_six_metrics():
    metrics = ("macro_f1", "accuracy", "roc_auc", "coverage", "accuracy_on_decided", "recall_star")
    summary = {
        "4 features": {m: _stat(0.6) for m in metrics},
        "30 features": {m: _stat(0.7) for m in metrics},
    }
    ax = plots.features_4_vs_30({"summary": summary}).axes[0]
    assert len(ax.containers) == 4  # two bar sets, two error-bar sets
    assert len(ax.patches) == 12
    assert ax.get_ylim() == (0.0, 1.0)


def test_feature_attribution_has_two_panels_and_one_bar_per_extra():
    def row(d: float) -> dict:
        return {"deltas": {"macro_f1": {"mean_delta": d, "std_delta": 0.002}}}

    e8 = {
        "setup": {"groups": {"mass": ["a", "b"], "jets": ["c", "d"]}, "noise_factor": 2.0},
        "add_one": {"a": row(0.03), "b": row(0.01), "c": row(0.0), "d": row(-0.01)},
        "forward": {
            "reference": {"4 features": {"macro_f1": 0.73}, "30 features": {"macro_f1": 0.80}},
            "steps": [{"added": "a", "macro_f1": 0.76}, {"added": "c", "macro_f1": 0.78}],
        },
    }
    fig = plots.feature_attribution(e8, 0.002)
    assert len(fig.axes) == 2
    assert len(fig.axes[0].patches) == 4


def test_sequential_shades_avoid_extremes() -> None:
    shades = plots._sequential(5)
    assert len(shades) == 5
    assert all(0.1 < sum(c[:3]) / 3 < 0.9 for c in shades)


def test_text_color_contrasts_with_cell() -> None:
    assert plots._text_color((0.0, 0.0, 0.0, 1.0)) == "white"
    assert plots._text_color((1.0, 1.0, 1.0, 1.0)) == "black"


def test_calibration_plots_reliability_and_shades_band():
    rel = [{"n": n, "mean_p": m, "signal_fraction": m} for n, m in ((5, 0.1), (0, None), (5, 0.9))]
    raw = {"ece_width": 0.01, "band_accuracy": 0.9, "band_fraction": 0.5}
    e10 = {
        "setup": {"band": [0.2, 0.8]},
        "mean": {"fitted_temperature": 1.0, "raw": raw},
        "reliability_pooled": rel,
    }
    ax = plots.calibration(e10).axes[0]
    assert len(ax.lines[1].get_xdata()) == 2  # empty bin skipped


def test_data_scaling_two_panels_with_all_three_models():
    score = {"macro_f1": 0.7, "roc_auc": 0.8}
    e11 = {
        "setup": {
            "sizes": {"10": 10, "20": 20, "all": 50},
            "mlp_seeds": [0, 1],
            "n_train_frozen": 20,
        },
        "mlp": {k: {m: {"mean": 0.7, "std": 0.01} for m in score} for k in ("10", "20")},
        "hgb": {k: score for k in ("10", "20", "all")},
        "knn": {"5": score},
    }
    fig = plots.data_scaling(e11)
    assert len(fig.axes) == 2
    assert len(fig.axes[0].get_legend().get_texts()) == 3


def test_threshold_sweep_marks_three_thresholds():
    keys = ("macro_f1", "accuracy", "coverage", "accuracy_on_decided", "recall_star")
    curve = [
        {"threshold": t, **dict.fromkeys(keys, 0.5), "macro_f1_std": 0.01} for t in (0.4, 0.5, 0.6)
    ]
    marks = {"brief": 0.5, "macro_f1_optimum": 0.4, "prior_shift": 0.34}
    fig = plots.threshold_sweep({"curve": curve, "marks": marks})
    top, bottom = fig.axes
    assert len(top.lines) == 2 + 3 and len(bottom.lines) == 3 + 3
