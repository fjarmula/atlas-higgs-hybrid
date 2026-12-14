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
