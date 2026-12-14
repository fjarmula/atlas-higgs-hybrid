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
