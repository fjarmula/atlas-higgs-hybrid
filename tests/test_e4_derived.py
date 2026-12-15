import numpy as np
import pandas as pd
import pytest
from conftest import make_inputs, small_expert

from atlas_hybrid.experiments import e4_derived as e4
from atlas_hybrid.experiments.common import ExperimentsConfig

FEATURES = e4.BRIEF


def _frame(n=120, seed=0):
    rng = np.random.default_rng(seed)
    f = pd.DataFrame(rng.uniform(1, 100, size=(n, 4)), columns=list(FEATURES))
    f["Label"] = (f[e4.MASS] + rng.normal(0, 20, n) > 50).astype(int)
    return f


def test_derived_frame_columns_values_and_nan():
    f = _frame(5)
    f.loc[0, e4.MET] = np.nan
    f.loc[1, e4.TAU] = np.nan
    d = e4.derived_frame(f)
    assert set(f.columns) <= set(d.columns)
    assert "log1p_PRI_met" not in f.columns  # the input is not modified
    assert d.loc[2, "log1p_PRI_met"] == pytest.approx(np.log1p(f.loc[2, e4.MET]))
    assert d.loc[2, "log_tau_lep_ratio"] == pytest.approx(
        np.log(f.loc[2, e4.TAU] / f.loc[2, e4.LEP])
    )
    assert d.loc[2, "log1p_pt_sum"] == pytest.approx(np.log1p(f.loc[2, e4.TAU] + f.loc[2, e4.LEP]))
    assert np.isnan(d.loc[0, "log1p_PRI_met"])
    assert np.isnan(d.loc[1, "log_tau_lep_ratio"]) and np.isnan(d.loc[1, "log1p_pt_sum"])


def test_variant_columns_and_selection():
    cols = e4.variant_columns(FEATURES)
    assert [len(c) for c in cols.values()] == [4, 4, 6, 10]
    rows = [
        {"variant": "raw", "val": {"macro_f1": {"mean": 0.9}}},
        {"variant": "a", "val": {"macro_f1": {"mean": 0.5}}},
        {"variant": "b", "val": {"macro_f1": {"mean": 0.6}}},
    ]
    assert e4.select_variant(rows) == "b"


def test_run_and_render_small():
    inputs = make_inputs(
        _frame(120, 0),
        _frame(60, 1),
        test=_frame(60, 2),
        features=FEATURES,
        label="Label",
        expert=small_expert(e4.MASS),
        cfg=ExperimentsConfig(seeds=(0, 1), workers=1),
    )
    res = e4.run(inputs)
    assert [v["variant"] for v in res["variants"]] == list(e4.variant_columns(FEATURES))
    assert "delta_macro_f1" not in res["variants"][0]
    assert res["selected"]["variant"] != "raw"
    assert [r["variant"] for r in res["test"]["rows"]] == ["raw", res["selected"]["variant"]]
    assert res["test"]["test_note"].startswith("test scored once")
    md = e4.render(res)
    assert md.startswith("# E4 ") and "raw+log1p+ratio+sum" in md
