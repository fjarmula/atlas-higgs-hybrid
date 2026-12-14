import numpy as np
import pandas as pd
import pytest

from atlas_hybrid import mlp
from atlas_hybrid.experiments import e2_arch
from atlas_hybrid.experiments.common import ExperimentInputs, ExperimentsConfig


def _cfg(**kw):
    base = dict(
        arch_depths=(1, 2),
        arch_widths=(2, 4),
        residual_depths=(2,),
        residual_widths=(4,),
        arch_seeds=(0, 1),
        workers=1,
    )
    return ExperimentsConfig(**{**base, **kw})


def _inputs(cfg, hidden=(4, 4)):
    rng = np.random.default_rng(0)

    def frame(n):
        x = rng.normal(size=(n, 3))
        y = (x[:, 0] + rng.normal(0, 0.5, n) > 0).astype(int)
        return pd.DataFrame({"a": x[:, 0], "b": x[:, 1], "c": x[:, 2], "Label": y})

    return ExperimentInputs(
        train=frame(80),
        val=frame(40),
        test=None,
        full=None,
        full_cols=(),
        features=("a", "b", "c"),
        label="Label",
        split="split",
        baseline=mlp.MLPConfig(hidden=hidden),
        train_cfg=mlp.TrainConfig(3, 2),
        expert=None,
        seed=0,
        cfg=cfg,
    )


def test_grid_names_and_builders():
    g = e2_arch.grid_configs(mlp.MLPConfig(hidden=(4, 4), dropout=0.1), _cfg())
    assert [x.name for x in g] == [
        "plain 1x2",
        "plain 1x4",
        "plain 2x2",
        "plain 2x4",
        "residual 2x4",
    ]
    assert g[-1].build is mlp.build_residual_mlp
    assert g[0].model_cfg.hidden == (2,) and g[0].model_cfg.dropout == 0.1


def test_baseline_name_raises_when_absent():
    g = e2_arch.grid_configs(mlp.MLPConfig(hidden=(9, 9)), _cfg())
    with pytest.raises(ValueError, match="not in the plain grid"):
        e2_arch.baseline_name(g, mlp.MLPConfig(hidden=(9, 9)))


def test_select_best_tie_breaks():
    def row(name, f1, p):
        return {"name": name, "n_parameters": p, "macro_f1": {"mean": f1}}

    rows = [row("b", 0.8, 10), row("a", 0.8, 10), row("c", 0.8, 5), row("d", 0.7, 1)]
    assert e2_arch.select_best(rows)["name"] == "c"
    assert e2_arch.select_best(rows[:2])["name"] == "a"


def test_run_and_render():
    res = e2_arch.run(_inputs(_cfg()))
    assert res["n_configs"] == 5 and len(res["configs"]) == 5
    base = next(r for r in res["configs"] if r["name"] == "plain 2x4")
    assert base["vs_baseline"]["macro_f1"]["mean_delta"] == 0.0
    assert res["range_macro_f1"]["range"] >= 0
    md = e2_arch.render(res)
    assert md.startswith("# E2 Architecture grid")
    assert "optimistic" in md and "w=4" in md


def test_run_is_deterministic():
    a = e2_arch.run(_inputs(_cfg()))
    b = e2_arch.run(_inputs(_cfg()))
    assert a == b
