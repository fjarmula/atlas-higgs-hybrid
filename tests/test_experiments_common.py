import numpy as np
import pytest

from atlas_hybrid.config import load_config
from atlas_hybrid.experiments.common import (
    ExperimentsConfig,
    SeedTask,
    paired_delta,
    run_tasks,
    seed_rows,
    summarize,
    verdict,
)
from atlas_hybrid.mlp import MLPConfig, TrainConfig


def _tasks(seeds=(0, 1)):
    rng = np.random.default_rng(0)
    x = rng.normal(size=(120, 3)).astype(np.float32)
    y = (x[:, 0] + rng.normal(0, 0.5, 120) > 0).astype(int)
    return [
        SeedTask(x, y, x, y, MLPConfig(hidden=(4,)), TrainConfig(3, 2), s, extra=(("t", x),))
        for s in seeds
    ], y


def test_run_tasks_same_numbers_in_process_and_in_workers():
    tasks, _ = _tasks()
    a, b = run_tasks(tasks, workers=1), run_tasks(tasks, workers=2)
    assert [r.seed for r in a] == [0, 1]
    for ra, rb in zip(a, b, strict=True):
        assert np.array_equal(ra.p_val, rb.p_val)
        assert np.array_equal(ra.p_extra["t"], rb.p_extra["t"])


def test_seed_rows_and_summary():
    tasks, y = _tasks()
    rows = seed_rows(run_tasks(tasks, workers=1), y)
    assert {"seed", "macro_f1", "roc_auc", "predicted_signal"} <= set(rows[0])
    s = summarize(rows)
    assert s["macro_f1"]["min"] <= s["macro_f1"]["mean"] <= s["macro_f1"]["max"]


def test_paired_delta_and_verdict():
    cfg = ExperimentsConfig(seed_std=0.0027, noise_factor=2.0)
    a = [{"seed": s, "m": 0.75 + 0.001 * s} for s in range(4)]
    b = [{"seed": s, "m": 0.74 + 0.001 * s} for s in range(4)]
    d = paired_delta(a, b, "m", cfg)
    assert d["mean_delta"] == pytest.approx(0.01)
    assert d["std_delta"] == pytest.approx(0.0, abs=1e-12)
    assert d["verdict"] == "outside noise"
    assert verdict(0.005, cfg) == "inside noise"
    with pytest.raises(ValueError, match="same seeds"):
        paired_delta(a, b[:2], "m", cfg)


def test_default_config_experiments_section():
    cfg = load_config()
    e = cfg.experiments
    assert e.seed_std == pytest.approx(0.0027)
    names = [n for n, _ in e.expert_variants]
    assert names == ["R1-R4+R5", "R1-R4+R5+R6"]
    for _, variant in e.expert_variants:
        assert variant.rules[:4] == cfg.expert.rules  # R1 to R4 unchanged (D35)
