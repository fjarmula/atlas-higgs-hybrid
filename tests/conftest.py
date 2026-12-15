from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from atlas_hybrid.config import Config, DataConfig, SplitConfig
from atlas_hybrid.experiments.common import ExperimentInputs, ExperimentsConfig
from atlas_hybrid.expert import ExpertConfig, FactSpec, Rule
from atlas_hybrid.mlp import MLPConfig, TrainConfig
from atlas_hybrid.tuning import TuningConfig

FEATURES = ("PRI_tau_pt", "PRI_lep_pt", "PRI_met", "DER_mass_vis")
EXCLUDED = ("EventId", "Weight", "KaggleWeight", "KaggleSet", "Label")


def make_raw(n=600, signal_frac=0.3, seed=0):
    rng = np.random.default_rng(seed)
    raw = pd.DataFrame(rng.uniform(1.0, 200.0, size=(n, len(FEATURES))), columns=list(FEATURES))
    raw.insert(0, "EventId", np.arange(100000, 100000 + n))
    n_sig = round(signal_frac * n)
    raw["Label"] = ["s"] * n_sig + ["b"] * (n - n_sig)
    raw["KaggleSet"] = rng.choice(["t", "b", "v"], size=n, p=[0.6, 0.2, 0.2])
    raw["Weight"] = rng.uniform(0.001, 1.0, size=n)
    raw["KaggleWeight"] = rng.uniform(0.001, 1.0, size=n)
    return raw.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def make_config(n_events=100, seed=7):
    data = DataConfig(
        url="https://example.invalid/x.csv.gz",
        adler32="00000001",
        raw_path=Path("/nonexistent/raw.csv.gz"),
        processed_path=Path("/nonexistent/events.csv"),
        partition="t",
        n_events=n_events,
        features=FEATURES,
        excluded=EXCLUDED,
        missing_value=-999.0,
    )
    return Config(
        seed=seed,
        root=Path("/nonexistent"),
        data=data,
        split=SplitConfig(0.6, 0.2, 0.2),
        train=TrainConfig(max_epochs=5, patience=2),
        baseline=MLPConfig(hidden=(8,)),
        expert=ExpertConfig(
            facts=(FactSpec("DER_mass_vis", (0.3, 0.7), ("LOW", None, "HIGH")),),
            rules=(
                Rule("R1", ("DER_mass_vis:LOW",), 1, "test"),
                Rule("R2", ("DER_mass_vis:HIGH",), 0, "test"),
            ),
        ),
        tuning=make_tuning(),
    )


def make_tuning(n_trials=4):
    return TuningConfig(
        n_trials=n_trials,
        depth=(1, 2),
        width=(4, 16),
        dropout=(0.0, 0.3),
        lr=(1e-4, 1e-2),
        batch_size=(16, 32),
        weight_decay=(1e-6, 1e-3),
    )


def small_expert(feature="f0", quantiles=(0.3, 0.7), high_class=1, levels=None):
    """Two-rule expert on one feature: the top level predicts `high_class`, the bottom level
    the other class. The default levels leave the middle interval unnamed (uncertain)."""
    levels = levels or (("LOW", None, "HIGH") if len(quantiles) == 2 else ("low", "high"))
    low, high = levels[0], levels[-1]
    return ExpertConfig(
        facts=(FactSpec(feature, quantiles, levels),),
        rules=(
            Rule("R1", (f"{feature}:{high}",), high_class, "test"),
            Rule("R2", (f"{feature}:{low}",), 1 - high_class, "test"),
        ),
    )


def make_inputs(train, val, **overrides):
    """ExperimentInputs with the defaults the experiment tests share; pass only what differs."""
    base = dict(
        test=None,
        full=None,
        full_cols=(),
        features=("f0", "f1"),
        label="label",
        baseline=MLPConfig(hidden=(4,)),
        train_cfg=TrainConfig(3, 2),
        expert=None,
        seed=42,
        cfg=ExperimentsConfig(workers=1),
    )
    return ExperimentInputs(train=train, val=val, **{**base, **overrides})


@pytest.fixture
def raw():
    return make_raw()


@pytest.fixture
def cfg():
    return make_config()
