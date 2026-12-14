"""Typed, read-only view of `configs/*.toml`."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

from atlas_hybrid.experiments.common import ExperimentsConfig
from atlas_hybrid.mlp import MLPConfig, TrainConfig
from atlas_hybrid.rules import ExpertConfig, FactSpec, Rule
from atlas_hybrid.study import StudyConfig
from atlas_hybrid.tuning import TuningConfig

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "default.toml"


@dataclass(frozen=True)
class DataConfig:
    url: str
    adler32: str
    raw_path: Path
    processed_path: Path
    partition: str
    n_events: int
    features: tuple[str, ...]
    excluded: tuple[str, ...]
    missing_value: float


@dataclass(frozen=True)
class SplitConfig:
    train: float
    val: float
    test: float

    def __post_init__(self) -> None:
        if abs(self.train + self.val + self.test - 1.0) > 1e-9:
            raise ValueError("split fractions must sum to 1")


@dataclass(frozen=True)
class Config:
    seed: int
    root: Path
    data: DataConfig
    split: SplitConfig
    train: TrainConfig
    baseline: MLPConfig
    expert: ExpertConfig
    tuning: TuningConfig
    study: StudyConfig = StudyConfig()
    experiments: ExperimentsConfig = ExperimentsConfig()


def _facts(section: list[dict]) -> tuple[FactSpec, ...]:
    return tuple(
        FactSpec(f["feature"], tuple(f["quantiles"]), tuple(lv or None for lv in f["levels"]))
        for f in section
    )


def _rules(section: list[dict]) -> tuple[Rule, ...]:
    return tuple(Rule(r["id"], tuple(r["if"]), r["then"], r["reason"]) for r in section)


def _experiments(raw: dict, expert: ExpertConfig) -> ExperimentsConfig:
    """`[experiments]`; the E6 variants are the frozen rules plus named extra rules."""
    section = dict(raw)
    e6 = section.pop("e6", None)
    variants: tuple[tuple[str, ExpertConfig], ...] = ()
    if e6:
        facts, extra = _facts(e6["facts"]), {r.id: r for r in _rules(e6["rules"])}
        variants = tuple(
            (
                "+".join(["R1-R4", *ids]),
                ExpertConfig(facts=facts, rules=expert.rules + tuple(extra[i] for i in ids)),
            )
            for ids in e6["variants"]
        )
    return ExperimentsConfig(
        **{k: tuple(v) if isinstance(v, list) else v for k, v in section.items()},
        expert_variants=variants,
    )


def load_config(path: Path = DEFAULT_CONFIG) -> Config:
    """Read a TOML config. Relative paths in it resolve against the repo root."""
    raw = tomllib.loads(path.read_text())
    root = path.resolve().parents[1]
    d = raw["data"]
    data = DataConfig(
        url=d["url"],
        adler32=d["adler32"],
        raw_path=root / d["raw_path"],
        processed_path=root / d["processed_path"],
        partition=d["partition"],
        n_events=d["n_events"],
        features=tuple(d["features"]),
        excluded=tuple(d["excluded"]),
        missing_value=d["missing_value"],
    )
    overlap = set(data.features) & set(data.excluded)
    if overlap:
        raise ValueError(f"excluded columns used as features: {sorted(overlap)}")
    base = dict(raw["mlp"]["baseline"])
    base["hidden"] = tuple(base["hidden"])
    expert = ExpertConfig(
        facts=_facts(raw["expert"]["facts"]), rules=_rules(raw["expert"]["rules"])
    )
    t = raw["tuning"]
    tuning = TuningConfig(
        n_trials=t["n_trials"],
        **{k: tuple(t[k]) for k in ("depth", "width", "dropout", "lr", "batch_size")},
        weight_decay=tuple(t["weight_decay"]),
    )
    study = StudyConfig(
        **{k: tuple(v) if isinstance(v, list) else v for k, v in raw.get("study", {}).items()}
    )
    return Config(
        seed=raw["seed"],
        root=root,
        data=data,
        split=SplitConfig(**raw["split"]),
        train=TrainConfig(**raw["train"]),
        baseline=MLPConfig(**base),
        expert=expert,
        tuning=tuning,
        study=study,
        experiments=_experiments(raw.get("experiments", {}), expert),
    )
