"""Typed, read-only view of `configs/*.toml`."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

from atlas_hybrid.experiments.common import ExperimentsConfig
from atlas_hybrid.expert import ExpertConfig, FactSpec, Rule
from atlas_hybrid.mlp import MLPConfig, TrainConfig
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


def _variants(sub: dict, expert: ExpertConfig) -> tuple[tuple[str, ExpertConfig], ...]:
    """Each variant is the frozen rules plus the named extra rules, over the section's facts."""
    facts, extra = _facts(sub["facts"]), {r.id: r for r in _rules(sub["rules"])}
    return tuple(
        (
            "+".join(["R1-R4", *ids]),
            ExpertConfig(facts=facts, rules=expert.rules + tuple(extra[i] for i in ids)),
        )
        for ids in sub["variants"]
    )


def _experiments(raw: dict, expert: ExpertConfig) -> ExperimentsConfig:
    """`[experiments]`; E6 and E9 variants are the frozen rules plus named extra rules; E8,
    E11, E12 and E15 settings come from their own `[experiments.e<n>]` tables."""
    section = dict(raw)
    e6 = section.pop("e6", None)
    e8 = section.pop("e8", {})
    e9 = section.pop("e9", None)
    e11 = section.pop("e11", {})
    e12 = section.pop("e12", {})
    e15 = section.pop("e15", {})
    extra: dict = {}
    if e8:
        extra |= {
            "attribution_seeds": tuple(e8["seeds"]),
            "forward_seeds": tuple(e8["forward_seeds"]),
            "forward_steps": e8["forward_steps"],
            "feature_groups": tuple((k, tuple(v)) for k, v in e8["groups"].items()),
        }
    if e9:
        extra |= {"e9_feature": e9["feature"], "e9_variants": _variants(e9, expert)}
    if e11:
        extra |= {
            "scaling_sizes": tuple(e11["sizes"]),
            "scaling_seeds": tuple(e11["seeds"]),
            "scaling_knn_k": tuple(e11["knn_k"]),
        }
    if e12:
        extra |= {"threshold_range": tuple(e12["range"]), "threshold_step": e12["step"]}
    if e15:
        extra |= {"bayes_nn_sizes": tuple(e15["nn_sizes"]), "bayes_knn_k": tuple(e15["knn_k"])}
    return ExperimentsConfig(
        **{k: tuple(v) if isinstance(v, list) else v for k, v in section.items()},
        expert_variants=_variants(e6, expert) if e6 else (),
        **extra,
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
