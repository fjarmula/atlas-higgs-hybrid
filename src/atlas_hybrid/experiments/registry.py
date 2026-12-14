"""Registry of the C5c experiments E1 to E9 (PLAN C5b and C6c). One module per experiment,
each with `run(inputs) -> dict` and `render(results) -> str`; the cli writes the files."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from atlas_hybrid.experiments import (
    e1_band,
    e2_arch,
    e3_ensemble,
    e4_derived,
    e5_weighting,
    e6_rules,
    e7_full,
    e8_attribution,
    e9_expert_extra,
)
from atlas_hybrid.experiments.common import ExperimentInputs


@dataclass(frozen=True)
class Spec:
    name: str
    run: Callable[[ExperimentInputs], dict]
    render: Callable[[dict], str]
    # Approved variant rows (D33 to D35, E7) may score test once, after selection on val.
    scores_test: bool = False
    needs_full: bool = False


REGISTRY: dict[str, Spec] = {
    s.name: s
    for s in (
        Spec("e1", e1_band.run, e1_band.render),
        Spec("e2", e2_arch.run, e2_arch.render),
        Spec("e3", e3_ensemble.run, e3_ensemble.render),
        Spec("e4", e4_derived.run, e4_derived.render, scores_test=True),
        Spec("e5", e5_weighting.run, e5_weighting.render, scores_test=True),
        Spec("e6", e6_rules.run, e6_rules.render, scores_test=True),
        Spec("e7", e7_full.run, e7_full.render, scores_test=True, needs_full=True),
        Spec("e8", e8_attribution.run, e8_attribution.render, needs_full=True),
        Spec("e9", e9_expert_extra.run, e9_expert_extra.render, scores_test=True, needs_full=True),
    )
}
