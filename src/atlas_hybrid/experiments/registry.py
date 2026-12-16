"""Registry of the experiments E1 to E16 (PLAN C5b, C6c, C7 and C8). One module per experiment,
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
    e10_calibration,
    e11_scaling,
    e12_threshold,
    e13_test_selective,
    e14_rule_information,
    e15_bayes_bracket,
    e16_regions,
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
    # Extra challenge events outside the frozen split (E11 diagnostic only).
    needs_pool: bool = False
    # Rescores the saved per-event outputs (results/runs/); C8 study rows, no refit (D51).
    needs_saved: bool = False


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
        Spec("e10", e10_calibration.run, e10_calibration.render),
        Spec("e11", e11_scaling.run, e11_scaling.render, needs_pool=True),
        Spec("e12", e12_threshold.run, e12_threshold.render),
        Spec(
            "e13",
            e13_test_selective.run,
            e13_test_selective.render,
            scores_test=True,
            needs_saved=True,
        ),
        Spec(
            "e14",
            e14_rule_information.run,
            e14_rule_information.render,
            scores_test=True,
            needs_saved=True,
        ),
        Spec("e15", e15_bayes_bracket.run, e15_bayes_bracket.render, needs_pool=True),
        Spec(
            "e16",
            e16_regions.run,
            e16_regions.render,
            scores_test=True,
            needs_full=True,
            needs_saved=True,
        ),
    )
}
