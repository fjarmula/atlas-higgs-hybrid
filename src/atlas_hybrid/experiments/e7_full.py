"""Stub; implemented in its own commit."""

from __future__ import annotations

from atlas_hybrid.experiments.common import ExperimentInputs


def run(inputs: ExperimentInputs) -> dict:
    raise NotImplementedError


def render(results: dict) -> str:
    raise NotImplementedError
