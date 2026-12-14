"""MLP input preparation. Rules read original GeV values and never pass through here."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Scaler:
    """Median imputation then z-scoring, with every statistic taken from training rows.

    Kept as plain numbers (not a sklearn object) so the fitted values can be written to
    JSON and quoted in the report.
    """

    features: tuple[str, ...]
    median: tuple[float, ...]
    mean: tuple[float, ...]
    std: tuple[float, ...]

    @classmethod
    def fit(cls, train: pd.DataFrame, features: tuple[str, ...]) -> Scaler:
        x = train[list(features)]
        median = x.median()
        filled = x.fillna(median)
        std = filled.std(ddof=0).replace(0.0, 1.0)  # a constant column must not divide by 0
        return cls(features, tuple(median), tuple(filled.mean()), tuple(std))

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        x = frame[list(self.features)].fillna(dict(zip(self.features, self.median, strict=True)))
        return ((x.to_numpy() - np.array(self.mean)) / np.array(self.std)).astype(np.float32)

    def to_dict(self) -> dict:
        return asdict(self)


def scale_splits(
    frames: dict[str, pd.DataFrame], features: tuple[str, ...]
) -> tuple[Scaler, dict[str, np.ndarray]]:
    """Fit the scaler on `frames["train"]` and scale every frame with it."""
    scaler = Scaler.fit(frames["train"], features)
    return scaler, {k: scaler.transform(v) for k, v in frames.items()}
