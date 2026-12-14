"""Stage C4: the hybrid policy that combines the MLP probability with the expert output.

The policy comes from the course brief. The MLP class is 1 when p >= 0.50. When the
expert decides, agreement accepts that class and disagreement sends the event to human
review. When the expert is uncertain, the MLP is accepted only if it is confident
(p >= 0.80 or p <= 0.20); otherwise the event goes to review. Every event keeps a reason
code, so the review queue can be broken down later.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from atlas_hybrid import data
from atlas_hybrid.metrics import THRESHOLD
from atlas_hybrid.rules import UNCERTAIN

# Frozen by the brief for the main results table (invariant in CLAUDE.md).
LOW = 0.20
HIGH = 0.80

REVIEW = -1  # decision code for an event handed to a human; same code as "undecided"

# Reason codes, one per branch of the policy.
AGREE = "agree"  # expert decided and matches the MLP class: accepted
DISAGREE = "disagree"  # expert decided against the MLP class: review
CONFIDENT = "uncertain_confident"  # expert uncertain, p outside (LOW, HIGH): MLP accepted
BAND = "uncertain_band"  # expert uncertain, p inside (LOW, HIGH): review
REASONS = (AGREE, DISAGREE, CONFIDENT, BAND)


@dataclass(frozen=True)
class HybridOutput:
    """Per-event decision (1, 0, or REVIEW) and the reason code that produced it."""

    decision: np.ndarray
    reason: np.ndarray

    def reason_counts(self) -> dict[str, int]:
        return {r: int((self.reason == r).sum()) for r in REASONS}


def mlp_class(p: np.ndarray) -> np.ndarray:
    return (np.asarray(p) >= THRESHOLD).astype(int)


def decide(p: np.ndarray, expert: np.ndarray, low: float = LOW, high: float = HIGH) -> HybridOutput:
    """Apply the brief's policy to MLP probabilities `p` and expert codes (1, 0, UNCERTAIN).

    `low` and `high` default to the frozen band; only the band-sweep experiment moves them.
    """
    if not 0 <= low <= THRESHOLD <= high <= 1:
        raise ValueError("band must satisfy 0 <= low <= 0.5 <= high <= 1")
    p = np.asarray(p, dtype=float)
    expert = np.asarray(expert)
    if p.shape != expert.shape:
        raise ValueError("p and expert must have the same shape")
    if not np.isin(expert, (0, 1, UNCERTAIN)).all():
        raise ValueError(f"expert codes must be 0, 1 or {UNCERTAIN}")
    if ((p < 0) | (p > 1) | np.isnan(p)).any():
        raise ValueError("p must be a probability in [0, 1]")

    mlp = mlp_class(p)
    uncertain = expert == UNCERTAIN
    confident = (p >= high) | (p <= low)
    reason = np.select(
        [~uncertain & (expert == mlp), ~uncertain, confident],
        [AGREE, DISAGREE, CONFIDENT],
        default=BAND,
    )
    accepted = (reason == AGREE) | (reason == CONFIDENT)
    return HybridOutput(decision=np.where(accepted, mlp, REVIEW), reason=reason)


def join_predictions(
    baseline: pd.DataFrame, expert: pd.DataFrame, events: pd.DataFrame, features: list[str]
) -> pd.DataFrame:
    """One row per event: features, MLP p, expert trace, hybrid decision and reason.

    The saved prediction files are keyed by EventId and split. A difference in events or
    labels means they come from different data, which is an error, not rows to drop.
    """
    keys = [data.ID, data.SPLIT]
    trace = expert[[*keys, data.LABEL, "facts", "fired", "status", "expert"]]
    merged = baseline[[*keys, data.LABEL, "p"]].merge(
        trace, on=keys, how="inner", suffixes=("", "_expert"), validate="one_to_one"
    )
    if len(merged) != len(baseline) or len(merged) != len(expert):
        raise ValueError("baseline and expert predictions cover different events")
    if (merged[data.LABEL] != merged[f"{data.LABEL}_expert"]).any():
        raise ValueError("baseline and expert predictions disagree on labels")
    merged = merged.drop(columns=f"{data.LABEL}_expert").merge(
        events[[data.ID, *features]], on=data.ID, how="left", validate="one_to_one"
    )
    out = decide(merged["p"].to_numpy(), merged["expert"].to_numpy())
    merged = merged.assign(mlp=mlp_class(merged["p"]), hybrid=out.decision, reason=out.reason)
    return merged.sort_values([data.SPLIT, data.ID]).reset_index(drop=True)


# Worked cases are picked by a fixed rule, never by hand: the test event with the lowest
# EventId in each group. Group A is accepted through agreement on signal, so the case
# shows the one signal rule (R1) at work; group B is sent to review by a disagreement.
CASE_RULE = (
    "Each case is the test event with the lowest EventId in its group. "
    "Case A: accepted because the expert agrees with the MLP on class 1. "
    "Case B: sent to review because the expert disagrees with the MLP."
)


def pick_worked_cases(events: pd.DataFrame) -> pd.DataFrame:
    """Rows of `events` (a `join_predictions` frame) for cases A and B, in that order."""
    test = events[events[data.SPLIT] == "test"].sort_values(data.ID)
    groups = {
        "A": (test["reason"] == AGREE) & (test["hybrid"] == 1),
        "B": test["reason"] == DISAGREE,
    }
    picked = []
    for name, mask in groups.items():
        if not mask.any():
            raise ValueError(f"no test event for worked case {name}")
        picked.append(test[mask].iloc[[0]].assign(case=name))
    return pd.concat(picked).reset_index(drop=True)


def _listed(v: object) -> str:
    """Joined names from the expert trace; CSV round trips turn an empty list into NaN."""
    return "(none)" if pd.isna(v) or v == "" else str(v).replace(";", ", ")


def worked_cases_table(cases: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Cases as columns, one row per field, ready for `tables.markdown`."""

    def column(row: pd.Series) -> list[str]:
        return [
            str(row[data.ID]),
            *(f"{row[f]:.3f}" for f in features),
            _listed(row["facts"]),
            _listed(row["fired"]),
            {1: "1", 0: "0", UNCERTAIN: "uncertain"}[int(row["expert"])],
            f"{row['p']:.4f}",
            str(row["mlp"]),
            "review" if row["hybrid"] == REVIEW else f"accept class {row['hybrid']}",
            row["reason"],
            str(row[data.LABEL]),
        ]

    fields = [
        "EventId",
        *(f"{f} (GeV)" for f in features),
        "Facts",
        "Fired rules",
        "Expert output",
        "MLP p",
        "MLP class (p >= 0.50)",
        "Hybrid decision",
        "Reason",
        "True label",
    ]
    table = {"Field": fields}
    for _, row in cases.iterrows():
        table[f"Case {row['case']}"] = column(row)
    return pd.DataFrame(table)
