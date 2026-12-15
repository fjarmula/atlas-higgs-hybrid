"""Stage C3: a rule-based expert system over named facts in original GeV units.

Measurements become facts by interval: each feature is cut at training-split quantiles,
and each interval either asserts a named fact (`DER_mass_vis:HIGH`) or asserts nothing,
so a value in an ambiguous middle interval gives no firm fact. IF-THEN rules read only
facts. The engine is vectorised over the event table, and every event keeps its own
trace (working memory: values and facts; fired rules; conflict status).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from atlas_hybrid import metrics

UNCERTAIN = -1  # decision code when no rule fires or both classes get support

# Conflict status per event.
AGREE = "agree"  # at least one rule fired, all for the same class
NONE_FIRED = "none"
CONFLICT = "conflict"
STATUSES = (AGREE, NONE_FIRED, CONFLICT)

# Cut values are rounded to this many decimals of a GeV, so the conditions printed in the
# support table are exactly the ones the engine applies.
CUT_DECIMALS = 1


@dataclass(frozen=True)
class FactSpec:
    """How one feature becomes facts: cut quantiles and one level name per interval.

    `levels[i]` names the interval between cuts i-1 and i; None asserts no fact.
    """

    feature: str
    quantiles: tuple[float, ...]
    levels: tuple[str | None, ...]

    def __post_init__(self) -> None:
        if len(self.levels) != len(self.quantiles) + 1:
            raise ValueError(f"{self.feature}: need one level per interval")
        if list(self.quantiles) != sorted(set(self.quantiles)) or not all(
            0 < q < 1 for q in self.quantiles
        ):
            raise ValueError(f"{self.feature}: quantiles must be strictly increasing in (0, 1)")

    @property
    def fact_names(self) -> tuple[str, ...]:
        return tuple(f"{self.feature}:{level}" for level in self.levels if level)


@dataclass(frozen=True)
class Rule:
    """IF every fact in `conditions` holds THEN the event is of class `conclusion`."""

    id: str
    conditions: tuple[str, ...]
    conclusion: int
    reason: str

    def __post_init__(self) -> None:
        if self.conclusion not in (0, 1):
            raise ValueError(f"{self.id}: conclusion must be 0 or 1")
        if not self.conditions:
            raise ValueError(f"{self.id}: a rule needs at least one condition")

    def describe(self) -> str:
        return f"IF {' AND '.join(self.conditions)} THEN {self.conclusion}"


@dataclass(frozen=True)
class ExpertConfig:
    facts: tuple[FactSpec, ...]
    rules: tuple[Rule, ...]

    def __post_init__(self) -> None:
        known = {name for spec in self.facts for name in spec.fact_names}
        ids = [r.id for r in self.rules]
        if len(set(ids)) != len(ids):
            raise ValueError("rule ids must be unique")
        for rule in self.rules:
            unknown = set(rule.conditions) - known
            if unknown:
                raise ValueError(f"{rule.id}: unknown facts {sorted(unknown)}")
        if {r.conclusion for r in self.rules} != {0, 1}:
            raise ValueError("each class needs at least one supporting rule")


@dataclass(frozen=True)
class FactCuts:
    """A FactSpec with its cut values fitted, in GeV."""

    feature: str
    cuts: tuple[float, ...]
    levels: tuple[str | None, ...]

    def interval_index(self, values: np.ndarray) -> np.ndarray:
        """Interval of each value; intervals are [lower, upper). Missing values get -1."""
        idx = np.searchsorted(np.array(self.cuts), values, side="right")
        return np.where(np.isnan(values), -1, idx)

    def interval_labels(self) -> list[str]:
        """Readable condition of each interval, e.g. `56.0 <= DER_mass_vis < 79.9`."""
        edges = [None, *self.cuts, None]
        out = []
        for lo, hi in zip(edges[:-1], edges[1:], strict=True):
            parts = [f"{lo} <=" if lo is not None else "", self.feature]
            parts.append(f"< {hi}" if hi is not None else "")
            out.append(" ".join(p for p in parts if p))
        return out


@dataclass(frozen=True)
class Trace:
    """One event's pass through the engine."""

    values: dict[str, float]
    facts: tuple[str, ...]
    fired: tuple[str, ...]
    status: str
    decision: int


@dataclass(frozen=True)
class Inference:
    """Engine output for a table: one row per event, in the input order."""

    values: pd.DataFrame  # observed GeV values of the features the facts use
    facts: pd.DataFrame  # bool, one column per fact name
    fired: pd.DataFrame  # bool, one column per rule id
    status: np.ndarray
    decision: np.ndarray  # 1, 0 or UNCERTAIN

    def trace(self, i: int) -> Trace:
        return Trace(
            values={k: float(v) for k, v in self.values.iloc[i].items()},
            facts=tuple(self.facts.columns[self.facts.iloc[i].to_numpy()]),
            fired=tuple(self.fired.columns[self.fired.iloc[i].to_numpy()]),
            status=str(self.status[i]),
            decision=int(self.decision[i]),
        )

    def to_frame(self) -> pd.DataFrame:
        """All traces as columns; facts and fired rules joined with `;`."""
        return self.values.assign(
            facts=_join_true(self.facts),
            fired=_join_true(self.fired),
            status=self.status,
            expert=self.decision,
        )


def _join_true(flags: pd.DataFrame) -> list[str]:
    names = np.array(flags.columns)
    return [";".join(names[row]) for row in flags.to_numpy()]


@dataclass(frozen=True)
class ExpertSystem:
    facts: tuple[FactCuts, ...]
    rules: tuple[Rule, ...]

    @classmethod
    def fit(cls, train: pd.DataFrame, cfg: ExpertConfig) -> ExpertSystem:
        """Only the cut values are learned, and only from the training split."""
        cuts = []
        for spec in cfg.facts:
            q = np.nanquantile(train[spec.feature].to_numpy(dtype=float), spec.quantiles)
            values = tuple(round(float(v), CUT_DECIMALS) for v in q)
            if len(set(values)) != len(values):
                raise ValueError(f"{spec.feature}: quantile cuts collapse to equal values")
            cuts.append(FactCuts(spec.feature, values, spec.levels))
        return cls(tuple(cuts), cfg.rules)

    @property
    def features(self) -> list[str]:
        return [f.feature for f in self.facts]

    def assert_facts(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Working memory: which named facts hold for each event."""
        columns = {}
        for fc in self.facts:
            idx = fc.interval_index(frame[fc.feature].to_numpy(dtype=float))
            for i, level in enumerate(fc.levels):
                if level:
                    columns[f"{fc.feature}:{level}"] = idx == i
        return pd.DataFrame(columns, index=frame.index)

    def infer(self, frame: pd.DataFrame) -> Inference:
        facts = self.assert_facts(frame)
        fired = pd.DataFrame(
            {r.id: facts[list(r.conditions)].all(axis=1) for r in self.rules}, index=frame.index
        )
        support = {
            c: fired[[r.id for r in self.rules if r.conclusion == c]].any(axis=1).to_numpy()
            for c in (0, 1)
        }
        status = np.select(
            [support[0] & support[1], support[0] | support[1]], [CONFLICT, AGREE], NONE_FIRED
        )
        decision = np.select([status != AGREE, support[1]], [UNCERTAIN, 1], 0)
        return Inference(
            values=frame[self.features].reset_index(drop=True),
            facts=facts.reset_index(drop=True),
            fired=fired.reset_index(drop=True),
            status=status.astype(object),
            decision=decision.astype(int),
        )


def expert_scores(
    inferred: dict[str, Inference],
    parts: dict[str, pd.DataFrame],
    label: str,
    splits: tuple[str, ...] = ("train", "val"),
) -> dict:
    """Decided-event scores, conflict-status counts and rule firing counts per split."""
    scored = {}
    for k in splits:
        inf = inferred[k]
        scored[k] = {
            **metrics.decided_scores(parts[k][label].to_numpy(), inf.decision),
            "status": {s: int((inf.status == s).sum()) for s in STATUSES},
            "fired": {r: int(inf.fired[r].sum()) for r in inf.fired.columns},
        }
    return scored


def support_table(system: ExpertSystem, train: pd.DataFrame, label: str) -> pd.DataFrame:
    """Training class counts in every fact interval and in every rule's region.

    `class` is the majority class for an interval and the concluded class for a rule;
    `purity` is the share of that class (NaN for an empty region). Intervals that assert no
    fact are listed too.
    """
    y = train[label].to_numpy().astype(bool)
    rows = []
    for fc in system.facts:
        idx = fc.interval_index(train[fc.feature].to_numpy(dtype=float))
        for i, (level, cond) in enumerate(zip(fc.levels, fc.interval_labels(), strict=True)):
            name = f"{fc.feature}:{level}" if level else "(no fact)"
            rows.append(_row("interval", name, cond, None, idx == i, y))
    inference = system.infer(train)
    for rule in system.rules:
        mask = inference.fired[rule.id].to_numpy()
        rows.append(_row("rule", rule.id, rule.describe(), rule.conclusion, mask, y))
    return pd.DataFrame(rows)


def _row(
    kind: str, name: str, condition: str, conclusion: int | None, mask: np.ndarray, y: np.ndarray
) -> dict:
    n = int(mask.sum())
    signal = int((mask & y).sum())
    cls = conclusion if conclusion is not None else int(2 * signal > n)
    hits = signal if cls == 1 else n - signal
    return {
        "kind": kind,
        "name": name,
        "condition": condition,
        "class": cls,
        "n": n,
        "signal": signal,
        "background": n - signal,
        "purity": round(hits / n, 4) if n else float("nan"),
    }
