"""E10: calibration of the baseline MLP and what the 0.20 / 0.80 band means (C6b probe A, D39).

Validation only. If p is calibrated, "p >= 0.80" means at least 80% of those events are
signal, so the brief's band is a statement about error rates. Temperature scaling and
isotonic regression are cross-fitted on two stratified halves of validation (fit on one
half, apply to the other), so no event is recalibrated by a map fitted on itself.
"""

from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import train_test_split

from atlas_hybrid import hybrid, metrics
from atlas_hybrid.experiments.common import ExperimentInputs, SeedTask, run_tasks
from atlas_hybrid.expert import ExpertSystem
from atlas_hybrid.features import scale_splits
from atlas_hybrid.tables import markdown_rows

EPS = 1e-6  # logit clip; p of exactly 0 or 1 would give an infinite logit
N_BINS = 10
VARIANTS = ("raw", "temperature", "isotonic")
CALIB_KEYS = ("brier", "log_loss", "ece_width", "ece_count", "mean_p", "signal_fraction")
BAND_KEYS = ("band_fraction", "band_accuracy", "high_accuracy", "low_accuracy")
HYBRID_KEYS = ("coverage", "accuracy_on_decided", "recall_star")
RELIABILITY_KEYS = ("n", "mean_p", "signal_fraction")


def ece_width(y: np.ndarray, p: np.ndarray, n_bins: int = N_BINS) -> float:
    """Expected calibration error over equal-width bins of p."""
    b = np.minimum((p * n_bins).astype(int), n_bins - 1)
    return float(
        sum((b == i).mean() * abs(p[b == i].mean() - y[b == i].mean()) for i in np.unique(b))
    )


def ece_count(y: np.ndarray, p: np.ndarray, n_bins: int = N_BINS) -> float:
    """Expected calibration error over equal-count bins (sorted by p, stable)."""
    order = np.argsort(p, kind="stable")
    return float(
        sum(
            len(idx) / len(y) * abs(p[idx].mean() - y[idx].mean())
            for idx in np.array_split(order, n_bins)
        )
    )


def calibration_scores(y: np.ndarray, p: np.ndarray) -> dict:
    return {
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, np.clip(p, EPS, 1 - EPS))),
        "ece_width": ece_width(y, p),
        "ece_count": ece_count(y, p),
        "mean_p": float(p.mean()),
        "signal_fraction": float(y.mean()),
    }


def band_scores(y: np.ndarray, p: np.ndarray) -> dict:
    """Share of events outside the frozen band and the 0.50-class accuracy there."""
    pred = hybrid.mlp_class(p)
    high, low = p >= hybrid.HIGH, p <= hybrid.LOW

    def acc(m: np.ndarray) -> float | None:
        return float((pred[m] == y[m]).mean()) if m.any() else None

    return {
        "band_fraction": float((high | low).mean()),
        "band_accuracy": acc(high | low),
        "high_accuracy": acc(high),
        "low_accuracy": acc(low),
    }


def hybrid_scores(y: np.ndarray, p: np.ndarray, expert: np.ndarray) -> dict:
    s = metrics.review_scores(y, hybrid.decide(p, expert).decision)
    return {k: s[k] for k in HYBRID_KEYS}


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def fit_temperature(y: np.ndarray, p: np.ndarray) -> float:
    """T that minimises log loss of sigmoid(logit(p) / T): a logistic regression of y on
    logit(p) with no intercept and no penalty, whose slope is 1 / T."""
    lr = LogisticRegression(fit_intercept=False, alpha=0.0)
    lr.fit(_logit(p).reshape(-1, 1), y)
    return float(1.0 / lr.coef_[0, 0])


def apply_temperature(p: np.ndarray, t: float) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-_logit(p) / t))


def crossfit(y: np.ndarray, p: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray, list]:
    """Temperature- and isotonic-recalibrated p, each half mapped by a fit on the other."""
    a, b = train_test_split(np.arange(len(y)), test_size=0.5, stratify=y, random_state=seed)
    p_t, p_i, temps = np.zeros_like(p), np.zeros_like(p), []
    for fit, app in ((a, b), (b, a)):
        t = fit_temperature(y[fit], p[fit])
        temps.append(t)
        p_t[app] = apply_temperature(p[app], t)
        iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(p[fit], y[fit])
        p_i[app] = iso.predict(p[app])
    return p_t, p_i, temps


def reliability(y: np.ndarray, p: np.ndarray, n_bins: int = N_BINS) -> list[dict]:
    """Equal-width reliability table: events, mean p and signal fraction per bin."""
    b = np.minimum((p * n_bins).astype(int), n_bins - 1)
    rows = []
    for i in range(n_bins):
        m = b == i
        rows.append(
            {
                "lo": i / n_bins,
                "hi": (i + 1) / n_bins,
                "n": int(m.sum()),
                "mean_p": float(p[m].mean()) if m.any() else None,
                "signal_fraction": float(y[m].mean()) if m.any() else None,
            }
        )
    return rows


def seed_row(y: np.ndarray, p: np.ndarray, expert: np.ndarray, seed: int, cf_seed: int) -> dict:
    p_t, p_i, temps = crossfit(y, p, cf_seed)
    out = {"seed": seed, "fitted_temperature": float(np.mean(temps))}
    for name, q in zip(VARIANTS, (p, p_t, p_i), strict=True):
        out[name] = {
            **calibration_scores(y, q),
            **band_scores(y, q),
            **hybrid_scores(y, q, expert),
        }
    return out


def _mean(rows: list[dict], keys: tuple[str, ...]) -> dict:
    """Seed mean per key over the seeds where it is defined (a band can be empty)."""
    out = {}
    for k in keys:
        v = [r[k] for r in rows if r[k] is not None]
        out[k] = float(np.mean(v)) if v else None
    return out


def run(inputs: ExperimentInputs) -> dict:
    cfg, label = inputs.cfg, inputs.label
    _, x = scale_splits({"train": inputs.train, "val": inputs.val}, inputs.features)
    y_train, y_val = inputs.train[label].to_numpy(), inputs.val[label].to_numpy()
    tasks = [
        SeedTask(
            x["train"],
            y_train,
            x["val"],
            y_val,
            inputs.baseline,
            inputs.train_cfg,
            s,
            extra=(("train", x["train"]),),
        )
        for s in cfg.seeds
    ]
    runs = run_tasks(tasks, workers=cfg.workers)
    expert = ExpertSystem.fit(inputs.train, inputs.expert).infer(inputs.val).decision
    rows = [seed_row(y_val, r.p_val.astype(float), expert, r.seed, inputs.seed) for r in runs]
    train_rows = [calibration_scores(y_train, r.p_extra["train"].astype(float)) for r in runs]
    keys = (*CALIB_KEYS, *BAND_KEYS, *HYBRID_KEYS)
    pooled_p = np.concatenate([r.p_val.astype(float) for r in runs])
    pooled_y = np.tile(y_val, len(runs))
    return {
        "setup": {
            "n_val": len(y_val),
            "seeds": list(cfg.seeds),
            "crossfit_seed": inputs.seed,
            "bins": N_BINS,
            "band": [hybrid.LOW, hybrid.HIGH],
        },
        "mean": {
            "fitted_temperature": float(np.mean([r["fitted_temperature"] for r in rows])),
            **{v: _mean([r[v] for r in rows], keys) for v in VARIANTS},
            "train_raw": _mean(train_rows, CALIB_KEYS),
        },
        "reliability_pooled": reliability(pooled_y, pooled_p),
        "per_seed": rows,
    }


def render(results: dict) -> str:
    s, m = results["setup"], results["mean"]
    lines = [
        "# E10 Calibration of the baseline MLP (validation only)",
        "",
        f"Baseline config, seeds {s['seeds'][0]} to {s['seeds'][-1]}, {s['n_val']} val events. "
        f"ECE over {s['bins']} equal-width and equal-count bins. Temperature and isotonic maps "
        f"cross-fitted on two stratified halves of val (split seed {s['crossfit_seed']}). "
        f"Frozen hybrid (R1 to R4, band {s['band'][0]} / {s['band'][1]}) on each p. "
        "Mean over seeds.",
        "",
        f"Mean fitted temperature: {m['fitted_temperature']}.",
        "",
        "## Calibration, band and hybrid",
        "",
    ]
    keys = (*CALIB_KEYS, *BAND_KEYS, *HYBRID_KEYS)
    rows = [{"p": v, **{k: m[v][k] for k in keys}} for v in VARIANTS]
    rows.append({"p": "raw on train", **{k: m["train_raw"][k] for k in CALIB_KEYS}})
    lines += [markdown_rows(rows), "", "## Reliability, all seeds pooled", ""]
    rel = [
        {"bin": f"{r['lo']:.1f}-{r['hi']:.1f}", **{k: r[k] for k in RELIABILITY_KEYS}}
        for r in results["reliability_pooled"]
    ]
    lines += [markdown_rows(rel)]
    return "\n".join(lines) + "\n"
