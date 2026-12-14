"""Ceiling probe: how far is the 4-feature setup from what the data and the rules allow?

Everything here fits on the training split and scores on validation. The test split is
never an argument of any function in this module.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.neighbors import KNeighborsClassifier

from atlas_hybrid import metrics, mlp, rules, tuning
from atlas_hybrid.features import scale_splits

ID = "EventId"
SPLIT = "split"
FORBIDDEN = ("EventId", "Weight", "KaggleWeight", "KaggleSet", "Label")
DECIMALS = 4


@dataclass(frozen=True)
class StudyConfig:
    seeds: tuple[int, ...] = tuple(range(10))
    knn_k: tuple[int, ...] = (15, 31, 63, 127)
    cv_folds: int = 5
    oracle_bins: int = 10
    oracle_bins_3d: int = 6
    coverages: tuple[float, ...] = (0.4, 0.5, 0.6, 0.609, 0.7, 0.8, 1.0)
    learning_fractions: tuple[float, ...] = (0.25, 0.5, 1.0)
    n_bootstrap: int = 1000


def rounded(obj: Any) -> Any:
    """Round every float in a nested structure, so reruns write identical bytes."""
    if isinstance(obj, dict):
        return {k: rounded(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [rounded(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return round(float(obj), DECIMALS)
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


# P1 and P2: reference models --------------------------------------------------------


def hgb_proba(
    x_train: pd.DataFrame, y_train: np.ndarray, x_eval: pd.DataFrame, seed: int
) -> np.ndarray:
    """Histogram gradient boosting at sklearn defaults; it reads NaN natively."""
    model = HistGradientBoostingClassifier(random_state=seed).fit(x_train, y_train)
    return model.predict_proba(x_eval)[:, 1]


def knn_proba(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_eval: np.ndarray,
    ks: tuple[int, ...],
    folds: int,
    seed: int,
) -> tuple[np.ndarray, dict]:
    """k-NN with k chosen by stratified k-fold log-loss on the training rows only."""
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    cv_loss = {}
    for k in ks:
        p = cross_val_predict(
            KNeighborsClassifier(n_neighbors=k), x_train, y_train, cv=cv, method="predict_proba"
        )[:, 1]
        cv_loss[k] = float(log_loss(y_train, np.clip(p, 1e-3, 1 - 1e-3)))
    best = min(cv_loss, key=lambda k: (cv_loss[k], k))
    model = KNeighborsClassifier(n_neighbors=best).fit(x_train, y_train)
    info = {"selected_k": best, "cv_log_loss": {str(k): v for k, v in cv_loss.items()}}
    return model.predict_proba(x_eval)[:, 1], info


def logreg_proba(x_train: np.ndarray, y_train: np.ndarray, x_eval: np.ndarray) -> np.ndarray:
    return LogisticRegression(max_iter=1000).fit(x_train, y_train).predict_proba(x_eval)[:, 1]


def learning_curve(
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    x_val: pd.DataFrame,
    y_val: np.ndarray,
    fractions: tuple[float, ...],
    seed: int,
) -> list[dict]:
    """HGB on seeded stratified subsamples of train; validation scores per fraction."""
    rows = []
    for frac in fractions:
        if frac >= 1.0:
            idx = np.arange(len(y_train))
        else:
            idx, _ = train_test_split(
                np.arange(len(y_train)), train_size=frac, stratify=y_train, random_state=seed
            )
            idx = np.sort(idx)
        p = hgb_proba(x_train.iloc[idx], y_train[idx], x_val, seed)
        rows.append({"fraction": frac, "n_train": len(idx), **metrics.probability_scores(y_val, p)})
    return rows


# P3: seed spread and paired bootstrap -----------------------------------------------


def seed_scores(
    x: dict[str, np.ndarray],
    y: dict[str, np.ndarray],
    model_cfg: mlp.MLPConfig,
    train_cfg: mlp.TrainConfig,
    seeds: tuple[int, ...],
) -> tuple[list[dict], dict[int, np.ndarray]]:
    """Train one config once per seed; per-seed validation scores and probabilities."""
    rows, probs = [], {}
    for seed in seeds:
        result = mlp.train_mlp(
            x["train"], y["train"], x["val"], y["val"], model_cfg, train_cfg, seed
        )
        p = mlp.predict_proba(result.model, x["val"])
        probs[seed] = p
        rows.append(
            {
                "seed": seed,
                "best_epoch": result.best_epoch,
                **metrics.probability_scores(y["val"], p),
            }
        )
    return rows, probs


def spread(rows: list[dict], keys: tuple[str, ...] = ("macro_f1", "accuracy", "roc_auc")) -> dict:
    out = {}
    for k in keys:
        v = np.array([r[k] for r in rows])
        out[k] = {
            "mean": float(v.mean()),
            "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
            "min": float(v.min()),
            "max": float(v.max()),
        }
    return out


def _macro_f1(y: np.ndarray, pred: np.ndarray) -> float:
    return float(f1_score(y, pred, average="macro"))


def paired_bootstrap(
    y: np.ndarray, p_a: np.ndarray, p_b: np.ndarray, n_boot: int, seed: int
) -> dict:
    """Macro-F1(a) - macro-F1(b) over resampled events; same resample for both models."""
    rng = np.random.default_rng(seed)
    pred_a, pred_b = (p_a >= metrics.THRESHOLD).astype(int), (p_b >= metrics.THRESHOLD).astype(int)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        diffs[i] = _macro_f1(y[idx], pred_a[idx]) - _macro_f1(y[idx], pred_b[idx])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {
        "observed_diff": _macro_f1(y, pred_a) - _macro_f1(y, pred_b),
        "mean_diff": float(diffs.mean()),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "n_bootstrap": n_boot,
    }


# P4: selective accuracy -------------------------------------------------------------


def selective_curve(y: np.ndarray, p: np.ndarray, coverages: tuple[float, ...]) -> list[dict]:
    """Accuracy on the most confident events (largest |p - 0.5|) at each coverage."""
    order = np.argsort(-np.abs(p - 0.5), kind="stable")
    correct = ((p >= metrics.THRESHOLD).astype(int) == y)[order]
    rows = []
    for cov in coverages:
        n = max(1, round(cov * len(y)))
        rows.append({"target_coverage": cov, "decided": n, "accuracy": float(correct[:n].mean())})
    return rows


# P5: expert oracle ------------------------------------------------------------------


def _bin_codes(train_values: np.ndarray, values: np.ndarray, n_bins: int) -> np.ndarray:
    """Train-quantile bin of each value; NaN gets its own last bin."""
    edges = np.unique(np.nanquantile(train_values, np.linspace(0, 1, n_bins + 1)[1:-1]))
    codes = np.searchsorted(edges, values, side="right")
    return np.where(np.isnan(values), len(edges) + 1, codes)


def _cell_ids(
    train: pd.DataFrame, frame: pd.DataFrame, features: tuple[str, ...], n_bins: int
) -> np.ndarray:
    ids = np.zeros(len(frame), dtype=np.int64)
    for f in features:
        codes = _bin_codes(train[f].to_numpy(float), frame[f].to_numpy(float), n_bins)
        ids = ids * (n_bins + 1) + codes
    return ids


def oracle_curve(
    train: pd.DataFrame,
    val: pd.DataFrame,
    features: tuple[str, ...],
    label: str,
    n_bins: int,
    coverages: tuple[float, ...],
) -> list[dict]:
    """Best rule base on `features` at this granularity: cells ranked by train purity.

    Bin edges, cell labels (train majority) and the ranking all come from train; the
    validation rows are only looked up in the resulting cells.
    """
    train_ids = _cell_ids(train, train, features, n_bins)
    val_ids = _cell_ids(train, val, features, n_bins)
    y_tr, y_va = train[label].to_numpy(), val[label].to_numpy()
    cells, inverse = np.unique(train_ids, return_inverse=True)
    n = np.bincount(inverse)
    frac = np.bincount(inverse, weights=y_tr) / n
    cell_label = (frac > 0.5).astype(int)
    purity = np.maximum(frac, 1 - frac)
    order = np.lexsort((cells, -n, -purity))  # purity, then larger count, then id
    cum = np.cumsum(n[order]) / len(y_tr)
    rows = []
    for cov in coverages:
        take = min(int(np.searchsorted(cum, cov - 1e-12)) + 1, len(order))
        chosen = cells[order[:take]]
        labels = dict(zip(chosen.tolist(), cell_label[order[:take]].tolist(), strict=True))
        in_cell = np.isin(val_ids, chosen)
        pred = np.array([labels[i] for i in val_ids[in_cell]])
        rows.append(
            {
                "target_coverage": cov,
                "cells": take,
                "train_coverage": float(cum[take - 1]),
                "val_coverage": float(in_cell.mean()),
                "val_accuracy": float((pred == y_va[in_cell]).mean()) if in_cell.any() else None,
            }
        )
    return rows


def subset_aucs(
    train: pd.DataFrame,
    val: pd.DataFrame,
    mask: np.ndarray,
    label: str,
    features: tuple[str, ...],
    scores: dict[str, np.ndarray],
) -> dict:
    """AUC against the label inside one validation subset, per feature and per score.

    Missing feature values are filled with the train median, as the MLP's scaler does.
    """
    y = val[label].to_numpy()[mask]
    out = {"n": int(mask.sum()), "signal_fraction": float(y.mean()), "auc": {}}
    medians = train[list(features)].median()
    for f in features:
        out["auc"][f] = float(roc_auc_score(y, val[f].fillna(medians[f]).to_numpy()[mask]))
    for name, s in scores.items():
        out["auc"][name] = float(roc_auc_score(y, s[mask]))
    return out


# P6: 30-feature diagnostic ----------------------------------------------------------


def full_feature_columns(columns: list[str]) -> list[str]:
    """Every DER_* and PRI_* column, never an identifier, weight or label."""
    return [c for c in columns if c.startswith(("DER_", "PRI_")) and c not in FORBIDDEN]


def read_full_raw(path: Path, partition: str, missing_value: float) -> pd.DataFrame:
    """EventId plus all DER_*/PRI_* columns of one partition, with the sentinel as NaN."""
    header = list(pd.read_csv(path, nrows=0).columns)
    cols = full_feature_columns(header)
    raw = pd.read_csv(path, usecols=[ID, "KaggleSet", *cols])
    raw = raw[raw["KaggleSet"] == partition].drop(columns="KaggleSet")
    raw[cols] = raw[cols].replace(missing_value, np.nan)
    return raw.reset_index(drop=True)


def join_full_features(
    events: pd.DataFrame, raw: pd.DataFrame, label: str, split: str
) -> tuple[pd.DataFrame, list[str]]:
    """Attach all raw features to the processed events by EventId (one-to-one, all matched)."""
    if raw[ID].duplicated().any():
        raise ValueError("raw EventId is not unique")
    cols = full_feature_columns(list(raw.columns))
    if not set(events[ID]) <= set(raw[ID]):
        raise ValueError("processed events missing from the raw file")
    base = events[[ID, label, split]]
    joined = base.merge(raw[[ID, *cols]], on=ID, how="left", validate="one_to_one")
    if len(joined) != len(events):
        raise ValueError("join changed the number of events")
    return joined, cols


# Markdown ---------------------------------------------------------------------------


def _f(v: float | None, digits: int = DECIMALS) -> str:
    return "" if v is None else f"{v:.{digits}f}"


def render_markdown(res: dict) -> str:
    """Readable tables of the rounded results dict."""
    from atlas_hybrid.tables import markdown

    def table(rows: list[dict]) -> str:
        return markdown(pd.DataFrame(rows).astype(object))

    out = ["# Ceiling probe (train and validation only)\n"]
    out.append("## P1 Reference models on the 4 features (validation)\n")
    out.append(table([{"model": m, **s} for m, s in res["p1_reference"]["scores"].items()]))
    out.append(
        f"\nk-NN k chosen by {res['p1_reference']['knn']['criterion']}: "
        f"k = {res['p1_reference']['knn']['selected_k']}.\n"
    )
    out.append("\n## P2 HGB learning curve (validation)\n")
    out.append(table(res["p2_learning_curve"]))
    out.append("\n## P3 Seed spread of the MLP (validation)\n")
    for name in ("baseline", "tuned"):
        blk = res["p3_seeds"][name]
        out.append(f"\n### {name}\n")
        out.append(table(blk["per_seed"]))
        out.append(
            "\n"
            + table(
                [
                    {"stat": s, **{m: blk["summary"][m][s] for m in blk["summary"]}}
                    for s in ("mean", "std", "min", "max")
                ]
            )
        )
    b = res["p3_seeds"]["paired_bootstrap"]
    out.append(
        f"\nPaired bootstrap, macro-F1 (tuned minus baseline, seed {b['seed']}): "
        f"observed {_f(b['observed_diff'])}, mean {_f(b['mean_diff'])}, "
        f"95% interval [{_f(b['ci95_low'])}, {_f(b['ci95_high'])}], "
        f"{b['n_bootstrap']} resamples.\n"
    )
    out.append("\n## P4 Accuracy vs coverage (validation)\n")
    p4 = res["p4_selective"]
    for name in ("baseline_mlp", "hgb"):
        out.append(f"\n### {name}\n")
        out.append(table(p4[name]))
    e = p4["expert"]
    out.append(
        f"\nExpert system: coverage {_f(e['coverage'])}, "
        f"accuracy on decided {_f(e['accuracy_on_decided'])}.\n"
    )
    out.append("\n## P5 Expert oracle (rule cells ranked by train purity; validation)\n")
    for name, rows in res["p5_oracle"]["curves"].items():
        out.append(f"\n### {name}\n")
        out.append(table(rows))
    u = res["p5_oracle"]["expert_uncertain_auc"]
    out.append(
        f"\n### AUC inside the expert-uncertain validation subset (n = {u['n']}, "
        f"signal fraction {_f(u['signal_fraction'])})\n"
    )
    out.append(table([{"score": k, "auc": v} for k, v in u["auc"].items()]))
    out.append("\n## P6 30-feature diagnostic (outside the main table)\n")
    out.append(
        f"\nInputs: {res['p6_full']['n_features']} DER_* and PRI_* columns. "
        "Diagnostic only; not a result of the course pipeline.\n\n"
    )
    out.append(table([{"model": m, **s} for m, s in res["p6_full"]["scores"].items()]))
    return "\n".join(out)


def build_probes(
    parts: dict[str, pd.DataFrame],
    full: pd.DataFrame,
    full_cols: list[str],
    *,
    features: tuple[str, ...],
    label: str,
    study: StudyConfig,
    baseline: mlp.MLPConfig,
    tuned: mlp.MLPConfig,
    train_cfg: mlp.TrainConfig,
    seed: int,
    expert_decision: np.ndarray,
) -> dict:
    """Run P1 to P6. `parts` holds train and validation only; `full` is the P6 frame."""
    tr, va = parts["train"], parts["val"]
    y = {"train": tr[label].to_numpy(), "val": va[label].to_numpy()}
    _, x = scale_splits({"train": tr, "val": va}, features)
    raw_tr, raw_va = tr[list(features)], va[list(features)]

    # P1
    r = mlp.train_mlp(x["train"], y["train"], x["val"], y["val"], baseline, train_cfg, seed)
    p_base_seed = mlp.predict_proba(r.model, x["val"])
    p_hgb = hgb_proba(raw_tr, y["train"], raw_va, seed)
    p_knn, knn_info = knn_proba(x["train"], y["train"], x["val"], study.knn_k, study.cv_folds, seed)
    p_lr = logreg_proba(x["train"], y["train"], x["val"])
    scores = {
        "Baseline MLP": p_base_seed,
        "HGB": p_hgb,
        "k-NN": p_knn,
        "Logistic regression": p_lr,
    }
    p1 = {
        "scores": {k: metrics.probability_scores(y["val"], p) for k, p in scores.items()},
        "knn": {
            **knn_info,
            "criterion": f"{study.cv_folds}-fold stratified CV log-loss on train",
        },
        "baseline_best_epoch": r.best_epoch,
    }

    # P2
    p2 = learning_curve(raw_tr, y["train"], raw_va, y["val"], study.learning_fractions, seed)

    # P3
    base_rows, _ = seed_scores(x, y, baseline, train_cfg, study.seeds)
    tuned_rows, _ = seed_scores(x, y, tuned, train_cfg, study.seeds)
    r_tuned = mlp.train_mlp(x["train"], y["train"], x["val"], y["val"], tuned, train_cfg, seed)
    p_tuned_seed = mlp.predict_proba(r_tuned.model, x["val"])
    p3 = {
        "baseline": {"per_seed": base_rows, "summary": spread(base_rows)},
        "tuned": {"per_seed": tuned_rows, "summary": spread(tuned_rows)},
        "paired_bootstrap": {
            "seed": seed,
            **paired_bootstrap(y["val"], p_tuned_seed, p_base_seed, study.n_bootstrap, seed),
        },
    }

    # P4
    decided = expert_decision != -1
    p4 = {
        "baseline_mlp": selective_curve(y["val"], p_base_seed, study.coverages),
        "hgb": selective_curve(y["val"], p_hgb, study.coverages),
        "expert": metrics.decided_scores(y["val"], expert_decision),
    }

    # P5
    pair = ("DER_mass_vis", "PRI_tau_pt")
    curves = {
        "2D mass x tau_pt": oracle_curve(tr, va, pair, label, study.oracle_bins, study.coverages)
    }
    for third in ("PRI_met", "PRI_lep_pt"):
        curves[f"3D mass x tau_pt x {third}"] = oracle_curve(
            tr, va, (*pair, third), label, study.oracle_bins_3d, study.coverages
        )
    p5 = {
        "curves": curves,
        "expert_uncertain_auc": subset_aucs(
            tr, va, ~decided, label, features, {"baseline_mlp_p": p_base_seed, "hgb_p": p_hgb}
        ),
    }

    # P6
    ftr = full[full[SPLIT] == "train"].reset_index(drop=True)
    fva = full[full[SPLIT] == "val"].reset_index(drop=True)
    _, xf = scale_splits({"train": ftr, "val": fva}, tuple(full_cols))
    yf = {"train": ftr[label].to_numpy(), "val": fva[label].to_numpy()}
    p_full_hgb = hgb_proba(ftr[full_cols], yf["train"], fva[full_cols], seed)
    r_full = mlp.train_mlp(
        xf["train"], yf["train"], xf["val"], yf["val"], baseline, train_cfg, seed
    )
    p_full_mlp = mlp.predict_proba(r_full.model, xf["val"])
    p6 = {
        "n_features": len(full_cols),
        "features": full_cols,
        "scores": {
            "HGB (30 features)": metrics.probability_scores(yf["val"], p_full_hgb),
            "Baseline MLP config (30 features)": metrics.probability_scores(yf["val"], p_full_mlp),
        },
    }
    return rounded(
        {
            "p1_reference": p1,
            "p2_learning_curve": p2,
            "p3_seeds": p3,
            "p4_selective": p4,
            "p5_oracle": p5,
            "p6_full": p6,
        }
    )


def run_probe(
    parts: dict[str, pd.DataFrame],
    raw: pd.DataFrame,
    *,
    tuning_summary: dict,
    expert: rules.ExpertConfig,
    features: tuple[str, ...],
    label: str,
    study: StudyConfig,
    baseline: mlp.MLPConfig,
    train_cfg: mlp.TrainConfig,
    seed: int,
) -> dict:
    """P1 to P6 from the processed train/val events, the raw file and the C5 tuning pick."""
    if set(parts) != {"train", "val"}:
        raise ValueError("the probe takes the train and validation splits only")
    tuned = tuning.row_config(
        pd.Series(tuning_summary["best"][tuning_summary["selected_by"]]), baseline.activation
    )
    events = pd.concat(parts.values(), ignore_index=True)
    full, full_cols = join_full_features(events, raw, label, SPLIT)
    expert_val = rules.ExpertSystem.fit(parts["train"], expert).infer(parts["val"])
    return build_probes(
        parts,
        full,
        full_cols,
        features=features,
        label=label,
        study=study,
        baseline=baseline,
        tuned=tuned,
        train_cfg=train_cfg,
        seed=seed,
        expert_decision=expert_val.decision,
    )
