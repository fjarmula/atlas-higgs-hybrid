"""E11: data scaling beyond the 20,000-event cap (C6b probe B, D39). Diagnostic only.

The extra events are the rest of the challenge training partition, with every EventId of
the frozen split removed (`data.extra_events` refuses any overlap; `run` checks again
against train and val). Training sets are nested and stratified: up to the size of the
frozen train split they are prefixes of a per-class permutation of it, above that the
whole train split plus a prefix of the extra events. A scaler is fitted per training set.
Every model is scored on the frozen validation split only; nothing here is a table row.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier

from atlas_hybrid import metrics, study
from atlas_hybrid.data import ID
from atlas_hybrid.experiments.common import ExperimentInputs, SeedTask, run_tasks
from atlas_hybrid.features import Scaler
from atlas_hybrid.tables import markdown_rows

ALL = "all"
SCORE_KEYS = ("macro_f1", "accuracy", "roc_auc")


def class_orders(frame: pd.DataFrame, label: str, seed: int) -> dict[int, np.ndarray]:
    """One random permutation of the row positions of each class."""
    rng = np.random.default_rng(seed)
    y = frame[label].to_numpy()
    return {c: rng.permutation(np.flatnonzero(y == c)) for c in (0, 1)}


def stratified_prefix(
    frame: pd.DataFrame, orders: dict[int, np.ndarray], n: int, label: str
) -> pd.DataFrame:
    """The first n events of `orders` at the frame's signal fraction; growing n only adds
    events, so the subsets are nested."""
    n1 = round(n * float(frame[label].mean()))
    if n1 > len(orders[1]) or n - n1 > len(orders[0]):
        raise ValueError(f"cannot draw {n} events from {len(frame)}")
    idx = np.concatenate([orders[1][:n1], orders[0][: n - n1]])
    return frame.iloc[np.sort(idx)]


def training_sets(
    train: pd.DataFrame, pool: pd.DataFrame, sizes: tuple[int, ...], label: str, seed: int
) -> dict[str, pd.DataFrame]:
    """Nested training sets keyed by size, plus `all` (train and the whole pool)."""
    o_train, o_pool = class_orders(train, label, seed), class_orders(pool, label, seed)
    sets = {}
    for n in sizes:
        if n <= len(train):
            sets[str(n)] = stratified_prefix(train, o_train, n, label)
        else:
            extra = stratified_prefix(pool, o_pool, n - len(train), label)
            sets[str(n)] = pd.concat([train, extra], ignore_index=True)
    sets[ALL] = pd.concat([train, pool], ignore_index=True)
    return sets


def check_disjoint(pool: pd.DataFrame, *frames: pd.DataFrame) -> int:
    """Raise if any extra event is also in a frozen split; returns the overlap (0)."""
    used = set().union(*(set(f[ID]) for f in frames))
    overlap = len(set(pool[ID]) & used)
    if overlap:
        raise ValueError(f"{overlap} extra events are in the frozen split")
    return overlap


def run(inputs: ExperimentInputs) -> dict:
    cfg, label, feats = inputs.cfg, inputs.label, inputs.features
    pool = inputs.pool
    if pool is None:
        raise ValueError("E11 needs the extra events (registry needs_pool)")
    # Test is not passed here: `data.extra_events` already dropped every test EventId.
    overlap = check_disjoint(pool, inputs.train, inputs.val)
    y_val = inputs.val[label].to_numpy()
    sets = training_sets(inputs.train, pool, cfg.scaling_sizes, label, inputs.seed)

    scaled = {}
    for k, df in sets.items():
        sc = Scaler.fit(df, feats)
        scaled[k] = (sc.transform(df), df[label].to_numpy(), sc.transform(inputs.val))

    sizes = [str(n) for n in cfg.scaling_sizes]
    tasks = [
        SeedTask(*scaled[n][:2], scaled[n][2], y_val, inputs.baseline, inputs.train_cfg, s)
        for n in sizes
        for s in cfg.scaling_seeds
    ]
    runs = iter(run_tasks(tasks, workers=cfg.workers))
    mlp_rows = {}
    for n in sizes:
        rows = []
        for _ in cfg.scaling_seeds:
            r = next(runs)
            rows.append({**metrics.probability_scores(y_val, r.p_val), "best_epoch": r.best_epoch})
        mlp_rows[n] = metrics.seed_summary(rows, (*SCORE_KEYS, "best_epoch"))

    hgb = {}
    for k in [*sizes, ALL]:
        x_tr, y_tr, x_va = scaled[k]
        hgb[k] = metrics.probability_scores(y_val, study.hgb_proba(x_tr, y_tr, x_va, inputs.seed))

    x_tr, y_tr, x_va = scaled[ALL]
    knn = {}
    for k in cfg.scaling_knn_k:
        model = KNeighborsClassifier(n_neighbors=k).fit(x_tr, y_tr)
        knn[str(k)] = metrics.probability_scores(y_val, model.predict_proba(x_va)[:, 1])

    return {
        "setup": {
            "n_train_frozen": len(inputs.train),
            "n_val": len(y_val),
            "pool_size": len(pool),
            "pool_signal_fraction": float(pool[label].mean()),
            "train_signal_fraction": float(inputs.train[label].mean()),
            "pool_missing": {f: int(pool[f].isna().sum()) for f in feats},
            "overlap_with_train_val": overlap,
            "sizes": {k: len(v) for k, v in sets.items()},
            "mlp_seeds": list(cfg.scaling_seeds),
            "knn_k": list(cfg.scaling_knn_k),
            "hgb": f"sklearn defaults, random_state={inputs.seed}",
        },
        "mlp": mlp_rows,
        "hgb": hgb,
        "knn": knn,
    }


def render(results: dict) -> str:
    s = results["setup"]
    lines = [
        "# E11 Data scaling beyond the 20,000-event cap (diagnostic, validation only)",
        "",
        f"{s['pool_size']} extra events from the challenge training partition, none in the "
        f"frozen split (checked; overlap with train and val {s['overlap_with_train_val']}). "
        f"Nested stratified training sets; the frozen train split ({s['n_train_frozen']}) for "
        f"small sizes, plus extra events above. Baseline MLP over seeds {s['mlp_seeds']}, "
        f"HGB ({s['hgb']}), k-NN with k in {s['knn_k']} on all events. Scored on the frozen "
        f"val split ({s['n_val']}). Outside the brief's cap: never a table row.",
        "",
        "## MLP, mean +- std over seeds",
        "",
    ]
    rows = [
        {
            "n_train": s["sizes"][n],
            **{k: f"{v[k]['mean']:.4f} +- {v[k]['std']:.4f}" for k in SCORE_KEYS},
            "best_epoch": v["best_epoch"]["mean"],
        }
        for n, v in results["mlp"].items()
    ]
    lines += [markdown_rows(rows), "", "## HGB", ""]
    lines += [
        markdown_rows([{"n_train": s["sizes"][n], **v} for n, v in results["hgb"].items()]),
        "",
        f"## k-NN on all {s['sizes'][ALL]} events",
        "",
        markdown_rows([{"k": int(k), **v} for k, v in results["knn"].items()]),
    ]
    return "\n".join(lines) + "\n"
