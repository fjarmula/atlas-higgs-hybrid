"""Stage C1: one reusable event table with a frozen, stratified split.

One row is one simulated proton-proton collision event from the challenge training
partition. Label 1 is signal (H -> tau tau), 0 is background.
"""

from __future__ import annotations

import shutil
import urllib.request
import zlib
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

if TYPE_CHECKING:
    # Annotations only: a runtime import would make a cycle (config -> study -> data).
    from atlas_hybrid.config import Config, DataConfig, SplitConfig

LABEL = "label"
SPLIT = "split"
ID = "EventId"
SPLITS = ("train", "val", "test")


def adler32_of(path: Path, chunk_size: int = 1 << 20) -> str:
    """Adler-32 of a file as 8 hex digits, the format CERN Open Data publishes."""
    value = 1
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            value = zlib.adler32(chunk, value)
    return f"{value & 0xFFFFFFFF:08x}"


def download(cfg: DataConfig) -> Path:
    """Fetch the raw file once and refuse to keep a copy whose checksum is wrong."""
    dest = cfg.raw_path
    if dest.exists() and adler32_of(dest) == cfg.adler32:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        with urllib.request.urlopen(cfg.url) as response, tmp.open("wb") as out:
            shutil.copyfileobj(response, out)
        got = adler32_of(tmp)
        if got != cfg.adler32:
            raise ValueError(f"checksum mismatch for {cfg.url}: {got} != {cfg.adler32}")
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)
    return dest


def load_partition(raw: pd.DataFrame, cfg: DataConfig) -> pd.DataFrame:
    """Keep one challenge partition, the chosen features and an integer label.

    The excluded columns are dropped here, so nothing downstream can use them.
    The -999 sentinel marks quantities that are undefined for an event; it becomes NaN.
    """
    part = raw.loc[raw["KaggleSet"] == cfg.partition]
    table = part[[ID, *cfg.features]].copy()
    table[list(cfg.features)] = table[list(cfg.features)].replace(cfg.missing_value, np.nan)
    table[LABEL] = (part["Label"] == "s").astype(np.int8)
    return table.reset_index(drop=True)


def sample_events(table: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Stratified subsample, so the course sample keeps the partition's signal fraction."""
    sample = table
    if n < len(table):
        sample, _ = train_test_split(table, train_size=n, stratify=table[LABEL], random_state=seed)
    return sample.sort_values(ID).reset_index(drop=True)


def assign_splits(labels: pd.Series, split: SplitConfig, seed: int) -> pd.Series:
    """Stratified train/val/test assignment with exact integer sizes."""
    n = len(labels)
    n_test = round(split.test * n)
    n_val = round(split.val * n)
    idx = np.arange(n)
    rest, test = train_test_split(idx, test_size=n_test, stratify=labels, random_state=seed)
    train, val = train_test_split(
        rest, test_size=n_val, stratify=labels.iloc[rest], random_state=seed
    )
    out = pd.Series("", index=labels.index, dtype=object)
    out.iloc[train], out.iloc[val], out.iloc[test] = "train", "val", "test"
    return out


def build_event_table(raw: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Raw challenge file -> sampled event table with a `split` column."""
    table = load_partition(raw, cfg.data)
    table = sample_events(table, cfg.data.n_events, cfg.seed)
    table[SPLIT] = assign_splits(table[LABEL], cfg.split, cfg.seed)
    return table


def read_raw(cfg: DataConfig) -> pd.DataFrame:
    usecols = [ID, *cfg.features, "Label", "KaggleSet"]
    return pd.read_csv(cfg.raw_path, usecols=usecols)


def data_card(table: pd.DataFrame, cfg: Config) -> dict:
    """Facts the report must publish: sizes, class counts, missing values, settings."""
    per_split = {}
    for name in SPLITS:
        part = table[table[SPLIT] == name]
        per_split[name] = {
            "n": len(part),
            "signal": int(part[LABEL].sum()),
            "background": int((part[LABEL] == 0).sum()),
            "signal_fraction": round(float(part[LABEL].mean()), 4),
        }
    return {
        "source": cfg.data.url,
        "adler32": cfg.data.adler32,
        "row": "one simulated collision event from the challenge training partition",
        "positive_class": "signal (Label == 's'), H -> tau tau",
        "partition": cfg.data.partition,
        "seed": cfg.seed,
        "features": {f: "GeV" for f in cfg.data.features},
        "excluded_columns": list(cfg.data.excluded),
        "missing_value": cfg.data.missing_value,
        "missing_counts": {f: int(table[f].isna().sum()) for f in cfg.data.features},
        "splits": per_split,
    }


def extra_events(partition: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Events of the partition that are in none of the frozen splits (E11 diagnostic only).

    `events` is the whole event table (train, val and test); only its EventIds are read.
    Raises if any returned event is in it, so no extra event can leak into a split.
    """
    used = set(events[ID])
    extra = partition[~partition[ID].isin(used)].reset_index(drop=True)
    if set(extra[ID]) & used:
        raise ValueError("extra events overlap the frozen split")
    return extra
