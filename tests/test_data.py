import zlib

import numpy as np
from conftest import EXCLUDED, FEATURES, make_raw

from atlas_hybrid.config import SplitConfig
from atlas_hybrid.data import (
    LABEL,
    SPLIT,
    adler32_of,
    assign_splits,
    build_event_table,
    data_card,
    extra_events,
    load_partition,
    sample_events,
)

LEAKY = [c for c in EXCLUDED if c != "EventId"]


def test_adler32_matches_zlib(tmp_path):
    p = tmp_path / "f.bin"
    payload = b"higgs" * 1000
    p.write_bytes(payload)
    got = adler32_of(p, chunk_size=64)
    assert got == f"{zlib.adler32(payload):08x}"
    assert len(got) == 8 and got == got.lower()


def test_load_partition(raw, cfg):
    raw.loc[0, "PRI_met"] = -999.0
    raw.loc[0, "KaggleSet"] = "t"
    table = load_partition(raw, cfg.data)
    assert len(table) == (raw["KaggleSet"] == "t").sum()
    assert table["PRI_met"].isna().sum() == 1
    assert not (table[list(FEATURES)] == -999.0).any().any()
    assert not set(LEAKY) & set(table.columns)
    kept = raw.set_index("EventId").loc[table["EventId"]]
    assert (table[LABEL].to_numpy() == (kept["Label"] == "s").to_numpy()).all()


def test_sample_events_exact_n_and_stratified(raw, cfg):
    table = load_partition(raw, cfg.data)
    out = sample_events(table, 100, seed=1)
    assert len(out) == 100
    assert abs(out[LABEL].mean() - table[LABEL].mean()) <= 1 / 100


def test_sample_events_deterministic_and_passthrough(raw, cfg):
    table = load_partition(raw, cfg.data)
    a, b = sample_events(table, 80, seed=3), sample_events(table, 80, seed=3)
    assert a.equals(b)
    assert not a.equals(sample_events(table, 80, seed=4))
    assert len(sample_events(table, len(table), seed=3)) == len(table)
    assert len(sample_events(table, len(table) + 5, seed=3)) == len(table)


def test_assign_splits_sizes_and_stratification():
    labels = make_raw(n=1000, signal_frac=0.35)["Label"].eq("s").astype(int)
    out = assign_splits(labels, SplitConfig(0.6, 0.2, 0.2), seed=0)
    assert out.value_counts().to_dict() == {"train": 600, "val": 200, "test": 200}
    assert (out != "").all()
    for name in ("train", "val", "test"):
        assert abs(labels[out == name].mean() - labels.mean()) < 0.01


def test_assign_splits_seed_behavior():
    labels = make_raw(n=1000)["Label"].eq("s").astype(int)
    split = SplitConfig(0.6, 0.2, 0.2)
    a = assign_splits(labels, split, seed=0)
    assert a.equals(assign_splits(labels, split, seed=0))
    assert not a.equals(assign_splits(labels, split, seed=1))


def test_build_event_table(raw, cfg):
    table = build_event_table(raw, cfg)
    assert len(table) == cfg.data.n_events
    assert SPLIT in table.columns and "EventId" in table.columns
    assert not set(LEAKY) & set(table.columns)
    assert table["EventId"].is_unique
    assert set(table["EventId"]) <= set(raw.loc[raw["KaggleSet"] == "t", "EventId"])
    assert not table[list(FEATURES)].isin([-999.0]).any().any()


def test_data_card_counts(raw, cfg):
    table = build_event_table(raw, cfg)
    card = data_card(table, cfg)
    splits = card["splits"]
    assert sum(s["n"] for s in splits.values()) == len(table)
    for s in splits.values():
        assert s["signal"] + s["background"] == s["n"]
    assert card["missing_counts"] == {f: int(np.isnan(table[f]).sum()) for f in FEATURES}


def test_extra_events_drop_every_frozen_event(raw, cfg):
    partition = load_partition(raw, cfg.data)
    table = build_event_table(raw, cfg)
    extra = extra_events(partition, table)
    assert len(extra) == len(partition) - len(table)
    assert not set(extra["EventId"]) & set(table["EventId"])
    assert set(extra["EventId"]) | set(table["EventId"]) == set(partition["EventId"])
