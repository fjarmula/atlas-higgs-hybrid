import json
from dataclasses import replace

import pandas as pd
import pytest
from conftest import make_config

from atlas_hybrid import hybrid, report


def _events(n=40):
    rows = []
    for i in range(n):
        split = "val" if i < n // 2 else "test"
        rows.append(
            {
                "EventId": 1000 + i,
                "label": i % 2,
                "split": split,
                "mlp": (i // 2) % 2,
                "expert": [1, 0, -1][i % 3],
                "hybrid": [1, 0, -1, (i // 2) % 2][i % 4],
            }
        )
    return pd.DataFrame(rows)


def _setup(tmp_path, tamper=False):
    cfg = replace(make_config(), root=tmp_path)
    runs = tmp_path / "results" / "runs"
    for name in ("hybrid", "tuned_hybrid"):
        (runs / name).mkdir(parents=True)
        _events().to_csv(runs / name / "predictions.csv", index=False)
    events = {"baseline": _events(), "tuned": _events()}
    summary = hybrid.table_scores(events)
    if tamper:
        summary["test"]["rows"]["Expert"]["coverage"] += 0.1
    (tmp_path / "results" / "final").mkdir(parents=True)
    (tmp_path / "results" / "final" / "summary.json").write_text(json.dumps(summary))
    return cfg


def test_five_row_table_matches_tracked_summary(tmp_path):
    table = report.five_row_table(_setup(tmp_path))
    assert list(table["System"]) == [
        "Baseline MLP",
        "Expert",
        "Baseline hybrid",
        "Tuned MLP",
        "Tuned hybrid",
    ]
    assert set(report.outcome_counts(_setup(tmp_path / "b"))) == set(table["System"])


def test_five_row_table_refuses_a_stale_summary(tmp_path):
    with pytest.raises(ValueError, match="differs"):
        report.five_row_table(_setup(tmp_path, tamper=True))


def test_data_card_keeps_integer_counts(tmp_path):
    cfg = replace(make_config(), root=tmp_path)
    (tmp_path / "results").mkdir()
    splits = {"train": {"n": 6, "signal": 2, "background": 4, "signal_fraction": 0.33}}
    (tmp_path / "results" / "data_card.json").write_text(json.dumps({"splits": splits}))
    card = report.data_card(cfg)
    assert card.loc[0, "split"] == "train"
    assert card["n"].dtype.kind == "i"


def test_study_tables_parse_each_heading_into_a_numeric_frame(tmp_path):
    cfg = replace(make_config(), root=tmp_path)
    (tmp_path / "results" / "study").mkdir(parents=True)
    (tmp_path / "results" / "study" / "ex.md").write_text(
        "# Ex\n\nSetup prose.\n\n## First\n\n| mark | value | ci95 |\n|---|---|---|\n"
        "| a | 0.5 | [0.1, 0.2] |\n| b | -1 | [0.3, 0.4] |\n\n## Second\n\n"
        "| k | n |\n|---|---|\n| x | 3 |\n\n| k | m |\n|---|---|\n| y | 4 |\n"
    )
    out = report.study_tables(cfg, "ex")
    assert list(out) == ["First", "Second", "Second (2)"]
    assert list(out["Second (2)"]["m"]) == [4]
    assert list(out["First"]["value"]) == [0.5, -1.0]
    assert out["First"]["ci95"].iloc[0] == "[0.1, 0.2]"
    assert out["Second"]["n"].dtype.kind == "i"


def test_show_figures_inline_is_a_no_op_outside_a_kernel():
    assert report.show_figures_inline() is False
