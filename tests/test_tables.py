import numpy as np
import pandas as pd

from atlas_hybrid.tables import markdown, results_table


def test_markdown_header_separator_and_rows():
    frame = pd.DataFrame({"name": ["a", "b"], "n": [1, 2]})
    assert markdown(frame) == "| name | n |\n|---|---|\n| a | 1 |\n| b | 2 |\n"


def test_markdown_blanks_nan_and_escapes_pipes():
    frame = pd.DataFrame({"x": ["a|b", None], "y": [np.nan, 0.5]})
    lines = markdown(frame).splitlines()
    assert lines[2] == "| a\\|b |  |"
    assert lines[3] == "|  | 0.5 |"


def _row(**kw):
    base = {
        "n": 10,
        "decided": 8,
        "coverage": 0.8,
        "accuracy_on_decided": 0.87654,
        "recall_star": None,
        "reviews": 2,
        "reviewed_positives": 1,
        "positives_labelled_negative": 0,
    }
    return {**base, **kw}


def test_results_table_columns_and_order():
    t = results_table({"B": _row(), "A": _row()})
    assert list(t.columns) == [
        "System",
        "Decided/total",
        "Coverage",
        "Acc. on decided",
        "Recall*",
        "Reviews",
        "Reviewed positives",
        "Positives labelled negative",
    ]
    assert t["System"].tolist() == ["B", "A"]


def test_results_table_formats_values():
    t = results_table({"S": _row()})
    r = t.iloc[0]
    assert r["Decided/total"] == "8/10"
    assert r["Coverage"] == "0.800"
    assert r["Acc. on decided"] == "0.877"
    assert r["Reviews"] == 2
    assert r["Positives labelled negative"] == 0
    assert r["Recall*"] is None


def test_results_table_none_is_blank_in_markdown():
    line = markdown(results_table({"S": _row()})).splitlines()[2]
    assert line == "| S | 8/10 | 0.800 | 0.877 |  | 2 | 1 | 0 |"


def test_markdown_rows_keeps_values_as_written():
    from atlas_hybrid.tables import markdown_rows

    out = markdown_rows([{"a": 1, "b": 0.5}, {"a": 2, "b": None}])
    assert out == "| a | b |\n|---|---|\n| 1 | 0.5 |\n| 2 |  |\n"
