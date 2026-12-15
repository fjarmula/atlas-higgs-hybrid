"""Plain Markdown tables, so result tables are readable on GitHub without extra packages."""

from __future__ import annotations

import pandas as pd


def markdown(frame: pd.DataFrame) -> str:
    def cell(v: object) -> str:
        return "" if pd.isna(v) else str(v).replace("|", "\\|")

    lines = ["| " + " | ".join(map(str, frame.columns)) + " |"]
    lines.append("|" + "---|" * len(frame.columns))
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in frame.itertuples(False)]
    return "\n".join(lines) + "\n"


def markdown_rows(rows: list[dict]) -> str:
    """Markdown of a list of row dicts; `astype(object)` keeps ints and floats as written."""
    return markdown(pd.DataFrame(rows).astype(object))


# Columns of the five-row results table, mapped from `metrics.review_scores` keys.
RESULT_COLUMNS = {
    "coverage": "Coverage",
    "accuracy_on_decided": "Acc. on decided",
    "recall_star": "Recall*",
    "reviews": "Reviews",
    "reviewed_positives": "Reviewed positives",
    "positives_labelled_negative": "Positives labelled negative",
}


def results_table(rows: dict[str, dict]) -> pd.DataFrame:
    """One row per system, in the order given; ratios to three decimals for print."""
    out = []
    for system, s in rows.items():
        row = {"System": system, "Decided/total": f"{s['decided']}/{s['n']}"}
        for key, name in RESULT_COLUMNS.items():
            v = s[key]
            row[name] = f"{v:.3f}" if isinstance(v, float) else v
        out.append(row)
    return pd.DataFrame(out)
