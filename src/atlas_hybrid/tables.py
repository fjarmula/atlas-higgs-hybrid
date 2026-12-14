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
