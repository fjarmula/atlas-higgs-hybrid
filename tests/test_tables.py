import numpy as np
import pandas as pd

from atlas_hybrid.tables import markdown


def test_markdown_header_separator_and_rows():
    frame = pd.DataFrame({"name": ["a", "b"], "n": [1, 2]})
    assert markdown(frame) == "| name | n |\n|---|---|\n| a | 1 |\n| b | 2 |\n"


def test_markdown_blanks_nan_and_escapes_pipes():
    frame = pd.DataFrame({"x": ["a|b", None], "y": [np.nan, 0.5]})
    lines = markdown(frame).splitlines()
    assert lines[2] == "| a\\|b |  |"
    assert lines[3] == "|  | 0.5 |"
