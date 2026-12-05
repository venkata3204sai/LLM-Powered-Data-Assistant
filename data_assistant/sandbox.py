"""Run generated code against the DataFrame.

Interim version: this is the original restricted ``eval`` moved here unchanged, so it is the only place
generated code runs. Feature 2 replaces it with AST validation and an isolated worker with a timeout.
"""

from __future__ import annotations

from typing import Any

import pandas as pd


def run(code: str, df: pd.DataFrame) -> Any:
    """Evaluate one expression with ``df`` in scope and no builtins. Raises whatever the code raises."""
    return eval(code, {"__builtins__": {}}, {"df": df})
