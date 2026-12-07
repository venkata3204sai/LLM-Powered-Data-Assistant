"""Compare executed results directly, instead of asking an LLM whether two summaries agree."""

from __future__ import annotations

from typing import Any

import pandas as pd

DECIMALS: int = 6


def to_frame(result: Any) -> pd.DataFrame:
    """Series become a one-row frame, scalars a one-cell ``Result`` frame."""
    if isinstance(result, pd.DataFrame):
        return result
    if isinstance(result, pd.Series):
        return result.to_frame().T
    return pd.DataFrame({"Result": [result]})


def _has_named_index(frame: pd.DataFrame) -> bool:
    return any(name is not None for name in frame.index.names)


def _rename_index_clashes(frame: pd.DataFrame) -> pd.DataFrame:
    """An index level named like a column (e.g. ``s.groupby(s).sum()``) cannot become a column as is."""
    columns = {str(c) for c in frame.columns}
    names = [f"{n} (index)" if n is not None and str(n) in columns else n for n in frame.index.names]
    return frame.rename_axis(index=names) if names != list(frame.index.names) else frame


def normalise(result: Any, ordered: bool) -> pd.DataFrame:
    """Put a result in a canonical form so only real differences remain.

    - Series keep their index as a column (group-by keys); a DataFrame's unnamed index is just row
      numbers and is dropped, a named one (group-by keys) becomes a column.
    - Columns are sorted by name; numbers become floats rounded to ``DECIMALS`` places.
    - If ``ordered`` is False, rows are sorted too.
    """
    if isinstance(result, pd.Series):
        frame = result.to_frame(name=result.name if result.name is not None else "value")
    else:
        frame = to_frame(result)
    frame = _rename_index_clashes(frame)
    frame = frame.reset_index(drop=not _has_named_index(frame))
    frame.columns = [str(c) for c in frame.columns]
    frame = frame[sorted(frame.columns)]

    for col in frame.columns:
        if pd.api.types.is_numeric_dtype(frame[col]) and not pd.api.types.is_bool_dtype(frame[col]):
            frame[col] = frame[col].astype("float64").round(DECIMALS)

    if not ordered and len(frame):
        # repr gives every value, NaN and None included, a comparable string key
        keys = [tuple(repr(v) for v in row) for row in frame.itertuples(index=False)]
        frame = frame.iloc[sorted(range(len(keys)), key=keys.__getitem__)]
    return frame.reset_index(drop=True)


def results_equal(a: Any, b: Any, ordered: bool = True) -> bool:
    """True if two executed results hold the same data. A missing result (None) is never equal."""
    if a is None or b is None:
        return False
    left, right = normalise(a, ordered), normalise(b, ordered)
    if list(left.columns) != list(right.columns) or left.shape != right.shape:
        return False
    try:
        pd.testing.assert_frame_equal(left, right, check_dtype=False, check_exact=True)
    except AssertionError:
        return False
    return True
