"""Prompt construction for code generation."""

from __future__ import annotations

from typing import Literal

import pandas as pd

Mode = Literal["zero_shot", "schema", "full"]
MODES: tuple[str, ...] = ("zero_shot", "schema", "full")

_RULES = """STRICT RULES:
- Only return ONE line of pandas code
- Do NOT include import statements
- Do NOT include explanations
- Do NOT assign to variables
- Assume the DataFrame is named df
- The result must ALWAYS be a DataFrame with ALL columns
- If ANY requested field is not exactly present in the dataset columns, return exactly: ERROR: Column not found
- DO NOT guess, map, infer, or substitute similar columns under any condition
- If the data needed to answer is not in a column, return ERROR, even if a similar column exists
- A channel name or a language in the question is a value inside an existing column, not a missing column:
  filter rows on it
- When combining conditions with & or |, wrap each condition in parentheses: df[(condition 1) & (condition 2)]
- Return rows of df, not an index label: never end the code with .idxmax() or .idxmin()"""

_EXAMPLES = """EXAMPLES:
Q: streamer with highest average viewers
A: df[df['Average viewers'] == df['Average viewers'].max()]

Q: top 5 streamers by followers gained
A: df.nlargest(5, 'Followers gained')

Q: who has more watch time, pokimane or Myth
A: df[df['Channel'].isin(['pokimane', 'Myth'])].nlargest(1, 'Watch time(Minutes)')"""

_HEADER = "You are a data assistant that converts questions into pandas queries."
_FOOTER = "Return ONLY the pandas code. Nothing else."


def build_system_prompt(df: pd.DataFrame, mode: Mode) -> str:
    """System prompt for a mode: zero_shot (no schema), schema (+ columns), full (+ sample row and examples)."""
    if mode not in MODES:
        raise ValueError(f"unknown prompt mode: {mode!r}")
    parts = [_HEADER]
    if mode == "zero_shot":
        parts.append("df is a pandas DataFrame.")
    else:
        parts.append(f"Dataset columns: {df.columns.tolist()}")
    if mode == "full":
        parts.append(f"Sample row: {df.iloc[0].to_dict()}")
    parts.append(_RULES)
    if mode == "full":
        parts.append(_EXAMPLES)
    parts.append(_FOOTER)
    return "\n\n".join(parts)


def build_prompt(question: str, df: pd.DataFrame, mode: Mode) -> list[dict[str, str]]:
    """Chat messages for one question: the system prompt, then the question as the user turn."""
    return [
        {"role": "system", "content": build_system_prompt(df, mode)},
        {"role": "user", "content": question},
    ]
