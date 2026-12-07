"""LLM summary of the final result. The LLM only writes prose; agreement is decided in compare.py."""

from __future__ import annotations

from typing import Any

import pandas as pd

from data_assistant import config

_SUMMARY_SYSTEM = "You are a data analyst. Provide short summaries with key insights. Keep it concise."


def summarize(client: Any, model: str, question: str, result: pd.DataFrame) -> str:
    """Short natural-language summary of a result table."""
    table = result.head(config.MAX_ROWS).to_string(index=False)
    response = client.chat(
        model=model,
        messages=[
            {"role": "system", "content": _SUMMARY_SYSTEM},
            {"role": "user", "content": f'I asked: "{question}"\n\nHere is the data:\n{table}'},
        ],
        options=config.OPTIONS,
    )
    return str(response.message.content)

