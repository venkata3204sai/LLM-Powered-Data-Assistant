"""LLM summaries of results, and the LLM comparison of two summaries (replaced in Feature 3)."""

from __future__ import annotations

from typing import Any

import pandas as pd

from data_assistant import config

_SUMMARY_SYSTEM = "You are a data analyst. Provide short summaries with key insights. Keep it concise."
_COMPARE_SYSTEM = (
    "You are a senior data analyst. Compare two AI answers. If they agree, state the consensus. "
    "If they conflict, explain the discrepancy and give a unified answer."
)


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


def compare_summaries(client: Any, summaries: dict[str, str], model: str = config.COMPARE_MODEL) -> str:
    """Ask a model whether the per-model summaries agree."""
    (model_a, summary_a), (model_b, summary_b) = list(summaries.items())[:2]
    user_prompt = f"Assistant A ({model_a}) said: {summary_a}\n\nAssistant B ({model_b}) said: {summary_b}"
    response = client.chat(
        model=model,
        messages=[
            {"role": "system", "content": _COMPARE_SYSTEM},
            {"role": "user", "content": user_prompt},
        ],
        options=config.OPTIONS,
    )
    return str(response.message.content)
