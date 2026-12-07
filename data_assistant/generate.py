"""Ask a model for one line of pandas code."""

from __future__ import annotations

from typing import Any

import pandas as pd

from data_assistant import config
from data_assistant.prompts import Mode, build_prompt


def strip_fences(text: str) -> str:
    """Remove Markdown code fences and backticks around generated code."""
    return text.replace("```python", "").replace("```", "").replace("`", "").strip()


def generate_code(client: Any, model: str, question: str, df: pd.DataFrame, mode: Mode = "full") -> str:
    """Return the model's pandas code for the question, fences stripped."""
    response = client.chat(
        model=model,
        messages=build_prompt(question, df, mode),
        options=config.OPTIONS,
    )
    return strip_fences(str(response.message.content))
