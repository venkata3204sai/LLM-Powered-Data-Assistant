"""Settings, and factories for the shared DataFrame and Ollama client."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

MODELS: list[str] = ["llama3.2", "gemma:7b"]
SUMMARY_MODEL: str = MODELS[0]
TEMPERATURE: float = 0
SEED: int = 42
OPTIONS: dict[str, Any] = {"temperature": TEMPERATURE, "seed": SEED}
PROMPT_VERSION: str = "v1"
OLLAMA_HOST: str = "http://localhost:11434"
DATA_PATH: Path = Path(__file__).resolve().parent.parent / "twitchdata-update.csv"
MAX_ROWS: int = 10


def load_dataframe(path: Path = DATA_PATH) -> pd.DataFrame:
    """Read the dataset (read-only) and strip whitespace from column names."""
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    return df


def make_client(host: str = OLLAMA_HOST) -> Any:
    """Create an Ollama client. Imported here so tests never need the package or a server."""
    from ollama import Client

    return Client(host=host)
