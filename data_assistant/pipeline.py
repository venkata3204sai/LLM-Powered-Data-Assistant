"""Answer one question with every model: generate code, run it, summarise, compare. Returns data only."""

from __future__ import annotations

import time
from contextlib import ExitStack
from typing import Any

import pandas as pd

from data_assistant import config
from data_assistant.generate import generate_code
from data_assistant.prompts import Mode
from data_assistant.sandbox import Sandbox, SandboxTimeout, ValidationError
from data_assistant.summarize import compare_summaries, summarize


def _ms_since(start: float) -> float:
    return (time.perf_counter() - start) * 1000


def to_frame(result: Any) -> pd.DataFrame:
    """Series become a one-row frame, scalars a one-cell ``Result`` frame."""
    if isinstance(result, pd.DataFrame):
        return result
    if isinstance(result, pd.Series):
        return result.to_frame().T
    return pd.DataFrame({"Result": [result]})


def execute(code: str, df: pd.DataFrame, sandbox: Sandbox) -> tuple[pd.DataFrame | None, str | None]:
    """Run generated code in the sandbox. Returns (result, None) or (None, error message)."""
    if code.startswith("ERROR"):
        return None, f"Model declined: {code}"
    try:
        return to_frame(sandbox.run(code)), None
    except ValidationError as e:
        return None, f"Rejected: {e}"
    except SandboxTimeout as e:
        return None, f"Timed out: {e}"
    except KeyError as e:
        return None, f"Column {e} not found. Available columns: {', '.join(df.columns.tolist())}"
    except Exception as e:  # generated code can fail in any way
        return None, f"{type(e).__name__}: {e}"


def run_model(client: Any, model: str, question: str, df: pd.DataFrame, mode: Mode,
              sandbox: Sandbox) -> dict[str, Any]:
    """Generate and execute code for one model."""
    start = time.perf_counter()
    code = generate_code(client, model, question, df, mode)
    generate_ms = _ms_since(start)

    start = time.perf_counter()
    result, error = execute(code, df, sandbox)
    execute_ms = _ms_since(start)

    return {
        "code": code,
        "result": result,
        "error": error,
        "summary": None,
        "timings": {"generate_ms": generate_ms, "execute_ms": execute_ms},
    }


def answer(
    question: str,
    client: Any | None = None,
    df: pd.DataFrame | None = None,
    models: list[str] | None = None,
    mode: Mode = "full",
    sandbox: Sandbox | None = None,
) -> dict[str, Any]:
    """Answer a question with each model.

    Returns ``{"question", "models": {model: {code, result, error, summary, timings}},
    "too_many_rows", "comparison"}``. As in the original script, a result over ``config.MAX_ROWS``
    rows stops the run before any summaries, and the comparison runs only when every model succeeded.

    Pass a long-lived ``sandbox`` when answering many questions: without one, a worker process is
    started for this call and stopped at the end.
    """
    client = client if client is not None else config.make_client()
    df = df if df is not None else config.load_dataframe()
    models = models if models is not None else config.MODELS

    with ExitStack() as stack:
        if sandbox is None:
            sandbox = stack.enter_context(Sandbox(df))
        return _answer(question, client, df, models, mode, sandbox)


def _answer(question: str, client: Any, df: pd.DataFrame, models: list[str], mode: Mode,
            sandbox: Sandbox) -> dict[str, Any]:
    out: dict[str, Any] = {"question": question, "models": {}, "too_many_rows": False, "comparison": None}
    for model in models:
        run = run_model(client, model, question, df, mode, sandbox)
        out["models"][model] = run
        if run["result"] is not None and len(run["result"]) > config.MAX_ROWS:
            out["too_many_rows"] = True
            return out

    for model, run in out["models"].items():
        if run["result"] is not None:
            start = time.perf_counter()
            run["summary"] = summarize(client, model, question, run["result"])
            run["timings"]["summary_ms"] = _ms_since(start)

    summaries = {model: run["summary"] for model, run in out["models"].items()}
    if len(summaries) >= 2 and all(summaries.values()):
        out["comparison"] = compare_summaries(client, summaries)
    return out
