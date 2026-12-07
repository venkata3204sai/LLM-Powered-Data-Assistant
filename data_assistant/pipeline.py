"""Answer one question with every model: generate code, run it, compare the results, summarise. Returns data only."""

from __future__ import annotations

import time
from contextlib import ExitStack
from typing import Any

import pandas as pd

from data_assistant import config
from data_assistant.compare import results_equal, to_frame
from data_assistant.generate import generate_code
from data_assistant.prompts import Mode
from data_assistant.sandbox import Sandbox, SandboxTimeout, ValidationError
from data_assistant.summarize import summarize


def _ms_since(start: float) -> float:
    return (time.perf_counter() - start) * 1000


def execute(code: str, df: pd.DataFrame, sandbox: Sandbox) -> tuple[Any, str | None]:
    """Run generated code in the sandbox. Returns (raw result, None) or (None, error message)."""
    if code.startswith("ERROR"):
        return None, f"Model declined: {code}"
    try:
        return sandbox.run(code), None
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
    raw, error = execute(code, df, sandbox)
    execute_ms = _ms_since(start)

    return {
        "code": code,
        "raw_result": raw,  # as returned by the code: used for comparison
        "result": None if error else to_frame(raw),  # display form
        "error": error,
        "declined": code.startswith("ERROR"),  # the model said the question cannot be answered
        "timings": {"generate_ms": generate_ms, "execute_ms": execute_ms},
    }


def _failed(run: dict[str, Any]) -> bool:
    """Crashed, rejected or timed out. A decline is an answer, not a failure."""
    return bool(run["error"]) and not run["declined"]


def _same_answer(a: dict[str, Any], b: dict[str, Any], ordered: bool) -> bool:
    if a["declined"] or b["declined"]:
        return a["declined"] and b["declined"]
    return results_equal(a["raw_result"], b["raw_result"], ordered=ordered)


def agreement(runs: list[dict[str, Any]], ordered: bool = True) -> bool | None:
    """Whether every model gave the same answer: the same executed result, or all declined.

    None when there are fewer than two models or any of them failed. Row order counts by default,
    since a live question has no metadata to say whether it is about ranking; the evaluation passes
    each question's ``ordered`` flag.
    """
    if len(runs) < 2 or any(_failed(run) for run in runs):
        return None
    return all(_same_answer(runs[0], run, ordered) for run in runs[1:])


def answer_to_summarise(runs: list[dict[str, Any]], agreed: bool | None) -> pd.DataFrame | None:
    """The single result worth summarising: the shared one if all agree, or the only one when every
    other model failed. Nothing when models disagree (a decline counts as an answer) or all declined."""
    succeeded = [run for run in runs if not run["error"]]
    if agreed and succeeded:
        return succeeded[0]["result"]
    if agreed is None and len(succeeded) == 1 and not any(run["declined"] for run in runs):
        return succeeded[0]["result"]
    return None


def answer(
    question: str,
    client: Any | None = None,
    df: pd.DataFrame | None = None,
    models: list[str] | None = None,
    mode: Mode = "full",
    sandbox: Sandbox | None = None,
) -> dict[str, Any]:
    """Answer a question with each model.

    Returns ``{"question", "models": {model: {code, raw_result, result, error, timings}},
    "too_many_rows", "agreement", "summary", "summary_model", "timings"}``.

    ``agreement`` compares the executed results (see ``compare.results_equal``). The LLM writes one
    summary, only when there is a single answer: all models agree, or only one succeeded. As in the
    original script, a result over ``config.MAX_ROWS`` rows stops the run before anything else.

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
    out: dict[str, Any] = {
        "question": question, "models": {}, "too_many_rows": False,
        "agreement": None, "summary": None, "summary_model": None, "timings": {},
    }
    for model in models:
        run = run_model(client, model, question, df, mode, sandbox)
        out["models"][model] = run
        if run["result"] is not None and len(run["result"]) > config.MAX_ROWS:
            out["too_many_rows"] = True
            return out

    runs = list(out["models"].values())
    out["agreement"] = agreement(runs)
    result = answer_to_summarise(runs, out["agreement"])
    if result is not None:
        start = time.perf_counter()
        out["summary"] = summarize(client, config.SUMMARY_MODEL, question, result)
        out["summary_model"] = config.SUMMARY_MODEL
        out["timings"]["summary_ms"] = _ms_since(start)
    return out
