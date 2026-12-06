"""Pipeline tests with a fake Ollama client: no server or models needed."""

from __future__ import annotations

from types import SimpleNamespace
from collections.abc import Iterator
from typing import Any

import pandas as pd
import pytest

from data_assistant import config, pipeline
from data_assistant.generate import generate_code, strip_fences
from data_assistant.prompts import build_system_prompt
from data_assistant.sandbox import Sandbox


class FakeClient:
    """Stands in for ollama.Client: returns fixed code per model, and canned text for other calls."""

    def __init__(self, code_by_model: dict[str, str]) -> None:
        self.code_by_model = code_by_model
        self.calls: list[dict[str, Any]] = []

    def chat(self, model: str, messages: list[dict[str, str]], options: dict[str, Any] | None = None) -> Any:
        self.calls.append({"model": model, "messages": messages, "options": options})
        system = messages[0]["content"]
        if system.startswith("You are a data assistant"):
            content = self.code_by_model[model]
        else:
            content = f"summary from {model}"
        return SimpleNamespace(message=SimpleNamespace(content=content))


@pytest.fixture(scope="module")
def df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Channel": ["a", "b", "c"],
            "Followers gained": [10, 30, 20],
            "Average viewers": [5, 7, 6],
        }
    )


@pytest.fixture(scope="module")
def sandbox(df: pd.DataFrame) -> Iterator[Sandbox]:
    with Sandbox(df, timeout=5) as sb:
        yield sb


def both(code: str) -> dict[str, str]:
    return {model: code for model in config.MODELS}


def test_answer_runs_each_model_and_agrees(df: pd.DataFrame, sandbox: Sandbox) -> None:
    client = FakeClient(both("```python\ndf.nlargest(2, 'Followers gained')\n```"))

    out = pipeline.answer("top 2 by followers gained", client=client, df=df, sandbox=sandbox)

    assert out["too_many_rows"] is False
    for model in config.MODELS:
        run = out["models"][model]
        assert run["code"] == "df.nlargest(2, 'Followers gained')"
        assert run["error"] is None
        assert run["result"]["Channel"].tolist() == ["b", "c"]
        assert run["timings"]["generate_ms"] >= 0
        assert run["timings"]["execute_ms"] >= 0
    assert out["agreement"] is True
    assert out["summary"] == f"summary from {config.SUMMARY_MODEL}"
    assert out["summary_model"] == config.SUMMARY_MODEL
    assert out["timings"]["summary_ms"] >= 0


def test_same_answer_written_differently_agrees(df: pd.DataFrame, sandbox: Sandbox) -> None:
    client = FakeClient({
        config.MODELS[0]: "df.nlargest(2, 'Followers gained')",
        config.MODELS[1]: "df.sort_values('Followers gained', ascending=False).head(2).reset_index(drop=True)",
    })

    out = pipeline.answer("top 2", client=client, df=df, sandbox=sandbox)

    assert out["agreement"] is True


def test_every_model_call_uses_temperature_zero_and_seed(df: pd.DataFrame, sandbox: Sandbox) -> None:
    client = FakeClient(both("df.head(1)"))

    pipeline.answer("first row", client=client, df=df, sandbox=sandbox)

    # 2 generations + 1 final summary; no LLM comparison any more
    assert len(client.calls) == 3
    assert all(call["options"] == {"temperature": 0, "seed": 42} for call in client.calls)


def test_disagreement_is_reported_without_a_summary(df: pd.DataFrame, sandbox: Sandbox) -> None:
    client = FakeClient({config.MODELS[0]: "df.nlargest(1, 'Followers gained')",
                         config.MODELS[1]: "df.nsmallest(1, 'Followers gained')"})

    out = pipeline.answer("most popular", client=client, df=df, sandbox=sandbox)

    assert out["agreement"] is False
    assert out["summary"] is None
    assert len(client.calls) == 2


def test_scalar_and_series_results_become_dataframes(df: pd.DataFrame, sandbox: Sandbox) -> None:
    client = FakeClient({config.MODELS[0]: "df['Average viewers'].max()", config.MODELS[1]: "df.iloc[0]"})

    out = pipeline.answer("q", client=client, df=df, sandbox=sandbox)

    scalar = out["models"][config.MODELS[0]]["result"]
    assert scalar.equals(pd.DataFrame({"Result": [7]}))
    series = out["models"][config.MODELS[1]]["result"]
    assert series.shape == (1, 3)


def test_one_failure_summarises_the_other_result(df: pd.DataFrame, sandbox: Sandbox) -> None:
    client = FakeClient({config.MODELS[0]: "df['Money']", config.MODELS[1]: "df.head(1)"})

    out = pipeline.answer("who earns most", client=client, df=df, sandbox=sandbox)

    bad = out["models"][config.MODELS[0]]
    assert bad["result"] is None
    assert "Money" in bad["error"] and "Available columns" in bad["error"]
    assert out["agreement"] is None
    assert out["summary"] == f"summary from {config.SUMMARY_MODEL}"
    summary_prompt = client.calls[-1]["messages"][1]["content"]
    assert "a" in summary_prompt and "Followers gained" in summary_prompt


def test_model_error_text_is_reported_as_error(df: pd.DataFrame, sandbox: Sandbox) -> None:
    client = FakeClient(both("ERROR: Column not found"))

    out = pipeline.answer("salary", client=client, df=df, sandbox=sandbox)

    assert all(run["error"] for run in out["models"].values())
    assert all(run["declined"] for run in out["models"].values())
    assert out["agreement"] is True  # both say the question cannot be answered
    assert out["summary"] is None


def test_decline_versus_answer_is_a_disagreement(df: pd.DataFrame, sandbox: Sandbox) -> None:
    client = FakeClient({config.MODELS[0]: "df.nlargest(1, 'Followers gained')",
                         config.MODELS[1]: "ERROR: Column not found"})

    out = pipeline.answer("who earns most", client=client, df=df, sandbox=sandbox)

    assert out["agreement"] is False
    assert out["summary"] is None


def test_crash_is_not_a_decline(df: pd.DataFrame, sandbox: Sandbox) -> None:
    client = FakeClient(both("df['Money']"))

    out = pipeline.answer("who earns most", client=client, df=df, sandbox=sandbox)

    assert not any(run["declined"] for run in out["models"].values())
    assert out["agreement"] is None


def test_too_many_rows_stops_before_summaries(df: pd.DataFrame, sandbox: Sandbox, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "MAX_ROWS", 2)
    client = FakeClient(both("df"))

    out = pipeline.answer("everything", client=client, df=df, sandbox=sandbox)

    assert out["too_many_rows"] is True
    assert out["agreement"] is None
    assert out["summary"] is None
    assert len(client.calls) == 1  # first model's generation only, as in the original script


def test_answer_does_not_print_or_read_input(df: pd.DataFrame, sandbox: Sandbox, capsys: pytest.CaptureFixture[str],
                                             monkeypatch: pytest.MonkeyPatch) -> None:
    def no_input(*_: Any) -> str:
        raise AssertionError("pipeline.answer must not call input()")

    monkeypatch.setattr("builtins.input", no_input)
    pipeline.answer("q", client=FakeClient(both("df.head(1)")), df=df, sandbox=sandbox)

    assert capsys.readouterr().out == ""


def test_strip_fences() -> None:
    assert strip_fences("```python\ndf.head()\n```") == "df.head()"
    assert strip_fences("`df.head()`") == "df.head()"


@pytest.mark.parametrize("mode", ["zero_shot", "schema", "full"])
def test_prompt_modes(df: pd.DataFrame, mode: str) -> None:
    prompt = build_system_prompt(df, mode)  # type: ignore[arg-type]
    assert ("Followers gained" in prompt) == (mode != "zero_shot")
    assert ("Sample row" in prompt) == (mode == "full")
    assert ("EXAMPLES" in prompt) == (mode == "full")


@pytest.mark.parametrize("mode", ["zero_shot", "schema", "full"])
def test_v3_rules_are_in_every_mode_without_leaking_the_schema(df: pd.DataFrame, mode: str) -> None:
    prompt = build_system_prompt(df, mode)  # type: ignore[arg-type]
    assert "wrap each condition in parentheses" in prompt
    assert "not an index label" in prompt
    assert "even if a similar column exists" in prompt
    assert "a value inside an existing column" in prompt
    assert "instead of returning ERROR" not in prompt  # v2 wording made llama answer unanswerable questions
    if mode == "zero_shot":
        assert "Channel" not in prompt  # the schema stays out of the baseline


def test_comparison_example_only_in_full_prompt(df: pd.DataFrame) -> None:
    example = "df[df['Channel'].isin(['pokimane', 'Myth'])].nlargest(1, 'Watch time(Minutes)')"
    assert example in build_system_prompt(df, "full")
    assert example not in build_system_prompt(df, "schema")


def test_prompt_version_is_v3() -> None:
    assert config.PROMPT_VERSION == "v3"


def test_generate_code_passes_mode_prompt(df: pd.DataFrame) -> None:
    client = FakeClient(both("df.head()"))
    generate_code(client, config.MODELS[0], "q", df, mode="schema")
    assert client.calls[0]["messages"][0]["content"] == build_system_prompt(df, "schema")
    assert client.calls[0]["messages"][1] == {"role": "user", "content": "q"}


def test_rejected_code_is_reported_without_running(df: pd.DataFrame, sandbox: Sandbox) -> None:
    client = FakeClient({config.MODELS[0]: "df.to_csv('x.csv')", config.MODELS[1]: "df.head(1)"})

    out = pipeline.answer("save it", client=client, df=df, sandbox=sandbox)

    bad = out["models"][config.MODELS[0]]
    assert bad["result"] is None
    assert bad["error"].startswith("Rejected:")
    assert "to_csv" in bad["error"]
    assert out["agreement"] is None


def test_timeout_is_reported(df: pd.DataFrame) -> None:
    slow = "(df['Channel'] * 200).str.contains('(.+)+!')"
    with Sandbox(df, timeout=1) as sb:
        out = pipeline.answer("slow", client=FakeClient(both(slow)), df=df, sandbox=sb)

    assert all(run["error"].startswith("Timed out") for run in out["models"].values())
