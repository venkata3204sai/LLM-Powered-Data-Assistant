"""Evaluation harness tests: scoring rules, records, pair logic and the summary. No Ollama needed."""

from __future__ import annotations

from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest

from data_assistant import config, evaluation
from data_assistant.evaluation import is_correct
from data_assistant.sandbox import Sandbox

LLAMA, GEMMA = config.MODELS


@pytest.fixture(scope="module")
def df() -> pd.DataFrame:
    return pd.DataFrame({
        "Channel": ["a", "b", "c", "d"],
        "Followers": [10, 40, 30, 20],
        "Language": ["English", "English", "Swedish", "Swedish"],
        "Mature": [True, False, True, False],
    })


@pytest.fixture(scope="module")
def sandbox(df: pd.DataFrame) -> Iterator[Sandbox]:
    with Sandbox(df, timeout=5) as sb:
        yield sb


def run(sandbox: Sandbox, code: str) -> Any:
    return sandbox.run(code)


# --- is_correct -------------------------------------------------------------------------------------

@pytest.mark.parametrize("generated, expected, ordered, key", [
    # identical result
    ("df.nlargest(2, 'Followers')", "df.nlargest(2, 'Followers')", True, "Channel"),
    # same rows written differently
    ("df.sort_values('Followers', ascending=False).head(2)", "df.nlargest(2, 'Followers')", True, "Channel"),
    # row selection: only the key column returned
    ("df.nlargest(2, 'Followers')['Channel']", "df.nlargest(2, 'Followers')", True, "Channel"),
    ("df.nlargest(2, 'Followers')[['Channel', 'Followers']]", "df.nlargest(2, 'Followers')", True, "Channel"),
    # filter: row order does not matter
    ("df[df['Language'] == 'Swedish'].sort_values('Followers')", "df[df['Language'] == 'Swedish']", False, "Channel"),
    # single answer given as a scalar or a row
    ("df.loc[df['Followers'].idxmax(), 'Channel']", "df[df['Followers'] == df['Followers'].max()]", True, "Channel"),
    ("df.loc[df['Followers'].idxmax()]", "df[df['Followers'] == df['Followers'].max()]", True, "Channel"),
    # group-by: frame instead of series, extra columns, different value column name
    ("df.groupby('Language')['Followers'].mean().reset_index()", "df.groupby('Language')['Followers'].mean()", False, "Language"),
    ("df.groupby('Language').mean(numeric_only=True)", "df.groupby('Language')['Followers'].mean()", False, "Language"),
    ("df['Mature'].value_counts()", "df.groupby('Mature')['Channel'].count()", False, "Mature"),
])
def test_correct_answers(sandbox: Sandbox, generated: str, expected: str, ordered: bool, key: str) -> None:
    assert is_correct(run(sandbox, generated), run(sandbox, expected), ordered, key)


@pytest.mark.parametrize("generated, expected, ordered, key", [
    # wrong rows
    ("df.nsmallest(2, 'Followers')", "df.nlargest(2, 'Followers')", True, "Channel"),
    # right rows, wrong order, for a ranking question
    ("df.nlargest(2, 'Followers').iloc[[1, 0]]", "df.nlargest(2, 'Followers')", True, "Channel"),
    # one row missing from a filter
    ("df[df['Followers'] > 25]", "df[df['Followers'] > 15]", False, "Channel"),
    # the value instead of the streamer
    ("df['Followers'].max()", "df[df['Followers'] == df['Followers'].max()]", True, "Channel"),
    # wrong aggregate, same groups
    ("df.groupby('Language')['Followers'].sum()", "df.groupby('Language')['Followers'].mean()", False, "Language"),
    # right groups only, values missing
    ("df['Language'].unique()", "df.groupby('Language')['Followers'].mean()", False, "Language"),
])
def test_wrong_answers(sandbox: Sandbox, generated: str, expected: str, ordered: bool, key: str) -> None:
    assert not is_correct(run(sandbox, generated), run(sandbox, expected), ordered, key)


def test_no_result_is_never_correct(sandbox: Sandbox) -> None:
    assert not is_correct(None, run(sandbox, "df.head(1)"), True, "Channel")


# --- running and records ----------------------------------------------------------------------------

class FakeClient:
    """Returns fixed code per (model, question) for generation calls, and a model list with digests."""

    def __init__(self, code: dict[tuple[str, str], str]) -> None:
        self.code = code
        self.calls: list[dict[str, Any]] = []

    def chat(self, model: str, messages: list[dict[str, str]], options: dict[str, Any] | None = None) -> Any:
        self.calls.append({"model": model, "messages": messages, "options": options})
        content = self.code[(model, messages[1]["content"])]
        return SimpleNamespace(message=SimpleNamespace(content=content))

    def list(self) -> Any:
        return SimpleNamespace(models=[
            SimpleNamespace(model="llama3.2:latest", digest="sha256:llama"),
            SimpleNamespace(model="gemma:7b", digest="sha256:gemma"),
        ])


ITEMS = [
    {"id": "q1", "question": "top 2 by followers", "category": "top_k",
     "expected_code": "df.nlargest(2, 'Followers')", "ordered": True, "key_column": "Channel"},
    {"id": "q2", "question": "swedish streamers", "category": "filter_single",
     "expected_code": "df[df['Language'] == 'Swedish']", "ordered": False, "key_column": "Channel"},
    {"id": "q3", "question": "who earns most", "category": "unanswerable",
     "expected_code": None, "expected": "ERROR", "ordered": False, "key_column": None},
]

CODE = {
    # q1: both right
    (LLAMA, "top 2 by followers"): "df.nlargest(2, 'Followers')",
    (GEMMA, "top 2 by followers"): "df.sort_values('Followers', ascending=False).head(2)",
    # q2: both right, different row order (an unordered question, so they agree)
    (LLAMA, "swedish streamers"): "df[df['Language'] == 'Swedish']",
    (GEMMA, "swedish streamers"): "df[df['Language'] == 'Swedish'].sort_values('Followers')",
    # q3: llama declines (right), gemma writes code that is rejected
    (LLAMA, "who earns most"): "ERROR: Column not found",
    (GEMMA, "who earns most"): "df.to_csv('x.csv')",
}


def test_model_digests_match_untagged_names() -> None:
    assert evaluation.model_digests(FakeClient({}), [LLAMA, GEMMA]) == {LLAMA: "sha256:llama", GEMMA: "sha256:gemma"}


def test_model_digests_fail_for_a_missing_model() -> None:
    with pytest.raises(LookupError, match="mistral"):
        evaluation.model_digests(FakeClient({}), ["mistral"])


@pytest.fixture(scope="module")
def records(df: pd.DataFrame, sandbox: Sandbox) -> list[dict[str, Any]]:
    client = FakeClient(CODE)
    return list(evaluation.evaluate(client, df, ITEMS, sandbox, models=[LLAMA, GEMMA],
                                    digests={LLAMA: "sha256:llama", GEMMA: "sha256:gemma"}, date="2026-12-06"))


def find(records: list[dict[str, Any]], qid: str, setup: str, model: str) -> dict[str, Any]:
    [record] = [r for r in records if r["id"] == qid and r["setup"] == setup and r["model"] == model]
    return record


def test_one_record_per_question_setup_and_model_plus_pair(records: list[dict[str, Any]]) -> None:
    assert len(records) == 3 * 3 * 2 + 3
    assert {r["setup"] for r in records} == {"zero_shot", "schema", "full", "pair"}


def test_record_fields(records: list[dict[str, Any]]) -> None:
    record = find(records, "q1", "schema", LLAMA)
    assert record["model_digest"] == "sha256:llama"
    assert record["prompt_version"] == config.PROMPT_VERSION
    assert record["generated_code"] == "df.nlargest(2, 'Followers')"
    assert record["validated"] is True and record["executed"] is True
    assert record["error"] is None and record["correct"] is True
    assert record["agreed"] is None
    assert record["gen_ms"] >= 0 and record["exec_ms"] >= 0
    assert record["date"] == "2026-12-06" and record["category"] == "top_k"


def test_records_are_json_serialisable(records: list[dict[str, Any]]) -> None:
    import json
    for record in records:
        json.dumps(record)


def test_decline_on_unanswerable_is_correct(records: list[dict[str, Any]]) -> None:
    record = find(records, "q3", "full", LLAMA)
    assert record["correct"] is True
    assert record["declined"] is True
    assert record["executed"] is False


def test_rejected_code_is_not_validated(records: list[dict[str, Any]]) -> None:
    record = find(records, "q3", "full", GEMMA)
    assert record["validated"] is False and record["executed"] is False
    assert record["error"].startswith("Rejected:")
    assert record["correct"] is False


def test_pair_agrees_on_unordered_question(records: list[dict[str, Any]]) -> None:
    pair = find(records, "q2", "pair", f"{LLAMA}+{GEMMA}")
    assert pair["agreed"] is True and pair["correct"] is True
    assert pair["model_digest"] == "sha256:llama+sha256:gemma"


def test_pair_with_a_failure_has_unknown_agreement(records: list[dict[str, Any]]) -> None:
    pair = find(records, "q3", "pair", f"{LLAMA}+{GEMMA}")
    assert pair["agreed"] is None and pair["correct"] is False


def test_every_generation_uses_temperature_zero_and_seed(df: pd.DataFrame, sandbox: Sandbox) -> None:
    client = FakeClient(CODE)
    list(evaluation.evaluate(client, df, ITEMS[:1], sandbox, models=[LLAMA, GEMMA],
                             digests={LLAMA: "x", GEMMA: "y"}, date="d"))
    assert len(client.calls) == 6  # 3 setups x 2 models; pair reuses the full outputs
    assert all(call["options"] == {"temperature": 0, "seed": 42} for call in client.calls)


# --- summary ----------------------------------------------------------------------------------------

def test_summary_reports_each_metric(records: list[dict[str, Any]]) -> None:
    text = evaluation.summarise(records, {"set": "dev", "date": "2026-12-06", "commit": "abc1234",
                                          "command": "python eval/run_eval.py"})
    assert "abc1234" in text and "python eval/run_eval.py" in text
    assert "sha256:llama" in text and config.PROMPT_VERSION in text
    # answerable: q1, q2 correct for both models in every setup
    assert f"| full | {LLAMA} | 2 | 2/2 (100%) | 2/2 (100%) | 2/2 (100%) |" in text
    # unanswerable reported separately
    assert f"| full | {LLAMA} | 1/1 (100%) |" in text
    assert f"| full | {GEMMA} | 0/1 (0%) |" in text
    # pair: 2 of 3 agreed, both correct
    assert "Agreement: 2/3 (67%)" in text
    assert "coverage 2/3 (67%), accuracy 2/2 (100%)" in text
    assert "p95" in text
    assert "| top_k | 1 |" in text


# --- re-scoring saved records -----------------------------------------------------------------------

def test_rescore_reproduces_the_records_without_model_calls(records: list[dict[str, Any]], df: pd.DataFrame,
                                                             sandbox: Sandbox) -> None:
    saved = [r for r in records if r["setup"] != "pair"]

    rescored = evaluation.rescore(saved, ITEMS, df, sandbox)

    assert rescored == records  # same verdicts, same pair lines, timings kept from the run


def test_rescore_marks_answers_that_no_longer_run_the_same(records: list[dict[str, Any]], df: pd.DataFrame,
                                                         sandbox: Sandbox) -> None:
    saved = [dict(r) for r in records if r["setup"] != "pair"]
    saved[0]["error"] = "Timed out: query did not finish within 5s"

    rescored = evaluation.rescore(saved, ITEMS, df, sandbox)

    assert rescored[0]["rescore_mismatch"] is True
    assert "rescore_mismatch" not in rescored[1]


def test_summary_shows_an_optional_note(records: list[dict[str, Any]]) -> None:
    meta = {"set": "dev", "date": "d", "commit": "c", "command": "x", "note": "Re-scored from run.jsonl"}
    assert "- Re-scored from run.jsonl" in evaluation.summarise(records, meta)
