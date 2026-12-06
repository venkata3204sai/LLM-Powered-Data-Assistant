"""Evaluation: run every setup over a question set, score each answer, and summarise the scores.

Scoring rules, fixed before any model run:

- Unanswerable question (``expected_code`` is null): correct only if the model declines (``ERROR...``).
  Crashing on a missing column is not counted as declining.
- Answerable question: correct if the executed result matches the expected one under any of these:
  1. the same data (``compare.results_equal``, with the question's ``ordered`` flag);
  2. the expected columns, with the same values, are all present (extra columns are allowed);
  3. one key column plus one value column on both sides, with only the value column's name differing
     (e.g. ``value_counts()`` vs ``groupby(...).count()``);
  4. row-selection questions (the expected result is a DataFrame): the same ``key_column`` values,
     e.g. the same streamers, in the same order if ``ordered``. A single value or a single row counts.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import pandas as pd

from data_assistant import config
from data_assistant.compare import normalise, results_equal
from data_assistant.pipeline import agreement, execute, run_model
from data_assistant.prompts import MODES
from data_assistant.sandbox import Sandbox, ValidationError, validate

PAIR_SETUP = "pair"
PAIR_SOURCE = "full"  # the pair reuses these outputs, no extra model calls


def load_questions(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def model_digests(client: Any, models: list[str]) -> dict[str, str]:
    """Digest of each model as Ollama reports it. ``llama3.2`` is listed as ``llama3.2:latest``."""
    listed = {m.model: m.digest for m in client.list().models}
    digests = {}
    for model in models:
        name = model if ":" in model else f"{model}:latest"
        if name not in listed:
            raise LookupError(f"model {model!r} is not available in Ollama: run `ollama pull {model}`")
        digests[model] = listed[name]
    return digests


# --- correctness ------------------------------------------------------------------------------------

def _plain(value: Any) -> Any:
    """numpy scalars to Python ones, so 'a' == np.str_('a') and comparisons by repr are stable."""
    return value.item() if hasattr(value, "item") and pd.api.types.is_scalar(value) else value


def _key_values(result: Any, key: str) -> list[Any] | None:
    """The key column's values in a result: a column, a named Series, one row, or one scalar."""
    if isinstance(result, pd.DataFrame):
        return result[key].tolist() if key in result.columns else None
    if isinstance(result, pd.Series):
        if result.name == key:
            return result.tolist()
        if result.index.name is None and key in result.index:  # a single row, e.g. df.loc[idxmax]
            return [result[key]]
        return None
    if pd.api.types.is_scalar(result):
        return [result]
    return None


def _same_keys(a: list[Any], b: list[Any], ordered: bool) -> bool:
    a, b = [_plain(v) for v in a], [_plain(v) for v in b]
    return a == b if ordered else sorted(a, key=repr) == sorted(b, key=repr)


def _single_value_equal(gen: pd.DataFrame, exp: pd.DataFrame, key: str | None, ordered: bool) -> bool:
    if key is None or key not in gen.columns or key not in exp.columns:
        return False
    gen_values = [c for c in gen.columns if c != key]
    exp_values = [c for c in exp.columns if c != key]
    if len(gen_values) != 1 or len(exp_values) != 1:
        return False
    return results_equal(gen.rename(columns={gen_values[0]: exp_values[0]}), exp, ordered)


def is_correct(generated: Any, expected: Any, ordered: bool, key_column: str | None) -> bool:
    """Whether an executed result answers the question (see the module docstring for the rules)."""
    if generated is None or expected is None:
        return False
    if results_equal(generated, expected, ordered):
        return True
    gen, exp = normalise(generated, ordered=True), normalise(expected, ordered=True)
    if set(exp.columns) <= set(gen.columns) and results_equal(gen[list(exp.columns)], exp, ordered):
        return True
    if _single_value_equal(gen, exp, key_column, ordered):
        return True
    if key_column and isinstance(expected, pd.DataFrame):
        gen_keys, exp_keys = _key_values(generated, key_column), _key_values(expected, key_column)
        return gen_keys is not None and exp_keys is not None and _same_keys(gen_keys, exp_keys, ordered)
    return False


def score(item: dict[str, Any], run: dict[str, Any], expected: Any) -> bool:
    if item["expected_code"] is None:
        return bool(run["declined"])
    if run["error"]:
        return False
    try:
        return is_correct(run["raw_result"], expected, item["ordered"], item["key_column"])
    except Exception:  # generated results can be any object; one that cannot be compared is wrong
        return False


# --- records ----------------------------------------------------------------------------------------

def _validates(code: str) -> bool:
    try:
        validate(code)
    except ValidationError:
        return False
    return True


def _base_record(item: dict[str, Any], setup: str, date: str) -> dict[str, Any]:
    return {"id": item["id"], "category": item["category"], "setup": setup, "date": date,
            "prompt_version": config.PROMPT_VERSION}


def model_record(item: dict[str, Any], setup: str, model: str, digest: str, run: dict[str, Any],
                 expected: Any, date: str) -> dict[str, Any]:
    return {
        **_base_record(item, setup, date),
        "model": model,
        "model_digest": digest,
        "generated_code": run["code"],
        "validated": _validates(run["code"]),
        "executed": run["error"] is None,
        "declined": run["declined"],
        "error": run["error"],
        "correct": score(item, run, expected),
        "agreed": None,
        "gen_ms": round(run["timings"]["generate_ms"], 1),
        "exec_ms": round(run["timings"]["execute_ms"], 1),
    }


def pair_record(item: dict[str, Any], runs: dict[str, dict[str, Any]], digests: dict[str, str],
                expected: Any, date: str) -> dict[str, Any]:
    """Both models together: an answer only when they agree, and then it is the shared answer."""
    models = list(runs)
    agreed = agreement(list(runs.values()), ordered=item["ordered"])
    return {
        **_base_record(item, PAIR_SETUP, date),
        "model": "+".join(models),
        "model_digest": "+".join(digests[m] for m in models),
        "generated_code": None,  # see the per-model lines of the source setup
        "validated": all(_validates(run["code"]) for run in runs.values()),
        "executed": all(run["error"] is None for run in runs.values()),
        "declined": all(run["declined"] for run in runs.values()),
        "error": None,
        "correct": bool(agreed) and score(item, runs[models[0]], expected),
        "agreed": agreed,
        # the sum of the per-model lines as recorded (rounded), so re-scoring reproduces it
        "gen_ms": round(sum(round(run["timings"]["generate_ms"], 1) for run in runs.values()), 1),
        "exec_ms": round(sum(round(run["timings"]["execute_ms"], 1) for run in runs.values()), 1),
    }


def _expected_results(items: list[dict[str, Any]], sandbox: Sandbox) -> dict[str, Any]:
    return {item["id"]: sandbox.run(item["expected_code"]) if item["expected_code"] else None for item in items}


def _pair_records(items: list[dict[str, Any]], source_runs: dict[str, dict[str, dict[str, Any]]],
                  digests: dict[str, str], expected: dict[str, Any], date: str) -> Iterator[dict[str, Any]]:
    for item in items:
        if len(source_runs[item["id"]]) >= 2:
            yield pair_record(item, source_runs[item["id"]], digests, expected[item["id"]], date)


def evaluate(client: Any, df: pd.DataFrame, items: list[dict[str, Any]], sandbox: Sandbox,
             models: list[str], digests: dict[str, str], date: str,
             setups: Iterable[str] = MODES) -> Iterator[dict[str, Any]]:
    """Yield one record per question x setup x model, then one pair record per question.

    Loops model-first so Ollama does not swap models between calls.
    """
    setups = list(setups)
    expected = _expected_results(items, sandbox)
    source_runs: dict[str, dict[str, dict[str, Any]]] = {item["id"]: {} for item in items}
    for model in models:
        for setup in setups:
            for item in items:
                run = run_model(client, model, item["question"], df, setup, sandbox)  # type: ignore[arg-type]
                if setup == PAIR_SOURCE:
                    source_runs[item["id"]][model] = run
                yield model_record(item, setup, model, digests[model], run, expected[item["id"]], date)
    yield from _pair_records(items, source_runs, digests, expected, date)


def rescore(saved: list[dict[str, Any]], items: list[dict[str, Any]], df: pd.DataFrame,
            sandbox: Sandbox) -> list[dict[str, Any]]:
    """Score saved per-model records again, without calling any model: re-run each generated_code in
    the sandbox, rebuild the model and pair records, and keep the original timings.

    For when scoring changes or a run stopped after generating. A record whose code now fails or
    succeeds differently from the original run gets ``"rescore_mismatch": true``.
    """
    by_id = {item["id"]: item for item in items}
    expected = _expected_results(items, sandbox)
    source_runs: dict[str, dict[str, dict[str, Any]]] = {item["id"]: {} for item in items}
    digests: dict[str, str] = {}
    out = []
    for old in saved:
        item, code = by_id[old["id"]], old["generated_code"]
        raw, error = execute(code, df, sandbox)
        run = {"code": code, "raw_result": raw, "error": error, "declined": code.startswith("ERROR"),
               "timings": {"generate_ms": old["gen_ms"], "execute_ms": old["exec_ms"]}}
        record = model_record(item, old["setup"], old["model"], old["model_digest"], run,
                              expected[item["id"]], old["date"])
        if error != old["error"]:
            record["rescore_mismatch"] = True
        if old["setup"] == PAIR_SOURCE:
            source_runs[item["id"]][old["model"]] = run
        digests[old["model"]] = old["model_digest"]
        out.append(record)
    date = saved[0]["date"] if saved else ""
    return out + list(_pair_records(items, source_runs, digests, expected, date))


# --- summary ----------------------------------------------------------------------------------------

def _frac(hits: pd.Series) -> str:
    n = len(hits)
    if n == 0:
        return "–"
    k = int(hits.sum())
    return f"{k}/{n} ({100 * k / n:.0f}%)"


def _table(header: list[str], rows: list[list[Any]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return lines


def _setup_models(frame: pd.DataFrame) -> list[tuple[str, str]]:
    order = {setup: i for i, setup in enumerate([*MODES, PAIR_SETUP])}
    pairs = frame[["setup", "model"]].drop_duplicates().itertuples(index=False)
    return sorted(((s, m) for s, m in pairs), key=lambda sm: (order.get(sm[0], 99), sm[1]))


def _answerable_section(models: pd.DataFrame) -> list[str]:
    answerable = models[models["category"] != "unanswerable"]
    rows = []
    for setup, model in _setup_models(answerable):
        g = answerable[(answerable["setup"] == setup) & (answerable["model"] == model)]
        rows.append([setup, model, len(g), _frac(g["validated"]), _frac(g["executed"]), _frac(g["correct"])])
    n = answerable["id"].nunique()
    return [f"## Answerable questions (n={n})", "",
            *_table(["Setup", "Model", "n", "Validated", "Executed", "Correct"], rows), ""]


def _unanswerable_section(models: pd.DataFrame) -> list[str]:
    unanswerable = models[models["category"] == "unanswerable"]
    rows = [[s, m, _frac(unanswerable[(unanswerable["setup"] == s) & (unanswerable["model"] == m)]["correct"])]
            for s, m in _setup_models(unanswerable)]
    n = unanswerable["id"].nunique()
    return [f"## Unanswerable questions (n={n}): returned ERROR", "",
            *_table(["Setup", "Model", "Returned ERROR"], rows), ""]


def _pair_section(models: pd.DataFrame, pairs: pd.DataFrame) -> list[str]:
    if pairs.empty:
        return []
    source = models[models["setup"] == PAIR_SOURCE].pivot(index="id", columns="model", values="correct")
    names = list(source.columns)
    groups = {"Agree": pairs["agreed"] == True, "Disagree": pairs["agreed"] == False,  # noqa: E712
              "One or both failed": pairs["agreed"].isna()}
    rows = []
    for label, mask in groups.items():
        ids = pairs.loc[mask, "id"]
        rows.append([label, len(ids), _frac(pairs.loc[mask, "correct"]) if label == "Agree" else "–",
                     *(_frac(source.loc[ids, name]) for name in names)])
    agreed = pairs[pairs["agreed"] == True]  # noqa: E712
    n = len(pairs)
    return [
        f"## Pair: {' + '.join(names)}, `{PAIR_SOURCE}` prompt (n={n}, all questions)", "",
        f"- Agreement: {_frac(pairs['agreed'] == True)}",  # noqa: E712
        f"- Answer only when they agree: coverage {_frac(pairs['agreed'] == True)}, "  # noqa: E712
        f"accuracy {_frac(agreed['correct'])}",
        "",
        *_table(["Models", "n", "Shared answer correct", *(f"{name} correct" for name in names)], rows),
        "",
    ]


def _latency_section(models: pd.DataFrame) -> list[str]:
    rows = []
    for setup, model in _setup_models(models):
        g = models[(models["setup"] == setup) & (models["model"] == model)]
        rows.append([setup, model, f"{g['gen_ms'].mean():.0f}", f"{g['gen_ms'].quantile(0.95):.0f}",
                     f"{g['exec_ms'].mean():.0f}", f"{g['exec_ms'].quantile(0.95):.0f}"])
    return ["## Latency (ms, all questions)", "",
            *_table(["Setup", "Model", "Generate mean", "Generate p95", "Execute mean", "Execute p95"], rows),
            ""]


def _category_section(frame: pd.DataFrame) -> list[str]:
    full = frame[frame["setup"].isin([PAIR_SOURCE, PAIR_SETUP])]
    if full.empty:
        return []
    columns = [m for _, m in _setup_models(full)]
    rows = []
    for category in sorted(full["category"].unique()):
        g = full[full["category"] == category]
        rows.append([category, g["id"].nunique(), *(_frac(g[g["model"] == m]["correct"]) for m in columns)])
    return [f"## Accuracy by category (`{PAIR_SOURCE}` prompt)", "",
            *_table(["Category", "n", *columns], rows), ""]


def summarise(records: list[dict[str, Any]], meta: dict[str, str]) -> str:
    """Markdown report of the metrics. ``meta`` holds set, date, commit, command and an optional note."""
    frame = pd.DataFrame(records)
    models = frame[frame["setup"] != PAIR_SETUP]
    pairs = frame[frame["setup"] == PAIR_SETUP]
    digests = models[["model", "model_digest"]].drop_duplicates().itertuples(index=False)
    header = [
        f"# Evaluation: {meta['set']} set, {meta['date']}",
        "",
        f"- Command: `{meta['command']}`",
        f"- Commit: `{meta['commit']}`",
        f"- Prompt version: `{config.PROMPT_VERSION}`; temperature {config.TEMPERATURE}, seed {config.SEED}",
        f"- Questions: {frame['id'].nunique()}",
        *([f"- {meta['note']}"] if meta.get("note") else []),
        *(f"- `{model}`: `{digest}`" for model, digest in digests),
        "",
    ]
    return "\n".join([*header, *_answerable_section(models), *_unanswerable_section(models),
                      *_pair_section(models, pairs), *_latency_section(models), *_category_section(frame)])
