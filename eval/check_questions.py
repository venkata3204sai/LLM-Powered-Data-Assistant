"""Check the evaluation question sets and show every expected answer, for review.

    python eval/check_questions.py              # both sets
    python eval/check_questions.py test         # one set

Checks: required fields, unique ids, known categories, category counts, no question in both sets,
and that every expected_code passes the sandbox and runs. Then prints each question with its answer.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from data_assistant import config  # noqa: E402
from data_assistant.compare import to_frame  # noqa: E402
from data_assistant.sandbox import Sandbox  # noqa: E402

DATA_DIR = Path(__file__).resolve().parent / "data"
SETS = ("dev", "test")
REQUIRED = ("id", "question", "category", "expected_code", "ordered", "key_column")
TEST_MIX = {
    "max_min": 6, "top_k": 8, "filter_single": 8, "filter_multi": 8,
    "groupby": 8, "comparison": 5, "unanswerable": 5, "paraphrase": 2,
}
PREVIEW_ROWS = 6


def load(name: str) -> list[dict[str, Any]]:
    path = DATA_DIR / f"{name}.jsonl"
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def schema_problems(items: list[dict[str, Any]]) -> list[str]:
    problems = []
    ids = Counter(item.get("id") for item in items)
    problems += [f"duplicate id {i}" for i, n in ids.items() if n > 1]
    for item in items:
        qid = item.get("id", "?")
        problems += [f"{qid}: missing {field}" for field in REQUIRED if field not in item]
        if item.get("category") not in TEST_MIX:
            problems.append(f"{qid}: unknown category {item.get('category')!r}")
        unanswerable = item.get("category") == "unanswerable"
        if unanswerable != (item.get("expected_code") is None):
            problems.append(f"{qid}: expected_code must be null exactly for unanswerable questions")
        if unanswerable and item.get("expected") != "ERROR":
            problems.append(f"{qid}: unanswerable needs \"expected\": \"ERROR\"")
    return problems


def preview(result: Any, key_column: str | None) -> str:
    if isinstance(result, pd.Series) and result.index.name is not None:
        frame = result.reset_index()
    else:
        frame = to_frame(result)
    rows = len(frame)
    if key_column and key_column in frame.columns:
        shown = frame[key_column].head(PREVIEW_ROWS).tolist()
        more = f" ... (+{rows - PREVIEW_ROWS})" if rows > PREVIEW_ROWS else ""
        return f"{rows} row(s), {key_column}: {shown}{more}"
    return f"{rows} row(s)\n" + frame.head(PREVIEW_ROWS).to_string(index=False)


def review(name: str, items: list[dict[str, Any]], sandbox: Sandbox) -> int:
    print(f"\n{'=' * 30} {name}: {len(items)} questions {'=' * 30}")
    print("categories:", dict(Counter(item["category"] for item in items)))
    failures = 0
    for item in items:
        print(f"\n[{item['id']}] ({item['category']}) {item['question']}")
        code = item["expected_code"]
        if code is None:
            print("    expected: ERROR")
            continue
        print(f"    code: {code}   ordered={item['ordered']} key={item['key_column']}")
        try:
            result = sandbox.run(code)
        except Exception as e:  # report every broken expected_code, not only the first
            failures += 1
            print(f"    !! FAILED: {type(e).__name__}: {e}")
            continue
        print("    " + preview(result, item["key_column"]).replace("\n", "\n    "))
    return failures


def main(names: list[str]) -> int:
    sys.stdout.reconfigure(encoding="utf-8")  # channel names include Korean, Thai, ... (Windows consoles)
    sets = {name: load(name) for name in names}
    problems = [f"{name}: {p}" for name, items in sets.items() for p in schema_problems(items)]
    if "test" in sets:
        counts = Counter(item["category"] for item in sets["test"])
        problems += [f"test: {cat} has {counts.get(cat, 0)}, plan says {n}"
                     for cat, n in TEST_MIX.items() if counts.get(cat, 0) != n]
    if len(sets) == 2:
        shared = {i["question"].lower() for i in sets["dev"]} & {i["question"].lower() for i in sets["test"]}
        problems += [f"question in both sets: {q}" for q in sorted(shared)]

    df = config.load_dataframe()
    with Sandbox(df) as sandbox:
        failures = sum(review(name, items, sandbox) for name, items in sets.items())

    print("\n" + "=" * 70)
    for p in problems:
        print("PROBLEM:", p)
    print(f"{len(problems)} schema problem(s), {failures} expected_code failure(s)")
    return 1 if problems or failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:] or list(SETS)))
