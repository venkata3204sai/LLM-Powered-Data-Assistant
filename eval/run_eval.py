"""Run the evaluation: every prompt setup x model, plus the pair, over one question set.

    python eval/run_eval.py                 # dev set (prompts may be tuned on it)
    python eval/run_eval.py --set test      # test set: run once, when the prompts are final

Writes eval/results/<date>-<set>-<prompt version>.jsonl (one line per question x setup x model) and
eval/results/<date>-<set>-<prompt version>-summary.md. Needs Ollama running with the models in config.MODELS.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from data_assistant import config, evaluation  # noqa: E402
from data_assistant.sandbox import Sandbox  # noqa: E402

DATA_DIR = ROOT / "eval" / "data"
RESULTS_DIR = ROOT / "eval" / "results"


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", choices=["dev", "test"], default="dev", dest="question_set")
    parser.add_argument("--overwrite", action="store_true", help="replace today's results for this set and prompt version")
    return parser.parse_args(argv)


def git_commit() -> str:
    """Short commit hash, marked dirty if there are uncommitted changes to tracked files."""
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()

    commit = git("rev-parse", "--short", "HEAD") or "unknown"
    return commit + ("-dirty" if git("status", "--porcelain", "--untracked-files=no") else "")


def main(argv: list[str]) -> int:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    args = parse_args(argv)
    today = date.today().isoformat()
    stem = f"{today}-{args.question_set}-{config.PROMPT_VERSION}"
    out_path = RESULTS_DIR / f"{stem}.jsonl"
    summary_path = RESULTS_DIR / f"{stem}-summary.md"
    if out_path.exists() and not args.overwrite:
        print(f"{out_path} already exists; pass --overwrite to replace it.")
        return 1

    items = evaluation.load_questions(DATA_DIR / f"{args.question_set}.jsonl")
    df = config.load_dataframe()
    client = config.make_client()
    digests = evaluation.model_digests(client, config.MODELS)
    total = len(items) * len(config.MODELS) * 3
    print(f"{args.question_set}: {len(items)} questions, {total} generations, models {config.MODELS}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    records = []
    with Sandbox(df) as sandbox, out_path.open("w", encoding="utf-8") as out:
        for record in evaluation.evaluate(client, df, items, sandbox, config.MODELS, digests, today):
            records.append(record)
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()  # keep finished lines if the run is interrupted
            mark = "ok " if record["correct"] else "BAD"
            print(f"[{len(records):>3}] {mark} {record['setup']:<9} {record['model']:<17} {record['id']}")

    command = "python eval/run_eval.py" + (" --set test" if args.question_set == "test" else "")
    meta = {"set": args.question_set, "date": today, "commit": git_commit(), "command": command}
    summary_path.write_text(evaluation.summarise(records, meta), encoding="utf-8")
    print(f"\nWrote {out_path.relative_to(ROOT)} and {summary_path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
