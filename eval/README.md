# Evaluation

## Models

Generation settings for every call: `temperature=0`, `seed=42` (see `data_assistant/config.py`).

Recorded 2026-12-05, Ollama 0.40.21. `ollama list`:

```
NAME               ID              SIZE      MODIFIED
gemma:7b           a72c7f4d0a15    5.0 GB    3 minutes ago
llama3.2:latest    a80c4f17acd5    2.0 GB    13 minutes ago
```

Full digests (from `GET /api/tags`):

| Model | Tag | Digest |
|---|---|---|
| gemma | 7b | `sha256:a72c7f4d0a15522df81486d13ce432c79e191bda2558d024fbad4362c4f7cbf8` |
| llama3.2 | latest | `sha256:a80c4f17acd55265feec403c7aef86be0c25983ab279d83f3bcd3abbcb5b8b72` |

If `ollama pull` changes a digest, earlier results are not comparable with new ones.

## Question sets

- `data/dev.jsonl`: 15 questions. Prompts may be tuned on these.
- `data/test.jsonl`: 50 questions. Run once, when the prompts are final.

`python eval/check_questions.py` validates both files and runs every `expected_code` through the sandbox.

## Running

```bash
python eval/run_eval.py              # dev set
python eval/run_eval.py --set test   # test set
```

Each run makes 3 setups × 2 models generations per question:

| Setup | Prompt |
|---|---|
| `zero_shot` | question + "df is a pandas DataFrame", no schema |
| `schema` | + column names |
| `full` | + sample row + few-shot examples (what the chatbot uses) |
| `pair` | both models' `full` outputs combined: an answer only when their executed results agree. No extra model calls |

Output, in `results/`:
- `<date>-<set>-<prompt version>.jsonl`: one line per question × setup × model (and one `pair` line per question): `id, category,
  setup, model, model_digest, prompt_version, date, generated_code, validated, executed, declined, error, correct,
  agreed (pair only), gen_ms, exec_ms`. Lines are written as they finish, so an interrupted run keeps its progress.
- `<date>-<set>-<prompt version>-summary.md`: the metrics, with the command, commit (`-dirty` if tracked files had uncommitted
  changes), prompt version and model digests.

An existing results file for the same date, set and prompt version is not overwritten unless `--overwrite` is passed.

## Scoring rules

Fixed before any model was run (`data_assistant/evaluation.py`):

- **Unanswerable** (`expected_code` is null): correct only if the model declines with `ERROR...`. Crashing on a
  missing column does not count as declining.
- **Answerable**: correct if the executed result matches the expected one under any of these rules:
  1. the same data (`compare.results_equal`, using the question's `ordered` flag);
  2. every expected column is present with the same values (extra columns are allowed);
  3. one key column plus one value column on both sides, where only the value column's name differs
     (e.g. `value_counts()` vs `groupby(...).count()`);
  4. row-selection questions (the expected result is a DataFrame): the same `key_column` values (e.g. the same
     streamers), in the same order if `ordered`. A single value or a single row counts.
- **Validated** means the code passes the sandbox's allow-list. A decline is not code, so it is neither validated
  nor executed; those rates are reported for answerable questions only.
- **Pair**: `agreed` uses the pipeline's own rule (executed results equal, or both declined; unknown if either
  failed). It is stricter than the scoring rules above, so two answers that are both scored correct can still
  disagree, e.g. a full row vs. only its `Channel` column.

## Prompt versions

Tuned on the dev set only. Each version's dev results are in `results/`.

| Version | Change | Dev correct, `full` (llama3.2 / gemma:7b) |
|---|---|---|
| v1 | original prompt | 10/14 / 10/14 |
| v2 | rules: value filters, parenthesised conditions, no bare idxmax/idxmin; comparison example | 11/14 / 10/14 |
| v3 | value rule limited to channel names and languages; missing data means ERROR even if a similar column exists | 12/14 / 11/14 |

v3 is frozen for the test run. On the one unanswerable dev question, llama3.2 declined with v1 but substitutes
`Views gained` for donations with v2 and v3. The test set's 5 unanswerable questions measure this properly.

## Test run

Run once with prompt v3 at commit `15195a8`: `python eval/run_eval.py --set test`. All 300 generations finished,
then the harness crashed while scoring the pair on t36: `compare.normalise` failed on a result whose index was
named like its column (fixed in `f4e42b2`). The saved answers were re-scored without new model calls:
`python eval/run_eval.py --set test --rescore eval/results/2026-12-06-test-v3.jsonl`. Every answer ran as in
the original run, and no verdict that the original run had recorded changed.

- `results/2026-12-06-test-v3.jsonl`: the original run (300 model lines, 35 of 50 pair lines)
- `results/2026-12-06-test-v3-rescored.jsonl` and `-rescored-summary.md`: the complete scores, used for reporting

One generation (t35, llama3.2, `schema`) took 425 s against 2–7 s for the rest, most likely a stall on the
machine rather than the model. It is left in the data; it raises that row's mean generation time.
