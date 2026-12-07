# LLM-Powered Data Assistant: Twitch Data Analysis

<p align="left"> <img src="https://img.shields.io/badge/Python-3.11-blue.svg" alt="Python Version"> <img src="https://img.shields.io/badge/Framework-Ollama-red.svg" alt="Framework"> <img src="https://img.shields.io/badge/Models-Llama3.2%20%7C%20Gemma7B-green.svg" alt="Models Used"> </p>

Ask questions about a dataset of the top 1,000 Twitch streamers in plain English. Two local LLMs (Llama 3.2 and
Gemma 7B, served by Ollama) each translate the question into one line of pandas. The code runs in a sandbox, the
two results are compared, and when there is a single answer an LLM summarises it.

The project includes an evaluation on 50 held-out questions: how often each model is right, how often the two
agree, and what happens when they do.

## How it works

```
question
   │
   ├─► llama3.2 ─► pandas code ─┐
   │                            ├─► sandbox: validate + run ─► compare results ─► summary (llama3.2)
   └─► gemma:7b ─► pandas code ─┘
```

1. **Generate.** Each model gets the question, the column names, a sample row and three examples, and returns one
   line of pandas, or `ERROR: Column not found` if the dataset cannot answer it.
2. **Run in the sandbox.** The code is checked against an allow-list and run in a separate process with a
   time limit (see [Sandbox](#sandbox)).
3. **Compare.** The two *executed results* are compared directly (`data_assistant/compare.py`), ignoring index,
   column order and float noise. Both models declining also counts as agreeing.
4. **Summarise.** If the models agree, or only one produced a result, Llama 3.2 writes a short summary. If they
   disagree, the chatbot shows both results and says so instead of picking one.

Every model call uses `temperature=0` and `seed=42`.

## Setup

```bash
conda create -n data-assistant python=3.11
conda activate data-assistant
pip install -r requirements.txt

# Ollama must be installed and running: https://ollama.com/download
ollama pull llama3.2
ollama pull gemma:7b
```

The exact model digests used for the results below are listed in [`eval/README.md`](eval/README.md).

## Usage

```bash
python cli.py                              # interactive chatbot
pytest                                     # unit tests (no Ollama needed: they use a fake client)
python eval/run_eval.py                    # evaluation on the dev set
python eval/run_eval.py --set test         # evaluation on the test set
python eval/check_questions.py             # validate the question sets and show every expected answer
```

Example questions:
- "Top 5 streamers by followers gained"
- "Which partnered Portuguese streamers have average viewers above 10,000?"
- "What is the average watch time per language?"
- "Who has more followers, TimTheTatman or NICKMERCS?"

## Repository structure

```
data_assistant/
  config.py        models, temperature/seed, prompt version, data path
  prompts.py       prompt for each setup: zero_shot | schema | full
  generate.py      ask a model for one line of pandas
  sandbox.py       validate and run generated code
  compare.py       compare two executed results
  pipeline.py      answer(question) -> dict (code, result, error, agreement, summary, timings)
  summarize.py     the final LLM summary
  evaluation.py    scoring rules, evaluation records and metrics
cli.py             interactive chatbot, a thin wrapper around pipeline.answer()
eval/
  data/            dev.jsonl (15 questions), test.jsonl (50 questions)
  results/         every evaluation run: one JSONL line per answer, plus a summary
  run_eval.py      run the evaluation
  check_questions.py
  README.md        model digests, scoring rules, prompt versions, notes on the test run
tests/             pytest suite
twitchdata-update.csv   the dataset (read-only)
```

## Sandbox

The original version ran generated code with `eval(code, {"__builtins__": {}}, {"df": df})`. That blocks `open`
and `__import__`, but not `df.to_csv("x.csv")` (writing files through pandas), `df.__class__.__init__.__globals__`
(dunder attributes lead back to modules), `df.query(...)` / `df.eval(...)` (a second expression language), or
code that never finishes.

`data_assistant/sandbox.py` now uses three layers:

1. **Parse.** `ast.parse(code, mode="eval")` accepts a single expression only, so statements, assignments and
   imports fail.
2. **Allow-list the syntax tree.** Only listed node types are allowed (no lambdas, comprehensions, f-strings or
   `**`). The only name is `df`, and every attribute, keyword argument and constant type must be on an
   allow-list. `to_*`, `query`, `eval`, `apply`, `pipe`, `map`, `agg` and anything starting with `_` are not
   listed. Anything not allowed is rejected.
3. **Process isolation and timeout.** Validated code runs in one warm worker process (`spawn`), on a copy of the
   DataFrame, with a 5-second timeout. On timeout, the worker is killed and replaced.

**Limits.** This is not an OS-level sandbox. The worker runs as the same user account and has no memory limit,
so a query that allocates a lot of memory before the timeout can still exhaust RAM. The allow-list also rejects
some harmless pandas, e.g. `astype` or `.eq()`, which shows up in the evaluation as "not validated".

## Evaluation

### Method

- **Questions:** 50 test questions in 8 categories: single max/min (6), top-k (8), single-condition filter (8),
  multi-condition filter (8), group-by (8), comparison of two streamers (5), unanswerable (5, e.g. "Which
  streamer earns the most money?"), and paraphrase (2). Every expected answer was checked by hand. A separate
  dev set of 15 questions was used for prompt tuning; the test set was run once, with the prompt frozen.
- **Setups**, for each model:
  - `zero_shot`: the question and "df is a pandas DataFrame", no column names
  - `schema`: plus the column names
  - `full`: plus a sample row and three examples (what the chatbot uses)
  - `pair`: both models with the `full` prompt, giving an answer only when their results agree
- **Scoring:** an answer is correct if its executed result matches the expected one. Extra columns, a different
  index or float noise do not matter, and row order matters only for ranking questions. For "which streamer"
  questions, returning the right streamers is enough. For unanswerable questions, only returning `ERROR` counts.
  The full rules are in [`eval/README.md`](eval/README.md#scoring-rules); they were fixed before any model ran.

### Results (test set, 50 questions)

From `eval/results/2026-12-06-test-v3-rescored-summary.md`. Prompt `v3`, `temperature=0`, `seed=42`, run on
2026-12-06 at commit `15195a8` with:

```bash
python eval/run_eval.py --set test
python eval/run_eval.py --set test --rescore eval/results/2026-12-06-test-v3.jsonl   # see note below
```

**Answerable questions (45):**

| Setup | Model | Valid code | Ran without error | Correct |
|---|---|---|---|---|
| `zero_shot` | Llama 3.2 | 100% | 0% | **0%** |
| `zero_shot` | Gemma 7B | 87% | 2% | **0%** |
| `schema` | Llama 3.2 | 98% | 76% | **47%** |
| `schema` | Gemma 7B | 87% | 73% | **33%** |
| `full` | Llama 3.2 | 96% | 87% | **58%** (26/45) |
| `full` | Gemma 7B | 96% | 87% | **62%** (28/45) |

**Unanswerable questions (5), correctly returning `ERROR` with the `full` prompt:** Gemma 7B 3/5, Llama 3.2 0/5.

**Pair, `full` prompt, all 50 questions:**

| | Questions | Pair answer correct | Gemma correct | Llama correct |
|---|---|---|---|---|
| Models agree | 17 (34%) | 16/17 (94%) | 16/17 | 16/17 |
| Models disagree | 23 (46%) | – | 13/23 | 7/23 |
| One or both failed | 10 (20%) | – | 2/10 | 3/10 |

Answering only when the models agree gives **94% accuracy at 34% coverage**.

**Accuracy by category, `full` prompt:**

| Category | n | Llama 3.2 | Gemma 7B | Pair |
|---|---|---|---|---|
| Single-condition filter | 8 | 7/8 | 8/8 | 7/8 |
| Top-k | 8 | 6/8 | 7/8 | 5/8 |
| Single max/min | 6 | 5/6 | 2/6 | 2/6 |
| Multi-condition filter | 8 | 4/8 | 2/8 | 1/8 |
| Group-by | 8 | 2/8 | 5/8 | 1/8 |
| Comparison | 5 | 1/5 | 3/5 | 0/5 |
| Paraphrase | 2 | 1/2 | 1/2 | 0/2 |
| Unanswerable | 5 | 0/5 | 3/5 | 0/5 |

**Latency, `full` prompt** (generation is the model call; execution is the sandbox):

| Model | Generate mean | Generate p95 | Execute mean | Execute p95 |
|---|---|---|---|---|
| Llama 3.2 | 1.7 s | 2.7 s | 4 ms | 6 ms |
| Gemma 7B | 5.0 s | 7.0 s | 7 ms | 11 ms |

### What the results show

- **The schema is essential.** Without the column names, both models guess them (`'streamer'`, `'watch_time'`)
  and nothing runs. Column names alone bring Llama to 47%, and the sample row and examples add another 11–29
  points.
- **Neither model is reliable on its own.** About 60% of answers are correct, and the weak spots differ:
  Gemma struggles with conditions and max/min, Llama with group-by, comparisons and unanswerable questions.
- **Agreement is a strong signal, but answers few questions.** When both models return the same result it is
  right 94% of the time, but that happens for only a third of the questions. The chatbot shows disagreements
  instead of guessing.
- **Dev scores overstated performance.** With prompt `v3`, Llama scored 12/14 and Gemma 11/14 on the dev set, but
  58% and 62% on the test set. Fifteen tuning questions were too few for a reliable estimate. The prompt history
  is in [`eval/README.md`](eval/README.md#prompt-versions).

### Failure analysis

Four real wrong answers from the test run, with the `full` prompt:

**1. Both models agree on an empty answer (t05).** "Which streamer lost the most followers?" Three streamers have
negative `Followers gained`, and the answer is TSM_TheOddOne.
```python
df[df['Followers'] < df['Followers'].min()]   # llama3.2: no value is below the minimum, so no rows
df.nlargest(-1, 'Followers gained')           # gemma:7b: n=-1 also returns no rows
```
Both results are empty tables, which compare as equal, so this is the pair's only agreed-but-wrong answer.
Agreement on an empty result is not evidence of a correct one; treating an empty result as "no answer" would
fix this.

**2. Llama never says it cannot answer (t44–t48).** For all five unanswerable questions, Llama 3.2 substituted a
column instead of returning `ERROR`, despite a prompt rule against it:
```python
# "Which streamer earns the most money?"
df[df['Views gained'] == df['Views gained'].max()]
# "Who is the youngest streamer?"
df[df['Followers'] == df['Followers'].min()]
# "Which country has the most streamers?"
df[df['Language'] == 'English']
```
Gemma 7B declined on three of the five. The prompt's "do not substitute similar columns" rule is not enough for
the smaller model. A separate yes/no check ("can these columns answer the question?") is one option.

**3. Operator precedence in combined conditions (t24–t29).** In Python, `&` binds more tightly than `==` and `>`,
so conditions need parentheses. The prompt says so, and both models still leave them out:
```python
# "Which mature streamers have average viewers above 20,000?"  (llama3.2: crashes)
df[df['Mature'] == True & df['Average viewers'] > 20000]
# "Which French or Italian streamers have peak viewers above 100,000?"  (gemma:7b: runs, silently wrong)
df[df['Language'].isin(['French', 'Italian']) & df['Peak viewers'] > 100000]
```
The first raises an error, so it is visible. The second runs: it computes `(isin & peak_viewers) > 100000` and
returns the wrong rows with no error. The pair gets only 1 of the 8 multi-condition filters right.

**4. Plausible code that answers a different question (t23, t36).** Some wrong answers look right at a glance:
```python
# "Which partnered, mature streamers stream in English?"  (gemma:7b)
df[(df['Partnered'] == True) & (df['Mature'] == False) & (df['Language'] == 'English')]
# "How many followers did partnered and non-partnered streamers gain in total?"  (llama3.2)
df[(df['Partnered'] == True) | (df['Partnered'] == False)]['Followers gained'].sum()
```
The first flips `Mature`. The second adds up both groups into one number instead of grouping. Both run without
error and return a reasonable-looking result, which is why the chatbot shows the generated code next to every
answer.

### Note on the test run

The test run generated all 300 answers, then the harness crashed while scoring the pair on question t36: a result
whose index had the same name as its column broke `compare.normalise`. The bug was fixed (it also affected the
chatbot), and the saved answers were scored again with `--rescore`, which re-runs the saved code without calling
the models. Every answer ran exactly as in the original run. One generation (t35, Llama, `schema` prompt) took
425 s against 2–7 s for the rest, most likely a stall on the machine; it is kept in the data. Details are in
[`eval/README.md`](eval/README.md#test-run).

## Limitations

- The sandbox is not OS-level isolation (see [Sandbox](#sandbox)).
- Small local models: about 60% accuracy on their own; the pair is accurate but answers only a third of
  questions.
- Results over 10 rows are not shown; the chatbot asks for a narrower question.
- The evaluation has 50 test questions, so each answer is 2 percentage points; small differences between setups
  are within noise.
- Results are tied to the model digests in [`eval/README.md`](eval/README.md). A new `ollama pull` can change them.

## Dataset

`twitchdata-update.csv`: the top 1,000 Twitch streamers over one year. Columns: `Channel`, `Watch time(Minutes)`,
`Stream time(minutes)`, `Peak viewers`, `Average viewers`, `Followers`, `Followers gained`, `Views gained`,
`Partnered`, `Mature`, `Language`.
