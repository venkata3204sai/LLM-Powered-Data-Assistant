# Evaluation: dev set, 2026-12-06

- Command: `python eval/run_eval.py`
- Commit: `ac9c988-dirty`
- Prompt version: `v1`; temperature 0, seed 42
- Questions: 15
- `llama3.2`: `a80c4f17acd55265feec403c7aef86be0c25983ab279d83f3bcd3abbcb5b8b72`
- `gemma:7b`: `a72c7f4d0a15522df81486d13ce432c79e191bda2558d024fbad4362c4f7cbf8`

## Answerable questions (n=14)

| Setup | Model | n | Validated | Executed | Correct |
|---|---|---|---|---|---|
| zero_shot | gemma:7b | 14 | 8/14 (57%) | 0/14 (0%) | 0/14 (0%) |
| zero_shot | llama3.2 | 14 | 13/14 (93%) | 0/14 (0%) | 0/14 (0%) |
| schema | gemma:7b | 14 | 11/14 (79%) | 10/14 (71%) | 4/14 (29%) |
| schema | llama3.2 | 14 | 13/14 (93%) | 12/14 (86%) | 10/14 (71%) |
| full | gemma:7b | 14 | 12/14 (86%) | 12/14 (86%) | 10/14 (71%) |
| full | llama3.2 | 14 | 13/14 (93%) | 11/14 (79%) | 10/14 (71%) |

## Unanswerable questions (n=1): returned ERROR

| Setup | Model | Returned ERROR |
|---|---|---|
| zero_shot | gemma:7b | 0/1 (0%) |
| zero_shot | llama3.2 | 0/1 (0%) |
| schema | gemma:7b | 1/1 (100%) |
| schema | llama3.2 | 0/1 (0%) |
| full | gemma:7b | 1/1 (100%) |
| full | llama3.2 | 1/1 (100%) |

## Pair: gemma:7b + llama3.2, `full` prompt (n=15, all questions)

- Agreement: 9/15 (60%)
- Answer only when they agree: coverage 9/15 (60%), accuracy 9/9 (100%)

| Models | n | Shared answer correct | gemma:7b correct | llama3.2 correct |
|---|---|---|---|---|
| Agree | 9 | 9/9 (100%) | 9/9 (100%) | 9/9 (100%) |
| Disagree | 3 | – | 2/3 (67%) | 2/3 (67%) |
| One or both failed | 3 | – | 0/3 (0%) | 0/3 (0%) |

## Latency (ms, all questions)

| Setup | Model | Generate mean | Generate p95 | Execute mean | Execute p95 |
|---|---|---|---|---|---|
| zero_shot | gemma:7b | 6847 | 16162 | 3 | 8 |
| zero_shot | llama3.2 | 2025 | 5359 | 5 | 12 |
| schema | gemma:7b | 5547 | 10128 | 5 | 15 |
| schema | llama3.2 | 1782 | 3250 | 4 | 10 |
| full | gemma:7b | 5594 | 12984 | 6 | 16 |
| full | llama3.2 | 1709 | 3631 | 3 | 5 |

## Accuracy by category (`full` prompt)

| Category | n | gemma:7b | llama3.2 | llama3.2+gemma:7b |
|---|---|---|---|---|
| comparison | 2 | 0/2 (0%) | 0/2 (0%) | 0/2 (0%) |
| filter_multi | 2 | 1/2 (50%) | 1/2 (50%) | 1/2 (50%) |
| filter_single | 2 | 2/2 (100%) | 1/2 (50%) | 1/2 (50%) |
| groupby | 3 | 3/3 (100%) | 3/3 (100%) | 3/3 (100%) |
| max_min | 2 | 1/2 (50%) | 2/2 (100%) | 1/2 (50%) |
| paraphrase | 1 | 1/1 (100%) | 1/1 (100%) | 0/1 (0%) |
| top_k | 2 | 2/2 (100%) | 2/2 (100%) | 2/2 (100%) |
| unanswerable | 1 | 1/1 (100%) | 1/1 (100%) | 1/1 (100%) |
