# Evaluation: dev set, 2026-12-06

- Command: `python eval/run_eval.py`
- Commit: `434fbbc`
- Prompt version: `v2`; temperature 0, seed 42
- Questions: 15
- `llama3.2`: `a80c4f17acd55265feec403c7aef86be0c25983ab279d83f3bcd3abbcb5b8b72`
- `gemma:7b`: `a72c7f4d0a15522df81486d13ce432c79e191bda2558d024fbad4362c4f7cbf8`

## Answerable questions (n=14)

| Setup | Model | n | Validated | Executed | Correct |
|---|---|---|---|---|---|
| zero_shot | gemma:7b | 14 | 12/14 (86%) | 0/14 (0%) | 0/14 (0%) |
| zero_shot | llama3.2 | 14 | 12/14 (86%) | 0/14 (0%) | 0/14 (0%) |
| schema | gemma:7b | 14 | 12/14 (86%) | 11/14 (79%) | 6/14 (43%) |
| schema | llama3.2 | 14 | 14/14 (100%) | 12/14 (86%) | 8/14 (57%) |
| full | gemma:7b | 14 | 14/14 (100%) | 14/14 (100%) | 10/14 (71%) |
| full | llama3.2 | 14 | 14/14 (100%) | 13/14 (93%) | 11/14 (79%) |

## Unanswerable questions (n=1): returned ERROR

| Setup | Model | Returned ERROR |
|---|---|---|
| zero_shot | gemma:7b | 0/1 (0%) |
| zero_shot | llama3.2 | 0/1 (0%) |
| schema | gemma:7b | 1/1 (100%) |
| schema | llama3.2 | 0/1 (0%) |
| full | gemma:7b | 1/1 (100%) |
| full | llama3.2 | 0/1 (0%) |

## Pair: gemma:7b + llama3.2, `full` prompt (n=15, all questions)

- Agreement: 8/15 (53%)
- Answer only when they agree: coverage 8/15 (53%), accuracy 8/8 (100%)

| Models | n | Shared answer correct | gemma:7b correct | llama3.2 correct |
|---|---|---|---|---|
| Agree | 8 | 8/8 (100%) | 8/8 (100%) | 8/8 (100%) |
| Disagree | 6 | – | 3/6 (50%) | 3/6 (50%) |
| One or both failed | 1 | – | 0/1 (0%) | 0/1 (0%) |

## Latency (ms, all questions)

| Setup | Model | Generate mean | Generate p95 | Execute mean | Execute p95 |
|---|---|---|---|---|---|
| zero_shot | gemma:7b | 7698 | 18912 | 7 | 20 |
| zero_shot | llama3.2 | 2174 | 4996 | 4 | 10 |
| schema | gemma:7b | 5816 | 11620 | 9 | 34 |
| schema | llama3.2 | 1775 | 3021 | 4 | 6 |
| full | gemma:7b | 6296 | 13977 | 6 | 16 |
| full | llama3.2 | 2619 | 5811 | 4 | 7 |

## Accuracy by category (`full` prompt)

| Category | n | gemma:7b | llama3.2 | llama3.2+gemma:7b |
|---|---|---|---|---|
| comparison | 2 | 2/2 (100%) | 0/2 (0%) | 0/2 (0%) |
| filter_multi | 2 | 1/2 (50%) | 1/2 (50%) | 1/2 (50%) |
| filter_single | 2 | 2/2 (100%) | 2/2 (100%) | 2/2 (100%) |
| groupby | 3 | 2/3 (67%) | 3/3 (100%) | 2/3 (67%) |
| max_min | 2 | 1/2 (50%) | 2/2 (100%) | 1/2 (50%) |
| paraphrase | 1 | 0/1 (0%) | 1/1 (100%) | 0/1 (0%) |
| top_k | 2 | 2/2 (100%) | 2/2 (100%) | 2/2 (100%) |
| unanswerable | 1 | 1/1 (100%) | 0/1 (0%) | 0/1 (0%) |
