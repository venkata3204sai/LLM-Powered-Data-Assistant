# Evaluation: test set, 2026-12-06

- Command: `python eval/run_eval.py --set test --rescore eval/results/2026-12-06-test-v3.jsonl`
- Commit: `f4e42b2`
- Prompt version: `v3`; temperature 0, seed 42
- Questions: 50
- Re-scored from 2026-12-06-test-v3.jsonl without model calls: 300 saved answers re-run, 0 ran differently from the original run (`rescore_mismatch`).
- `llama3.2`: `a80c4f17acd55265feec403c7aef86be0c25983ab279d83f3bcd3abbcb5b8b72`
- `gemma:7b`: `a72c7f4d0a15522df81486d13ce432c79e191bda2558d024fbad4362c4f7cbf8`

## Answerable questions (n=45)

| Setup | Model | n | Validated | Executed | Correct |
|---|---|---|---|---|---|
| zero_shot | gemma:7b | 45 | 39/45 (87%) | 1/45 (2%) | 0/45 (0%) |
| zero_shot | llama3.2 | 45 | 45/45 (100%) | 0/45 (0%) | 0/45 (0%) |
| schema | gemma:7b | 45 | 39/45 (87%) | 33/45 (73%) | 15/45 (33%) |
| schema | llama3.2 | 45 | 44/45 (98%) | 34/45 (76%) | 21/45 (47%) |
| full | gemma:7b | 45 | 43/45 (96%) | 39/45 (87%) | 28/45 (62%) |
| full | llama3.2 | 45 | 43/45 (96%) | 39/45 (87%) | 26/45 (58%) |

## Unanswerable questions (n=5): returned ERROR

| Setup | Model | Returned ERROR |
|---|---|---|
| zero_shot | gemma:7b | 0/5 (0%) |
| zero_shot | llama3.2 | 0/5 (0%) |
| schema | gemma:7b | 3/5 (60%) |
| schema | llama3.2 | 0/5 (0%) |
| full | gemma:7b | 3/5 (60%) |
| full | llama3.2 | 0/5 (0%) |

## Pair: gemma:7b + llama3.2, `full` prompt (n=50, all questions)

- Agreement: 17/50 (34%)
- Answer only when they agree: coverage 17/50 (34%), accuracy 16/17 (94%)

| Models | n | Shared answer correct | gemma:7b correct | llama3.2 correct |
|---|---|---|---|---|
| Agree | 17 | 16/17 (94%) | 16/17 (94%) | 16/17 (94%) |
| Disagree | 23 | – | 13/23 (57%) | 7/23 (30%) |
| One or both failed | 10 | – | 2/10 (20%) | 3/10 (30%) |

## Latency (ms, all questions)

| Setup | Model | Generate mean | Generate p95 | Execute mean | Execute p95 |
|---|---|---|---|---|---|
| zero_shot | gemma:7b | 4817 | 6904 | 6 | 13 |
| zero_shot | llama3.2 | 1701 | 2750 | 4 | 13 |
| schema | gemma:7b | 4713 | 6756 | 11 | 58 |
| schema | llama3.2 | 10140 | 4150 | 4 | 11 |
| full | gemma:7b | 4994 | 7040 | 7 | 11 |
| full | llama3.2 | 1743 | 2744 | 4 | 6 |

## Accuracy by category (`full` prompt)

| Category | n | gemma:7b | llama3.2 | llama3.2+gemma:7b |
|---|---|---|---|---|
| comparison | 5 | 3/5 (60%) | 1/5 (20%) | 0/5 (0%) |
| filter_multi | 8 | 2/8 (25%) | 4/8 (50%) | 1/8 (12%) |
| filter_single | 8 | 8/8 (100%) | 7/8 (88%) | 7/8 (88%) |
| groupby | 8 | 5/8 (62%) | 2/8 (25%) | 1/8 (12%) |
| max_min | 6 | 2/6 (33%) | 5/6 (83%) | 2/6 (33%) |
| paraphrase | 2 | 1/2 (50%) | 1/2 (50%) | 0/2 (0%) |
| top_k | 8 | 7/8 (88%) | 6/8 (75%) | 5/8 (62%) |
| unanswerable | 5 | 3/5 (60%) | 0/5 (0%) | 0/5 (0%) |
