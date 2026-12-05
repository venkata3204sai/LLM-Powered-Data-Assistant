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
