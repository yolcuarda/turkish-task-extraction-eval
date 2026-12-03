# Brain Dump Planner

Paste a free-form Turkish brain dump and get a prioritized A/B/C task list. A local LLM extracts the tasks, plain Python resolves deadlines and ranks them deterministically, and the LLM generates a step-by-step guide for a task only when you ask for it.

## Requirements

- Windows or Linux
- Python 3.12 via [uv](https://docs.astral.sh/uv/)
- [Ollama](https://ollama.com) with the default model: `ollama pull gemma3:4b`

The app starts `ollama serve` itself if the server is not running.

## Run

```
uv run streamlit run app.py
```

## Tests

```
uv run pytest
```

## Configuration

`config.toml` holds the model name (`[llm] model`), scoring weights and, optionally, `ollama_bin` under `[ollama]` if the Ollama binary is not on `PATH`.

LLM calls are logged to `logs/llm_calls.jsonl` (gitignored).
