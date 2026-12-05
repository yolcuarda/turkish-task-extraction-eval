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

## Evaluation

25 synthetic Turkish dumps with hand-corrected golden tasks (`eval/golden/`, rules in `eval/GUIDELINES.md`). One command runs extraction, ranking and guide generation on all of them and writes `results/<run>.md`:

```
uv run --env-file .env python -m eval.run_eval
```

The judge needs `GEMINI_API_KEY` in `.env`; `--no-judge` skips it.

### Results (gemma3:4b, `extract_v1` / `guide_v1`, single run)

Source: [`results/20261205-180133_gemma3-4b.md`](results/20261205-180133_gemma3-4b.md).

| Metric | Value |
|---|---|
| Coverage (golden tasks found) | 89.6% |
| Oversplit / spurious (of predicted tasks) | 11.6% / 1.4% |
| `deadline_text` exact match | 64.2% |
| Date resolution, golden text (isolated) | 85.4% |
| Date resolution, end to end (all matched pairs / golden has a date) | 76.7% / 67.9% |
| Valid JSON (first try / final) | 100% / 100% |
| Kendall tau-b vs golden order (golden fields / extracted fields) | 0.770 / 0.544 |
| Dependency violations (of golden edges with both ends matched) | 2 of 5 |
| Guide judge, 1–3 (first step concrete / coherence / relevance) | 2.16 / 2.31 / 2.59 |
| Guides with fabricated details (judge) | 13.3% |

### How to read it

- **Matching.** Predicted and golden titles are matched by `multilingual-e5-base` cosine with greedy 1-1 assignment. The threshold 0.895 was chosen on 130 human-labeled pairs from an earlier run, maximizing F0.5: a false match silently corrupts the deadline and ranking metrics, while a missed match only shows up as lower coverage. ASCII-only spelling can still cross-wire two pairs.
- **Date end to end.** "All matched pairs" counts tasks where both sides have no date as correct (36 of 120 pairs). The golden-dated column is the stricter number.
- **Noise.** gemma3:4b returned different extractions on 6 of 25 dumps across two runs at temperature 0. Differences of about 2 points between single runs are not meaningful.
- **Judge.** `gemini-3.5-flash-lite` with `prompts/judge_v1.md`. Agreement with one human annotator on 20 guides (quadratic weighted kappa for 1–3 scores, Cohen's kappa for fabrication): first step 0.58, coherence 0.70, relevance 0.69, fabrication 0.76. First-step scores are stricter than the human's, so treat that column with care. The 20 guides were not a random sample: 9 were guides an earlier judge flagged for fabrication, so fabrication is overrepresented. `qwen3:8b`, the configured offline fallback, was not validated as a judge (coherence kappa 0.15).

## Configuration

`config.toml` holds the model name (`[llm] model`), scoring weights and, optionally, `ollama_bin` under `[ollama]` if the Ollama binary is not on `PATH`.

LLM calls are logged to `logs/llm_calls.jsonl` (gitignored).
