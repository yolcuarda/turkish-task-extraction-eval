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

25 synthetic Turkish dumps with hand-corrected golden tasks (`eval/golden/`, rules in `eval/GUIDELINES.md`): 134 tasks, 94 of them with a date. One command runs extraction, ranking and guide generation on all of them and writes `results/<run>.md`:

```
uv run --env-file .env python -m eval.run_eval --profile gemma
```

Profiles are `gemma`, `qwen` (needs `ollama pull qwen2.5:7b`) and `groq` (needs `GROQ_API_KEY`). The judge needs `GEMINI_API_KEY` in `.env`; `--no-judge` skips it. This builds the comparison table from all full runs:

```
uv run python -m eval.compare
```

### Model comparison

3 runs per model, `extract_v1` / `guide_v1`. The two local models run in Ollama on an RTX 5070 Laptop (8 GB VRAM); `gpt-oss-120b` runs on the Groq API free tier. Full table: [`results/compare.md`](results/compare.md). In the quality table ± is the standard deviation across runs, and values without it were identical in all three (dependency counts are sums). In the speed table, latencies are pooled over all calls and tokens/s and first call are the mean and median across runs.

| Quality | gemma3:4b | qwen2.5:7b | gpt-oss-120b (Groq) |
|---|---|---|---|
| `deadline_text` exact match, of all golden tasks | 57.5% | 65.7% | 85.8 ± 2.7% |
| Date correct end to end, of all golden-dated tasks | 60.6% | 74.5% | 73.4 ± 1.1% |
| Coverage (golden tasks found), automatic | 89.6% | 89.6% | 91.0 ± 1.5% |
| Coverage, human-corrected | 94.0% | 97.0% | 93.5 ± 2.6% |
| Oversplit / spurious, of predicted tasks | 11.6% / 1.4% | 10.1% / 3.6% | 7.4 ± 1.3% / 1.5 ± 0.7% |
| Valid JSON on first try | 100% | 100% | 100% |
| Kendall tau-b vs golden order, extracted fields | 0.544 | 0.723 | 0.773 ± 0.029 |
| Dependency violations / checkable edges, 3 runs summed | 6 / 15 | 3 / 15 | 0 / 24 |
| Guide judge, 1–3 (first step concrete / coherence / relevance) | 2.16 / 2.31 / 2.59 | 2.19 / 2.08 / 2.48 | 2.68 ± 0.06 / 2.84 ± 0.03 / 2.83 ± 0.02 |
| Guides with fabricated details (judge, 75 per run) | 13.3% | 6.7% | 13.3 ± 1.3% |

| Speed and cost | gemma3:4b | qwen2.5:7b | gpt-oss-120b (Groq) |
|---|---|---|---|
| Extract latency p50 / p95 | 3.3 / 4.3 s | 5.0 / 8.1 s | 4.3 / 7.4 s |
| Guide latency p50 / p95 | 1.1 / 1.8 s | 1.6 / 2.9 s | 2.0 / 3.0 s |
| First call (not in the percentiles) | 10.0 s | 11.9 s | 4.8 s |
| Extract tokens/s | 83 | 64 | 355 |
| Peak VRAM above baseline | 3787 MiB | 4702 MiB | n/a (remote) |
| Cost | $0 (local) | $0 (local) | $0 (free tier) |

### What the numbers support

- `gpt-oss-120b` is clearly best at copying the deadline phrase, about 20 points above `qwen2.5:7b`.
- On the resulting date, `qwen2.5:7b` and `gpt-oss-120b` are tied. Why the phrase lead does not carry over was not analyzed. Note that exact phrase match is stricter than the date it resolves to, and that the Python resolver itself gets only 85.4% of the golden phrases right.
- `gemma3:4b` is the fastest local model and uses the least VRAM, and is the weakest on dates and ordering.
- Coverage does not rank the models. The corrected values are at most 3.5 points apart (about 5 tasks), and automatic matching alone understates coverage by up to 7.4 points.
- The fabrication gap is 5 vs 10 guides out of 75, and dependency edges are very few. Neither is enough to rank on.

### Limits of the speed figures

- Groq latency excludes rate-limit waits and comes from 2 of the 3 runs (the first did not log the waits). It also varied: extract p50 / p95 was 4.0 / 5.2 s in one run and 4.7 / 8.1 s in the other. The cause was not isolated.
- The free tier is the real constraint. A run takes about 176k tokens against a limit of 200k per day, so about one full evaluation per day. The third run took 960 s of wall time, 654 s of it waiting on rate limits.
- Tokens/s is not comparable across models: `gpt-oss-120b` is a reasoning model and its completion tokens include hidden reasoning. Compare latency.
- For the remote model, the first call is connection setup, not model loading.
- The remote profile sends the dump text to an external API. The app defaults to local `gemma3:4b`.

### How to read the quality figures

- **Matching.** Predicted and golden titles are matched by `multilingual-e5-base` cosine with greedy 1-1 assignment, threshold 0.895. It was chosen by F0.5, because a false match silently corrupts the deadline and ranking metrics while a missed match only lowers coverage. The original choice used 130 pairs from one `gemma3:4b` run: 37 labeled by hand, 93 with cosine ≥ 0.95 assumed correct.
- **Threshold recheck.** Across the three models there are 260 distinct pairs: 78 labeled by hand (14 non-matches) and 182 with cosine ≥ 0.94 assumed correct. Under that assumption 0.895 still maximizes F0.5, but the curve is flat (0.970–0.974 between 0.86 and 0.905). On those 78 labeled pairs alone, 0.86 is marginally higher (0.889 vs 0.885).
- **Corrected coverage.** Same greedy pairing, using the human label where one exists and the threshold otherwise.
- **Denominators.** The first two quality rows count an unmatched task as wrong, so every model has the same denominator. [`results/compare.md`](results/compare.md) also has the matched-pairs-only versions, whose denominators differ by model.
- **Noise.** The local models gave identical output in all three runs, so there is no ± to show. That is not an uncertainty estimate: `gemma3:4b` differed on 6 of 25 dumps from a run a day earlier with no committed change to the prompt or extraction code in between, cause unknown. One golden task is about 0.75 points.
- **Judge.** `gemini-3.5-flash-lite` with `prompts/judge_v1.md`. Agreement with one human annotator on 20 `gemma3:4b` guides (quadratic weighted kappa for 1–3 scores, Cohen's kappa for fabrication): first step 0.58, coherence 0.70, relevance 0.69, fabrication 0.76. It was not validated on guides from the other two models. First-step scores are stricter than the human's. The 20 guides were not a random sample: 9 were guides an earlier judge flagged for fabrication. `qwen3:8b`, the configured offline fallback, was not validated as a judge (coherence kappa 0.15).
- **Scope.** All of this is one small synthetic set labeled by one person.

## Configuration

`config.toml` holds the model name (`[llm] model`), the evaluation profiles (`[profiles.*]`), scoring weights and, optionally, `ollama_bin` under `[ollama]` if the Ollama binary is not on `PATH`.

LLM calls are logged to `logs/llm_calls.jsonl` (gitignored).
