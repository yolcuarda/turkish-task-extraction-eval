# Brain Dump Planner

[![tests](https://github.com/yolcuarda/turkish-task-extraction-eval/actions/workflows/tests.yml/badge.svg)](https://github.com/yolcuarda/turkish-task-extraction-eval/actions/workflows/tests.yml)

**Evaluating LLM task extraction from Turkish free text**

Paste a free-form Turkish brain dump and get a prioritized A/B/C task list. A local LLM extracts the tasks, plain Python resolves deadlines and ranks them deterministically, and the LLM generates a step-by-step guide for a task only when you ask for it.

![The app with a Turkish brain dump, the extracted task table, the ranked list and a guide for the first task](docs/app.png)

*Made-up input, `gemma3:4b`, with two made-up finished tasks in the memory.*

## Results at a glance

- 25 synthetic Turkish dumps with 134 hand-corrected golden tasks; 3 models, 3 runs each.
- Dates correct end to end: 87.9% for `gpt-oss-120b` (Groq API), 76.6% for the best local model `qwen2.5:7b`, which runs on an 8 GB laptop GPU.
- The evaluation exposed a resolver bug (Turkish typed without diacritics) that had made the two models look tied on dates.
- Memory (RAG) over finished tasks, on a test split opened once: `e5` retrieval beats word overlap (recall@3 0.40 vs 0.28), but the retrieved tasks made no measurable difference to how relevant the judge finds the guides.
- Scope: small synthetic sets, checked by one person. Details and caveats in [Evaluation](#evaluation) and [Memory](#memory-rag).

## Requirements

- Windows or Linux
- Python 3.12 via [uv](https://docs.astral.sh/uv/)
- [Ollama](https://ollama.com) with the default model: `ollama pull gemma3:4b`

The app starts `ollama serve` itself if the server is not running.

The first guide after you save a finished task downloads the embedding model for the memory, about 1.1 GB, once. After that it loads from disk and needs no internet. If it cannot be loaded, you get a warning and a guide without memory.

## Run

```
uv run streamlit run app.py
```

The task list is saved on your machine as plain text in `data/personal/list.json` (gitignored) after every change, and it comes back when you reopen the page. A date the app understands is saved as a calendar date, so "yarın" (tomorrow) does not move from day to day.

## Tests

```
uv run pytest
```

The tests need no model, API key or running Ollama. GitHub runs them on Linux after every push to `main`.

## Evaluation

25 synthetic Turkish dumps with hand-corrected golden tasks (`eval/golden/`, rules in `eval/GUIDELINES.md`): 134 tasks, 94 of them with a date. One command runs extraction, ranking and guide generation on all of them and writes `results/<run>.md`:

```
uv run --env-file .env python -m eval.run_eval --profile gemma
```

Profiles are `gemma`, `qwen` (needs `ollama pull qwen2.5:7b`) and `groq` (needs `GROQ_API_KEY`). The judge needs `GEMINI_API_KEY`; `--no-judge` skips it. Copy `.env.example` to `.env` and fill in the keys you need. This builds the comparison table from all full runs:

```
uv run python -m eval.compare
```

### Model comparison

3 runs per model, `extract_v1` / `guide_v1`. The two local models run in Ollama on an RTX 5070 Laptop (8 GB VRAM); `gpt-oss-120b` runs on the Groq API free tier. Full table: [`results/compare.md`](results/compare.md). In the quality table ± is the standard deviation across runs, and values without it were identical in all three (dependency counts are sums). In the speed table, latencies are pooled over all calls and tokens/s and first call are the mean and median across runs.

| Quality | gemma3:4b | qwen2.5:7b | gpt-oss-120b (Groq) |
|---|---|---|---|
| `deadline_text` exact match, of all golden tasks (a task with no phrase counts if none is returned) | 57.5% | 65.7% | 85.8 ± 2.7% |
| Date correct end to end, of all golden-dated tasks | 67.0% | 76.6% | 87.9 ± 0.6% |
| Coverage (golden tasks found), automatic | 89.6% | 89.6% | 91.0 ± 1.5% |
| Coverage, human-corrected | 94.0% | 97.0% | 93.5 ± 2.6% |
| Oversplit / spurious, of predicted tasks | 11.6% / 1.4% | 10.1% / 3.6% | 7.4 ± 1.3% / 1.5 ± 0.7% |
| Valid JSON on first try | 100% | 100% | 100% |
| Kendall tau-b vs golden order, extracted fields | 0.605 | 0.750 | 0.828 ± 0.025 |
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

- `gpt-oss-120b` is best on dates, about 11 points above `qwen2.5:7b` end to end.
- The 20-point gap on `deadline_text` overstates that lead. Exact match rejects harmless rewrites such as dropping a case suffix or restoring Turkish letters, which `qwen2.5:7b` and `gemma3:4b` often do and the resolver accepts.
- `gemma3:4b` is the fastest local model and uses the least VRAM, and is the weakest on dates and ordering.
- Coverage does not rank the models. The corrected values are at most 3.5 points apart (about 5 tasks), and automatic matching alone understates coverage by up to 7.4 points.
- The fabrication gap is 5 vs 10 guides out of 75, and dependency edges are very few. Neither is enough to rank on.

### Limits of the speed figures

- Groq latency excludes rate-limit waits and comes from 2 of the 3 runs (the first did not log the waits). It also varied: extract p50 / p95 was 4.0 / 5.2 s in one run and 4.7 / 8.1 s in the other. The cause was not isolated.
- The free tier is the real constraint. A run takes about 176k tokens against a limit of 200k per day, so about one full evaluation per day. The third run took 960 s of wall time, 654 s of it waiting on rate limits.
- Tokens/s is not comparable across models: `gpt-oss-120b` is a reasoning model and its completion tokens include hidden reasoning. Compare latency.
- For the remote model, the first call is connection setup, not model loading.
- The `groq` profile is for the evaluation only and sends the dump text to an external API. The app runs on local Ollama, by default with `gemma3:4b`.

### How to read the quality figures

- **Resolver fix.** This evaluation showed that the date resolver rejected Turkish typed without diacritics ("persembe" for "perşembe"), 15 of the 103 golden phrases. It was fixed, and the date and ordering figures above are recomputed from the saved model outputs. Before the fix `qwen2.5:7b` and `gpt-oss-120b` looked tied on dates (74.5% vs 73.4%), because the model that copied the text faithfully was penalized most. The resolver now gets all 103 golden phrases right, but the fix was motivated by this set, so that says nothing about unseen text.
- **"Hafta" rule.** `gemma3:4b` often copies "haftaya cuma" (Friday next week) as "hafta cuma". The resolver used to read that as the coming Friday and now reads it as next week. This moved only `gemma3:4b`: dates from 63.8% to 67.0% (3 of 94 tasks) and tau-b from 0.552 to 0.605. The rule was chosen by looking at the model's outputs on this set, so the gain is a repair of a known error, not evidence of a better model or of better results on unseen text.
- **What was not rerun.** Guides and judge scores come from the original runs, where the old resolver decided which tasks got a guide. The per-run reports in `results/` also show the numbers as of the run.
- **Matching.** Predicted and golden titles are matched by `multilingual-e5-base` cosine with greedy 1-1 assignment, threshold 0.895. It was chosen by F0.5, because a false match silently corrupts the deadline and ranking metrics while a missed match only lowers coverage. The original choice used 130 pairs from one `gemma3:4b` run: 37 labeled by hand, 93 with cosine ≥ 0.95 assumed correct.
- **Threshold recheck.** Across the three models there are 260 distinct pairs: 78 labeled by hand (14 non-matches) and 182 with cosine ≥ 0.94 assumed correct. Under that assumption 0.895 still maximizes F0.5, but the curve is flat (0.970–0.974 between 0.86 and 0.905). On those 78 labeled pairs alone, 0.86 is marginally higher (0.889 vs 0.885).
- **Corrected coverage.** Same greedy pairing, using the human label where one exists and the threshold otherwise.
- **Denominators.** The first two quality rows count an unmatched task as wrong, so every model has the same denominator. [`results/compare.md`](results/compare.md) also has the matched-pairs-only versions, whose denominators differ by model.
- **Noise.** The local models gave identical output in all three runs, so there is no ± to show. That is not an uncertainty estimate: `gemma3:4b` differed on 6 of 25 dumps from a run made a day earlier, before the evaluation code was first committed; cause unknown. One golden task is about 0.75 points.
- **Judge.** `gemini-3.5-flash-lite` with `prompts/judge_v1.md`. Agreement with one human annotator on 20 `gemma3:4b` guides (quadratic weighted kappa for 1–3 scores, Cohen's kappa for fabrication): first step 0.58, coherence 0.70, relevance 0.69, fabrication 0.76. It was not validated on guides from the other two models. First-step scores are stricter than the human's. The 20 guides were not a random sample: 9 were guides an earlier judge flagged for fabrication. `qwen3:8b`, the configured offline fallback, was not validated as a judge (coherence kappa 0.15).
- **Scope.** All of this is one small synthetic set labeled by one person.

## Memory (RAG)

When you mark a task as done, the app asks how you started it and whether that helped. The answers stay on your machine in `data/personal/` (gitignored). The next time you ask for a guide, the most similar finished tasks go into the prompt, so the first step can reuse a start that worked.

- **Retrieval:** `multilingual-e5-base` on the CPU, cosine similarity over task titles, top 3, brute force in NumPy.
- **Similarity floor:** records scoring below 0.8285 are dropped. If none is left, the prompt is the same as without memory.

### Setup

60 synthetic finished tasks and 60 queries, split into 20 dev and 40 test queries before any experiment. An AI assistant drafted which records are correct for each query; one person reviewed them and decided the borderline cases. The prompt, the search setting and the floor were chosen on dev. The test protocol was committed before the test split was opened, and the split was used once ([`eval/GUIDELINES.md`](eval/GUIDELINES.md), sections 11–13). Intervals are 95% bootstrap intervals over groups of related queries. "Better" or "worse" is used only when the interval excludes 0.

### Retrieval on the test split

33 queries that have at least one correct record, without the similarity floor (with it, 27 of the 31 correct records in the top 3 remain):

| Search | recall@1 | recall@3 | recall@5 | At least one correct in top 3 |
|---|---|---|---|---|
| Word overlap | 0.18 | 0.28 | 0.32 | 59% |
| `e5` | 0.22 | 0.40 | 0.47 | 73% |

The recall@3 difference is +0.12 (+0.03 to +0.31), so `e5` is better here. The evidence is thin: there are only 10 query groups, the largest one (12 queries) shows no difference (0.35 vs 0.34), and on dev the interval included 0 (−0.14 to +0.35).

### Guides with and without memory

All 40 test queries, scored by the same judge without knowing which arm used memory. 34 queries got at least one record and 20 got a correct one; the other 6 use one guide for both arms:

| | gemma3:4b, without → with | gpt-oss-120b, without → with |
|---|---|---|
| **Relevance, 1–3 (main number)** | 2.58 → 2.58 (−0.16 to +0.12) | 2.88 → 2.88 (−0.12 to +0.12) |
| First step concrete, 1–3 | 2.18 → 2.23 (−0.13 to +0.18) | 2.80 → 2.40 (−0.51 to −0.21) |
| Coherence, 1–3 | 2.35 → 2.33 (−0.34 to +0.22) | 2.85 → 2.80 (−0.22 to +0.06) |
| Guides with fabricated details | 1 → 4 of 40 | 3 → 2 of 40 |
| First step uses a correct record (read one by one) | 0 → 6 of 20 | 1 → 19 of 20 |
| First step copies an unrelated record (read one by one) | 0 → 2 of 40 | 0 → 6 of 40 |

- **No measurable difference in relevance**, for either model.
- **The stronger model uses the memory, the small one mostly does not.** `gpt-oss-120b` reused the method of a correct record in 19 of 20 cases, `gemma3:4b`, the default model, in 6.
- **First steps got less concrete with `gpt-oss-120b`.** The score fell on 16 of the 34 tasks that got a record and rose on none. It fell with correct records (10 of 19 uses), with leaks (3 of 6) and when no record was used (3 of 9), and the cause is unknown. This is a secondary result: the only one of six secondary comparisons whose interval excludes 0.
- **Unrelated records still leak.** Some copies are harmless, others are wrong: for "report the error in the water bill", `gemma3:4b` suggested setting up an automatic payment.

### Limits

- **The judge never sees the memory.** It cannot reward a guide for fitting how you work, and it misses most leaks: relevance fell on only 1 of the 8 leaked guides. "No measurable difference" is therefore not evidence that memory is harmless or useless.
- **The judge was not validated on `gpt-oss-120b` guides**, only on `gemma3:4b`, and first step is the score where it agreed least with the human (0.58).
- **The last two rows of the table are descriptive.** An AI assistant, not a human, read every first step next to its records, knowing which arm used memory, before the judge scores were opened. The one match without memory is a coincidence. Query numbers are in the guidelines, and every guide with the ids of its records is in `eval/memory/test_guides_*.jsonl`.
- **The floor weakens as memory grows.** On dev, 0.1 unrelated records per task got through with 1 stored record and 1.8 with 60.
- **Real use was not measured.** Every record and query is synthetic.

Re-run the dev evaluation (both commands refuse `--split test` once its results exist). `gemma3:4b` can answer differently between sessions, so the guide figures may move:

```
uv run python -m eval.run_memory_eval
uv run --env-file .env python -m eval.run_memory_guides --profile gemma
```

## Configuration

`config.toml` holds the model name (`[llm] model`), the evaluation profiles (`[profiles.*]`), scoring weights and, optionally, `ollama_bin` under `[ollama]` if the Ollama binary is not on `PATH`. `[memory]` holds the storage folder, `top_k` and `min_score`; the floor is specific to the embedding model, so measure it again if you change the model.

LLM calls are logged to `logs/llm_calls.jsonl` (gitignored).
