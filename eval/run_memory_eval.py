import argparse
import json
import math
import random
from collections.abc import Callable
from pathlib import Path
from statistics import mean

import numpy as np
from pydantic import BaseModel

from eval.schema import MemoryQuery
from planner.config import settings
from planner.coverage import stems
from planner.embed import embed as e5
from planner.memory import Embed
from planner.schemas import MemoryRecord

MEMORY = Path(__file__).resolve().parent / "memory"
KS = (1, 3, 5)
SEED = 0
SHUFFLES = 1000
RESAMPLES = 10_000

Search = Callable[[str], list[int]]
Text = Callable[[MemoryRecord], str]
Scores = dict[str, list[float]]


def title(r: MemoryRecord) -> str:
    return r.title


def title_and_start(r: MemoryRecord) -> str:
    return f"{r.title}. {r.how_started}"


TEXTS = {"title": title, "title + start": title_and_start}
PREFIXES = {"query/passage": "passage: ", "query/query": "query: "}


def read_jsonl[T: BaseModel](name: str, model: type[T]) -> list[T]:
    return [model.model_validate_json(line) for line in (MEMORY / name).read_text(encoding="utf-8").splitlines()]


def recall_at_k(found: list[int], relevant: list[int], k: int) -> float:
    return len(set(found[:k]) & set(relevant)) / len(relevant)


def hit_at_k(found: list[int], relevant: list[int], k: int) -> float:
    return float(bool(set(found[:k]) & set(relevant)))


def word_search(records: list[MemoryRecord], text: Text = title) -> Search:
    words = {r.id: stems(text(r)) for r in records}

    def search(query: str) -> list[int]:
        q = stems(query)
        scores = {i: len(q & w) / len(q | w) for i, w in words.items() if q & w}
        return sorted(scores, key=scores.__getitem__, reverse=True)

    return search


def e5_search(records: list[MemoryRecord], text: Text, record_prefix: str, embed: Embed = e5) -> Search:
    vectors = embed([text(r) for r in records], record_prefix)

    def search(query: str) -> list[int]:
        scores = vectors @ embed([query], "query: ")[0]
        return [records[i].id for i in np.argsort(-scores, kind="stable")]

    return search


def evaluate(search: Search, queries: list[MemoryQuery]) -> Scores:
    results = [(search(q.title), q.relevant) for q in queries if q.relevant]
    return {
        f"{name}@{k}": [metric(found, relevant, k) for found, relevant in results]
        for name, metric in (("recall", recall_at_k), ("hit", hit_at_k))
        for k in KS
    }


def evaluate_words(records: list[MemoryRecord], text: Text, queries: list[MemoryQuery]) -> Scores:
    rng = random.Random(SEED)
    runs = [evaluate(word_search(rng.sample(records, len(records)), text), queries) for _ in range(SHUFFLES)]
    return {m: [mean(values) for values in zip(*(run[m] for run in runs))] for m in runs[0]}


def group_queries(queries: list[MemoryQuery]) -> list[list[int]]:
    groups: list[tuple[set[int], list[int]]] = []
    for i, q in enumerate(queries):
        shared = [g for g in groups if g[0] & set(q.relevant)]
        ids = set(q.relevant).union(*(g[0] for g in shared))
        members = sorted([i, *(m for g in shared for m in g[1])])
        groups = [g for g in groups if g not in shared] + [(ids, members)]
    return [members for _, members in groups]


def diff_interval(a: list[float], b: list[float], groups: list[list[int]]) -> tuple[float, float]:
    diff = np.array(a) - np.array(b)
    sums = np.array([diff[g].sum() for g in groups])
    sizes = np.array([len(g) for g in groups])
    picks = np.random.default_rng(SEED).integers(len(groups), size=(RESAMPLES, len(groups)))
    low, high = np.percentile(sums[picks].sum(axis=1) / sizes[picks].sum(axis=1), [2.5, 97.5])
    return float(low), float(high)


def floor_report(
    records: list[MemoryRecord], queries: list[MemoryQuery], k: int, embed: Embed = e5, floor: float | None = None
) -> dict[str, float]:
    scores = embed([q.title for q in queries], "query: ") @ embed([r.title for r in records], "passage: ").T
    relevant = np.array([[r.id in q.relevant for r in records] for q in queries])
    top = np.zeros_like(relevant)
    np.put_along_axis(top, np.argsort(-scores, axis=1, kind="stable")[:, :k], True, axis=1)
    if floor is None:
        floor = math.floor(scores[top & relevant].min() * 10_000) / 10_000
    kept = scores >= floor
    return {
        "min_score": floor,
        "correct_in_top_k": int((top & relevant).sum()),
        "correct_in_top_k_kept": int((top & relevant & kept).sum()),
        "unrelated_in_top_k": int((top & ~relevant).sum()),
        "unrelated_in_top_k_kept": int((top & ~relevant & kept).sum()),
        "all_unrelated_dropped": round(float((~kept)[~relevant].mean()), 3),
        "all_correct": int(relevant.sum()),
        "all_correct_kept": int((relevant & kept).sum()),
    }


def compare(records: list[MemoryRecord], queries: list[MemoryQuery], split: str) -> dict[str, Scores]:
    texts = {"title": title} if split == "test" else TEXTS
    prefixes = {"query/passage": "passage: "} if split == "test" else PREFIXES
    rows = {f"word overlap, {t}": evaluate_words(records, text, queries) for t, text in texts.items()}
    return rows | {
        f"e5 {p}, {t}": evaluate(e5_search(records, text, prefix), queries)
        for p, prefix in prefixes.items()
        for t, text in texts.items()
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="eval.run_memory_eval")
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    split = parser.parse_args(argv).split
    out = MEMORY / f"{split}_results.json"
    if split == "test" and out.exists():
        parser.error(f"test setine zaten bakıldı: {out}")
    records = read_jsonl("records.jsonl", MemoryRecord)
    queries = [q for q in read_jsonl("queries.jsonl", MemoryQuery) if q.split == split]
    answered = [q for q in queries if q.relevant]
    rows = compare(records, answered, split)
    groups = group_queries(answered)
    base = rows["word overlap, title"]["recall@3"]
    means = {name: {m: round(mean(v), 3) for m, v in row.items()} for name, row in rows.items()}
    intervals = {name: [round(x, 3) for x in diff_interval(row["recall@3"], base, groups)] for name, row in rows.items()}
    config = {
        "split": split, "queries": len(answered), "groups": len(groups), "records": len(records),
        "embed_model": settings.eval.embed_model, "seed": SEED, "shuffles": SHUFFLES, "resamples": RESAMPLES,
    }
    floor = floor_report(
        records, queries, settings.memory.top_k, floor=settings.memory.min_score if split == "test" else None
    )
    results = {"config": config, "means": means, "recall@3_minus_word_overlap_title_95ci": intervals, "score_floor": floor}
    out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    base_means = means["word overlap, title"]
    print(config)
    print("| search | " + " | ".join(base_means) + " | recall@3 diff, 95% CI |")
    print("|---" * (2 * len(KS) + 2) + "|")
    for name, row in means.items():
        low, high = intervals[name]
        print(f"| {name} | " + " | ".join(f"{v:.2f}" for v in row.values()) + f" | {low:+.2f} to {high:+.2f} |")
    print(floor)


if __name__ == "__main__":
    main()
