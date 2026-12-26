import random
from collections.abc import Callable
from pathlib import Path
from statistics import mean

from pydantic import BaseModel

from eval.schema import MemoryQuery
from planner.coverage import stems
from planner.schemas import MemoryRecord

MEMORY = Path(__file__).resolve().parent / "memory"
KS = (1, 3, 5)
SEED = 0
SHUFFLES = 1000

Search = Callable[[str], list[int]]
Scores = dict[str, list[float]]


def read_jsonl[T: BaseModel](name: str, model: type[T]) -> list[T]:
    return [model.model_validate_json(line) for line in (MEMORY / name).read_text(encoding="utf-8").splitlines()]


def recall_at_k(found: list[int], relevant: list[int], k: int) -> float:
    return len(set(found[:k]) & set(relevant)) / len(relevant)


def hit_at_k(found: list[int], relevant: list[int], k: int) -> float:
    return float(bool(set(found[:k]) & set(relevant)))


def word_search(records: list[MemoryRecord]) -> Search:
    words = {r.id: stems(r.title) for r in records}

    def search(query: str) -> list[int]:
        q = stems(query)
        scores = {i: len(q & w) / len(q | w) for i, w in words.items() if q & w}
        return sorted(scores, key=scores.__getitem__, reverse=True)

    return search


def evaluate(search: Search, queries: list[MemoryQuery]) -> Scores:
    results = [(search(q.title), q.relevant) for q in queries if q.relevant]
    return {
        f"{name}@{k}": [metric(found, relevant, k) for found, relevant in results]
        for name, metric in (("recall", recall_at_k), ("hit", hit_at_k))
        for k in KS
    }


def evaluate_words(records: list[MemoryRecord], queries: list[MemoryQuery]) -> Scores:
    rng = random.Random(SEED)
    runs = [evaluate(word_search(rng.sample(records, len(records))), queries) for _ in range(SHUFFLES)]
    return {m: [mean(values) for values in zip(*(run[m] for run in runs))] for m in runs[0]}


def main() -> None:
    records = read_jsonl("records.jsonl", MemoryRecord)
    dev = [q for q in read_jsonl("queries.jsonl", MemoryQuery) if q.split == "dev" and q.relevant]
    rows = {"word overlap": evaluate_words(records, dev)}
    print(f"dev: {len(dev)} answered queries, {len(records)} records")
    print("| search | " + " | ".join(rows["word overlap"]) + " |")
    print("|---" * (2 * len(KS) + 1) + "|")
    for name, row in rows.items():
        print(f"| {name} | " + " | ".join(f"{mean(v):.2f}" for v in row.values()) + " |")


if __name__ == "__main__":
    main()
