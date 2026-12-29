from collections.abc import Callable
from pathlib import Path

import numpy as np
from pydantic import TypeAdapter

from planner.config import settings
from planner.embed import embed as e5
from planner.schemas import MemoryRecord

Embed = Callable[[list[str], str], np.ndarray]
RECORDS = TypeAdapter(list[MemoryRecord])


class MemoryStore:
    def __init__(self, folder: Path, embed: Embed = e5):
        self._path = folder / "records.json"
        self._embed = embed
        self._vectors: list[np.ndarray] = []
        self.records = RECORDS.validate_json(self._path.read_bytes()) if self._path.exists() else []

    @property
    def next_id(self) -> int:
        return max((r.id for r in self.records), default=0) + 1

    def add(self, record: MemoryRecord) -> None:
        if any(r.id == record.id for r in self.records):
            raise ValueError(f"id zaten var: {record.id}")
        records = [*self.records, record]
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_suffix(".tmp")
        tmp.write_bytes(RECORDS.dump_json(records, indent=2))
        tmp.replace(self._path)
        self.records = records

    def similar(self, title: str) -> list[MemoryRecord]:
        return [r for r, _ in self.search(title, settings.memory.top_k, settings.memory.min_score)]

    def search(self, query: str, k: int, min_score: float = -1.0) -> list[tuple[MemoryRecord, float]]:
        vectors = self._vectors
        records = self.records
        if not records:
            return []
        new = records[len(vectors) :]
        if new:
            vectors = self._vectors = [*vectors, *self._embed([r.title for r in new], "passage: ")]
        scores = np.stack(vectors) @ self._embed([query], "query: ")[0]
        best = np.argsort(-scores, kind="stable")[:k]
        return [(records[i], float(scores[i])) for i in best if scores[i] >= min_score]
