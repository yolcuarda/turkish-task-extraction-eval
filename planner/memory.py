from collections.abc import Callable
from pathlib import Path

import numpy as np
from pydantic import TypeAdapter

from planner.config import settings
from planner.embed import embed as e5
from planner.schemas import MemoryRecord

Embed = Callable[[list[str], str], np.ndarray]
RECORDS = TypeAdapter(list[MemoryRecord])


class MemoryUnavailable(Exception):
    pass


def replace_file(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


class MemoryStore:
    def __init__(self, folder: Path, embed: Embed = e5):
        self._path = folder / "records.json"
        self._embed = embed
        self._vectors: dict[str, np.ndarray] = {}
        self.records = self._read()

    def _read(self) -> list[MemoryRecord]:
        try:
            return RECORDS.validate_json(self._path.read_bytes()) if self._path.exists() else []
        except (OSError, ValueError) as exc:
            raise MemoryUnavailable(f"{self._path} okunamadı. Dosyayı düzelt ya da başka bir yere taşı.") from exc

    @property
    def next_id(self) -> int:
        return max((r.id for r in self._read()), default=0) + 1

    def add(self, record: MemoryRecord) -> None:
        saved = self._read()
        if any(r.id == record.id for r in saved):
            raise ValueError(f"id zaten var: {record.id}")
        records = [*saved, record]
        replace_file(self._path, RECORDS.dump_json(records, indent=2))
        self.records = records

    def similar(self, title: str) -> list[MemoryRecord]:
        try:
            return [r for r, _ in self.search(title, settings.memory.top_k, settings.memory.min_score)]
        except OSError as exc:
            raise MemoryUnavailable("Embedding modeli yüklenemedi. İlk kullanımda internet gerekir.") from exc

    def search(self, query: str, k: int, min_score: float = -1.0) -> list[tuple[MemoryRecord, float]]:
        records = self.records
        if not records:
            return []
        new = [t for t in dict.fromkeys(r.title for r in records) if t not in self._vectors]
        if new:
            self._vectors.update(zip(new, self._embed(new, "passage: ")))
        scores = np.stack([self._vectors[r.title] for r in records]) @ self._embed([query], "query: ")[0]
        best = np.argsort(-scores, kind="stable")[:k]
        return [(records[i], float(scores[i])) for i in best if scores[i] >= min_score]
