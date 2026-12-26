from pathlib import Path

from pydantic import TypeAdapter

from planner.schemas import MemoryRecord

RECORDS = TypeAdapter(list[MemoryRecord])


class MemoryStore:
    def __init__(self, folder: Path):
        self._path = folder / "records.json"
        self.records = RECORDS.validate_json(self._path.read_bytes()) if self._path.exists() else []

    def add(self, record: MemoryRecord) -> None:
        if any(r.id == record.id for r in self.records):
            raise ValueError(f"id zaten var: {record.id}")
        records = [*self.records, record]
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_suffix(".tmp")
        tmp.write_bytes(RECORDS.dump_json(records, indent=2))
        tmp.replace(self._path)
        self.records = records
