from datetime import date
from pathlib import Path

from pydantic import TypeAdapter

from planner.dates import pin_deadlines
from planner.memory import replace_file
from planner.schemas import Task

TASKS = TypeAdapter(list[Task])


class ListUnavailable(Exception):
    pass


class SavedList:
    def __init__(self, path: Path):
        self._path = path
        self._seen = b""

    def _read(self) -> tuple[bytes, list[Task]]:
        try:
            data = self._path.read_bytes() if self._path.exists() else b""
            return data, TASKS.validate_json(data) if data else []
        except (OSError, ValueError) as exc:
            raise ListUnavailable(f"{self._path} okunamadı. Dosyayı düzelt ya da başka bir yere taşı.") from exc

    def load(self) -> list[Task]:
        self._seen, tasks = self._read()
        return tasks

    def save(self, tasks: list[Task], today: date) -> None:
        if self._read()[0] != self._seen:
            raise ListUnavailable("Liste başka bir sekmede değişti. Son halini görmek için bu sayfayı yenile.")
        data = TASKS.dump_json(pin_deadlines(tasks, today), indent=2)
        if data == self._seen:
            return
        try:
            replace_file(self._path, data)
        except OSError as exc:
            raise ListUnavailable(str(exc)) from exc
        self._seen = data
