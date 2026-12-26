import pytest
from pydantic import ValidationError

from planner.memory import MemoryStore
from planner.schemas import MemoryRecord


def record(id, title):
    return MemoryRecord(id=id, title=title, how_started="Önce küçük bir adım attım.", helpful=True)


@pytest.fixture
def store(tmp_path):
    s = MemoryStore(tmp_path / "personal")
    s.add(record(1, "Banyoyu temizle"))
    s.add(record(2, "Ofis sandalyesi sipariş et"))
    return s


def test_records_survive_restart(store, tmp_path):
    reopened = MemoryStore(tmp_path / "personal")
    assert reopened.records == store.records


def test_duplicate_id_is_rejected_and_nothing_is_saved(store, tmp_path):
    with pytest.raises(ValueError, match="id zaten var"):
        store.add(record(2, "Anneme hediye al"))
    assert len(store.records) == len(MemoryStore(tmp_path / "personal").records) == 2


def test_broken_file_raises_instead_of_starting_empty(tmp_path):
    (tmp_path / "records.json").write_text('[{"id": 1', encoding="utf-8")
    with pytest.raises(ValidationError):
        MemoryStore(tmp_path)
