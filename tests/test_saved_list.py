from datetime import date, timedelta
from pathlib import Path

import pytest

from planner.dates import resolve_deadline
from planner.saved_list import ListUnavailable, SavedList
from planner.schemas import Task

TODAY = date(2026, 12, 30)


def task(id, title, deadline_text=None, depends_on=()):
    return Task(
        id=id,
        title=title,
        deadline_text=deadline_text,
        importance=3,
        effort="S",
        depends_on=list(depends_on),
        source_text="yarın rapor yaz",
    )


@pytest.fixture
def file(tmp_path):
    return tmp_path / "personal" / "list.json"


def test_list_comes_back_unchanged(file):
    assert SavedList(file).load() == []
    tasks = [task(1, "Rapor yaz"), task(4, "Raporu gönder", "ayın 15'i", [1])]
    SavedList(file).save(tasks, TODAY)
    assert SavedList(file).load() == tasks


@pytest.mark.parametrize("phrase", ["yarın", "cumaya kadar", "haftaya cuma", "3 Ocak"])
def test_deadline_does_not_move_when_the_list_is_opened_days_later(file, phrase):
    SavedList(file).save([task(1, "Rapor yaz", phrase)], TODAY)
    later = TODAY + timedelta(days=200)
    saved = SavedList(file).load()[0].deadline_text
    assert resolve_deadline(saved, later) == resolve_deadline(phrase, TODAY)


def test_older_copy_does_not_overwrite_a_newer_list(file):
    first, second = SavedList(file), SavedList(file)
    first.load()
    second.load()
    first.save([task(1, "Rapor yaz")], TODAY)
    with pytest.raises(ListUnavailable, match="başka bir sekmede"):
        second.save([task(1, "Çay al")], TODAY)
    assert [t.title for t in SavedList(file).load()] == ["Rapor yaz"]

    second.load()
    second.save([task(1, "Çay al")], TODAY)
    assert [t.title for t in SavedList(file).load()] == ["Çay al"]


@pytest.mark.parametrize("content", ['[{"id": 1', '[{"id": 1}]', '{"rows": []}'])
def test_unreadable_file_is_reported_and_left_alone(file, content):
    file.parent.mkdir()
    file.write_text(content, encoding="utf-8")
    saved = SavedList(file)
    with pytest.raises(ListUnavailable, match="list.json"):
        saved.load()
    with pytest.raises(ListUnavailable, match="list.json"):
        saved.save([task(1, "Rapor yaz")], TODAY)
    assert file.read_text(encoding="utf-8") == content


def test_failed_write_keeps_the_old_list_and_the_next_one_works(file, monkeypatch):
    saved = SavedList(file)
    saved.save([task(1, "Rapor yaz")], TODAY)

    def locked(self, target):
        raise PermissionError("dosya kilitli")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", locked)
        with pytest.raises(ListUnavailable, match="dosya kilitli"):
            saved.save([task(1, "Çay al")], TODAY)
    assert [t.title for t in SavedList(file).load()] == ["Rapor yaz"]

    saved.save([task(1, "Çay al")], TODAY)
    assert [t.title for t in SavedList(file).load()] == ["Çay al"]
