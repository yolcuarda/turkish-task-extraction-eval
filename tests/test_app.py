from concurrent.futures import Future
from datetime import date, timedelta
from pathlib import Path
from threading import Timer

import numpy as np
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import planner.embed
import planner.extract
import planner.guide
import planner.ollama_server
from planner.config import settings
from planner.llm import LLMTooLongError
from planner.memory import MemoryStore
from planner.ollama_server import OllamaUnavailable
from planner.saved_list import SavedList
from planner.schemas import Extraction, Guide, MemoryRecord, Task
from planner.ui_rows import tasks_to_rows

APP = str(Path(__file__).parent.parent / "app.py")
TASK = Task(id=1, title="Rapor yaz", deadline_text=None, importance=2, effort="M", source_text="rapor yaz")


@pytest.fixture
def server(monkeypatch, tmp_path):
    st.cache_resource.clear()
    state = {"checks": 0, "up": True}

    def ensure(*args):
        state["checks"] += 1
        if not state["up"]:
            raise OllamaUnavailable("Ollama hazır olmadı")
        return True

    monkeypatch.setattr(planner.ollama_server, "ensure_ollama", ensure)
    monkeypatch.setattr(planner.extract, "extract_tasks", lambda dump: Extraction(tasks=[TASK]))
    monkeypatch.setattr(settings.memory, "path", tmp_path)
    yield state
    st.cache_resource.clear()


@pytest.fixture
def guide_past(monkeypatch):
    seen = []

    def generate(task, today, past):
        seen.append([r.id for r in past])
        return Guide(first_step="Belgeyi aç", steps=["a", "b", "c"])

    monkeypatch.setattr(planner.guide, "generate_guide", generate)
    return seen


def click_guide(at, card=0):
    [b for b in at.button if b.label == "Rehber"][card].click()
    return at.run(timeout=30)


def finish(at, how_started, rating):
    at.text_area[1].set_value(how_started)
    if rating:
        at.radio[0].set_value(rating)
    next(b for b in at.button if b.label == "Kaydet").click()
    return at.run(timeout=30)


def parse(at, dump="rapor yaz"):
    at.text_area[0].set_value(dump)
    at.button[0].click()
    return at.run(timeout=30)


def test_ollama_is_checked_before_every_model_call(server):
    at = AppTest.from_file(APP).run(timeout=30)
    assert server["checks"] == 1
    parse(at)
    parse(at)
    assert server["checks"] == 3
    assert not at.exception and not at.error
    assert any("Rapor yaz" in m.value for m in at.markdown)


def test_ollama_that_cannot_restart_shows_error(server):
    at = AppTest.from_file(APP).run(timeout=30)
    server["up"] = False
    parse(at)
    assert not at.exception
    assert [e.value for e in at.error] == ["Ollama hazır olmadı"]


def test_new_row_gets_its_number_only_when_asked(server):
    at = AppTest.from_file(APP)
    new_row = {"id": None, "title": "Yeni iş", "deadline_text": "yarın", "importance": 2, "effort": "M", "depends_on": "", "source_text": ""}
    at.session_state["rows"] = [{**new_row, "id": 1, "title": "Eski iş"}, new_row]
    at.session_state["editor_version"] = 1
    at.run(timeout=30)
    assert not at.exception
    assert at.session_state["editor_version"] == 1
    assert any("Yeni iş" in m.value for m in at.markdown)
    numbering = [b for b in at.button if b.label == "Yeni işlere numara ver"]
    assert len(numbering) == 1

    numbering[0].click()
    at.run(timeout=30)
    assert [r["id"] for r in at.session_state["rows"]] == [1, 2]
    assert at.session_state["editor_version"] == 2
    assert not [b for b in at.button if b.label == "Yeni işlere numara ver"]


def test_lost_sentences_are_shown_until_the_next_parse(server):
    at = AppTest.from_file(APP).run(timeout=30)
    parse(at, "Rapor yaz. Bisikleti sat.")
    assert len(at.info) == 1
    assert "Bisikleti sat." in at.info[0].value and "Rapor yaz." not in at.info[0].value

    at.text_area[0].set_value("Bambaşka bir metin.")
    at.run(timeout=30)
    assert "Bisikleti sat." in at.info[0].value

    parse(at, "Rapor yaz.")
    assert not at.info


def test_no_tasks_still_explains_itself(server, monkeypatch):
    monkeypatch.setattr(planner.extract, "extract_tasks", lambda dump: Extraction(tasks=[]))
    at = parse(AppTest.from_file(APP).run(timeout=30), "Selam. Nasılsın?")
    assert not at.exception
    assert "Selam." in at.info[0].value and "Nasılsın?" in at.info[0].value
    assert list(at.dataframe[0].value.columns) == list(tasks_to_rows([TASK])[0])


class FakeModel:
    def encode(self, texts, **kwargs):
        return np.array([[1.0, 0.0] if "rapor" in t.lower() else [0.0, 1.0] for t in texts])


def test_guide_gets_only_past_tasks_that_are_similar_enough(server, guide_past, monkeypatch, tmp_path):
    monkeypatch.setattr(planner.embed, "_model", FakeModel())
    store = MemoryStore(tmp_path)
    for id, title in enumerate(["Çiçekleri sula", "Bisikleti sat", "Halıyı yıka", "Rapor taslağı çıkar"], 1):
        store.add(MemoryRecord(id=id, title=title, how_started="x", helpful=True))
    at = click_guide(parse(AppTest.from_file(APP).run(timeout=30)))
    assert not at.exception
    assert guide_past == [[4]]
    assert any("Belgeyi aç" in s.value for s in at.success)


def test_empty_memory_gives_a_guide_without_loading_the_embedder(server, guide_past, monkeypatch):
    monkeypatch.setattr(planner.embed, "_model", None)
    at = click_guide(parse(AppTest.from_file(APP).run(timeout=30)))
    assert not at.exception
    assert guide_past == [[]]
    assert planner.embed._model is None


@pytest.mark.parametrize(("rating", "helpful"), [("👍 Evet", True), ("👎 Hayır", False)])
def test_finished_task_is_saved_with_its_start_and_rating(server, tmp_path, rating, helpful):
    at = finish(parse(AppTest.from_file(APP).run(timeout=30)), "  Önce başlıkları yazdım.  ", rating)
    assert not at.exception
    assert MemoryStore(tmp_path).records == [
        MemoryRecord(id=1, title="Rapor yaz", how_started="Önce başlıkları yazdım.", helpful=helpful)
    ]


@pytest.mark.parametrize(("how_started", "rating"), [("   ", "👍 Evet"), ("Önce başlıkları yazdım.", None)])
def test_incomplete_form_saves_nothing_and_keeps_the_text(server, tmp_path, how_started, rating):
    at = finish(parse(AppTest.from_file(APP).run(timeout=30)), how_started, rating)
    assert not at.exception
    assert len(at.warning) == 1
    assert at.text_area[1].value == how_started
    assert not (tmp_path / "records.json").exists()


def test_saved_task_leaves_the_list_and_unblocks_others(server, monkeypatch):
    tasks = [TASK, TASK.model_copy(update={"id": 2, "title": "Raporu gönder", "depends_on": [1]})]
    monkeypatch.setattr(planner.extract, "extract_tasks", lambda dump: Extraction(tasks=tasks))
    at = finish(parse(AppTest.from_file(APP).run(timeout=30)), "Önce başlıkları yazdım.", "👍 Evet")
    assert not at.exception and not at.warning
    assert [(r["id"], r["depends_on"]) for r in at.session_state["rows"]] == [(2, "")]
    assert [t.value for t in at.toast] == ["Kaydedildi: Rapor yaz"]
    assert not at.run(timeout=30).toast
    assert len([b for b in at.button if b.label == "Kaydet"]) == 1


def test_failed_save_keeps_the_task_and_the_text(server, monkeypatch):
    def full_disk(self, record):
        raise OSError("disk dolu")

    monkeypatch.setattr(MemoryStore, "add", full_disk)
    at = finish(parse(AppTest.from_file(APP).run(timeout=30)), "Önce başlıkları yazdım.", "👍 Evet")
    assert not at.exception
    assert "disk dolu" in at.error[0].value
    assert at.text_area[1].value == "Önce başlıkları yazdım."
    assert len(at.session_state["rows"]) == 1


def test_guide_is_rebuilt_only_after_a_new_record(server, guide_past, monkeypatch):
    monkeypatch.setattr(planner.embed, "_model", FakeModel())
    tasks = [TASK, TASK.model_copy(update={"id": 2, "title": "Rapor sun", "depends_on": [1]})]
    monkeypatch.setattr(planner.extract, "extract_tasks", lambda dump: Extraction(tasks=tasks))
    at = click_guide(click_guide(parse(AppTest.from_file(APP).run(timeout=30)), 1), 1)
    assert guide_past == [[]]

    at = finish(at, "Önce başlıkları yazdım.", "👍 Evet")
    assert guide_past == [[]] and len(at.success) == 1

    at = click_guide(at)
    assert not at.exception
    assert guide_past == [[], [1]]


def test_unrelated_memory_gives_the_guide_no_past_tasks(server, guide_past, monkeypatch, tmp_path):
    monkeypatch.setattr(planner.embed, "_model", FakeModel())
    MemoryStore(tmp_path).add(MemoryRecord(id=1, title="Çiçekleri sula", how_started="x", helpful=True))
    at = click_guide(parse(AppTest.from_file(APP).run(timeout=30)))
    assert not at.exception
    assert guide_past == [[]]


def test_damaged_memory_file_still_gives_a_guide_and_is_never_overwritten(server, guide_past, tmp_path):
    file = tmp_path / "records.json"
    file.write_text('[{"id": 1', encoding="utf-8")
    at = click_guide(parse(AppTest.from_file(APP).run(timeout=30)))
    assert not at.exception
    assert guide_past == [[]] and len(at.success) == 1
    assert "records.json" in at.warning[0].value

    at = finish(at, "Önce başlıkları yazdım.", "👍 Evet")
    assert not at.exception
    assert "records.json" in at.error[0].value
    assert at.text_area[1].value == "Önce başlıkları yazdım."
    assert file.read_text(encoding="utf-8") == '[{"id": 1'


def test_guide_without_the_embedding_model_is_rebuilt_once_the_model_loads(server, guide_past, monkeypatch, tmp_path):
    class Offline:
        def encode(self, *args, **kwargs):
            raise OSError("no connection")

    MemoryStore(tmp_path).add(MemoryRecord(id=1, title="Rapor yaz", how_started="x", helpful=True))
    monkeypatch.setattr(planner.embed, "_model", Offline())
    at = click_guide(parse(AppTest.from_file(APP).run(timeout=30)))
    assert not at.exception
    assert guide_past == [[]] and len(at.warning) == 1

    monkeypatch.setattr(planner.embed, "_model", FakeModel())
    at = click_guide(at)
    assert guide_past == [[], [1]] and not at.warning


def test_guide_carries_a_warning_that_a_model_wrote_it(server, guide_past):
    at = parse(AppTest.from_file(APP).run(timeout=30))
    assert not [c for c in at.caption if "model yazdı" in c.value]
    at = click_guide(at)
    assert len([c for c in at.caption if "model yazdı" in c.value]) == 1


def test_start_note_is_short_enough_for_three_of_them_in_the_prompt(server):
    at = parse(AppTest.from_file(APP).run(timeout=30))
    assert at.text_area[1].max_chars == 500


def test_task_without_the_date_of_its_sentence_is_shown(server, monkeypatch):
    task = TASK.model_copy(update={"source_text": "yarın rapor yaz"})
    monkeypatch.setattr(planner.extract, "extract_tasks", lambda dump: Extraction(tasks=[task]))
    at = parse(AppTest.from_file(APP).run(timeout=30))
    assert len(at.warning) == 1
    assert "Rapor yaz" in at.warning[0].value and "yarın rapor yaz" in at.warning[0].value


def test_second_text_is_added_below_the_first_one(server, monkeypatch):
    at = parse(AppTest.from_file(APP).run(timeout=30))
    more = [TASK.model_copy(update={"title": "Çay al"}), TASK.model_copy(update={"id": 2, "title": "Çayı demle", "depends_on": [1]})]
    monkeypatch.setattr(planner.extract, "extract_tasks", lambda dump: Extraction(tasks=more))
    at = parse(at, "çay al, sonra demle")
    assert not at.exception
    assert [(r["id"], r["title"], r["depends_on"]) for r in at.session_state["rows"]] == [
        (1, "Rapor yaz", ""),
        (2, "Çay al", ""),
        (3, "Çayı demle", "2"),
    ]


def test_text_without_tasks_keeps_the_list(server, monkeypatch):
    at = parse(AppTest.from_file(APP).run(timeout=30))
    monkeypatch.setattr(planner.extract, "extract_tasks", lambda dump: Extraction(tasks=[]))
    at = parse(at, "Selam.")
    assert [r["title"] for r in at.session_state["rows"]] == ["Rapor yaz"]
    assert "Selam." in at.info[0].value


def test_list_is_emptied_only_by_its_own_button(server):
    at = parse(AppTest.from_file(APP).run(timeout=30), "Rapor yaz. Bisikleti sat.")
    next(b for b in at.button if b.label == "Bütün işleri sil").click()
    at.run(timeout=30)
    assert not at.exception and not at.info
    assert "rows" not in at.session_state
    assert [r["id"] for r in parse(at).session_state["rows"]] == [1]


def test_extraction_left_by_an_interrupted_run_is_still_added(server):
    at = parse(AppTest.from_file(APP).run(timeout=30))
    job = Future()
    at.session_state["jobs"] = [("çay al", job)]
    Timer(0.3, job.set_result, [Extraction(tasks=[TASK.model_copy(update={"title": "Çay al"})])]).start()
    at.run(timeout=30)
    assert not at.exception
    assert [(r["id"], r["title"]) for r in at.session_state["rows"]] == [(1, "Rapor yaz"), (2, "Çay al")]
    assert at.session_state["jobs"] == []
    at.run(timeout=30)
    assert len(at.session_state["rows"]) == 2


def test_text_and_reason_stay_visible_after_a_failed_extraction(server, monkeypatch):
    at = parse(AppTest.from_file(APP).run(timeout=30))

    def too_long(dump):
        raise LLMTooLongError("Metin çok uzun", "")

    monkeypatch.setattr(planner.extract, "extract_tasks", too_long)
    at = parse(at, "çok uzun bir metin")
    for _ in range(2):
        assert not at.exception
        assert ["Metin çok uzun" in e.value for e in at.error] == [True]
        assert [c.value for c in at.code] == ["çok uzun bir metin"]
        assert [r["title"] for r in at.session_state["rows"]] == ["Rapor yaz"]
        at.run(timeout=30)


def test_unexpected_extraction_error_is_shown_and_the_next_text_still_works(server, monkeypatch):
    def broken(dump):
        raise RuntimeError("beklenmedik")

    works = planner.extract.extract_tasks
    monkeypatch.setattr(planner.extract, "extract_tasks", broken)
    at = parse(AppTest.from_file(APP).run(timeout=30))
    assert ["beklenmedik" in e.value for e in at.exception] == [True]
    monkeypatch.setattr(planner.extract, "extract_tasks", works)
    at = parse(at)
    assert not at.exception and len(at.session_state["rows"]) == 1


def test_box_is_emptied_only_after_its_text_is_queued(server, monkeypatch):
    seen = []

    def extract(dump):
        seen.append(dump)
        return Extraction(tasks=[TASK])

    monkeypatch.setattr(planner.extract, "extract_tasks", extract)
    at = parse(AppTest.from_file(APP).run(timeout=30), "rapor yaz")
    assert seen == ["rapor yaz"] and at.text_area[0].value == ""
    assert [c.value for c in at.code] == ["rapor yaz"]


def test_same_text_sent_again_while_waiting_is_added_once(server):
    at = AppTest.from_file(APP).run(timeout=30)
    job = Future()
    at.session_state["jobs"] = [("rapor yaz", job)]
    Timer(0.5, job.set_result, [Extraction(tasks=[TASK])]).start()
    at = parse(at, "rapor yaz")
    assert not at.exception and not at.warning
    assert [r["id"] for r in at.session_state["rows"]] == [1]


def test_task_finished_while_waiting_stays_finished(server, tmp_path):
    at = parse(AppTest.from_file(APP).run(timeout=30))
    job = Future()
    at.session_state["jobs"] = [("çay al", job)]
    Timer(0.5, job.set_result, [Extraction(tasks=[TASK.model_copy(update={"title": "Çay al"})])]).start()
    finish(at, "Önce başlıkları yazdım.", "👍 Evet")
    assert not at.exception
    assert [r["title"] for r in at.session_state["rows"]] == ["Çay al"]
    assert [r.title for r in MemoryStore(tmp_path).records] == ["Rapor yaz"]


def refresh():
    return AppTest.from_file(APP).run(timeout=30)


def test_list_survives_a_page_refresh(server, monkeypatch):
    tasks = [TASK, TASK.model_copy(update={"id": 2, "title": "Raporu gönder", "depends_on": [1]})]
    monkeypatch.setattr(planner.extract, "extract_tasks", lambda dump: Extraction(tasks=tasks))
    rows = parse(refresh()).session_state["rows"]
    at = refresh()
    assert not at.exception and not at.error
    assert at.session_state["rows"] == rows and len(rows) == 2
    assert any("Raporu gönder" in m.value for m in at.markdown)
    assert len(parse(at).session_state["rows"]) == 4


def test_task_finished_after_a_refresh_does_not_come_back(server, tmp_path):
    parse(refresh())
    at = finish(refresh(), "Önce başlıkları yazdım.", "👍 Evet")
    assert not at.exception and not at.error
    assert [r.title for r in MemoryStore(tmp_path).records] == ["Rapor yaz"]
    assert "rows" not in refresh().session_state


def test_emptied_list_does_not_come_back(server):
    at = parse(refresh())
    next(b for b in at.button if b.label == "Bütün işleri sil").click()
    at.run(timeout=30)
    assert "rows" not in at.run(timeout=30).session_state
    assert "rows" not in refresh().session_state


def test_list_that_cannot_be_emptied_on_disk_stays_on_screen(server, monkeypatch):
    at = parse(refresh())
    parse(refresh(), "çay al")
    next(b for b in at.button if b.label == "Bütün işleri sil").click()
    at.run(timeout=30)
    assert not at.exception
    assert "başka bir sekmede" in at.error[0].value
    assert len(at.session_state["rows"]) == 1
    assert len(refresh().session_state["rows"]) == 2


def test_damaged_list_file_is_reported_on_every_run_and_never_overwritten(server, tmp_path):
    file = tmp_path / "list.json"
    file.write_text('[{"id": 1', encoding="utf-8")
    at = refresh()
    for _ in range(2):
        assert not at.exception
        assert ["list.json" in e.value for e in at.error] == [True]
        at.run(timeout=30)

    parse(at)
    assert not at.exception
    assert ["list.json" in e.value for e in at.error] == [True]
    assert len(at.session_state["rows"]) == 1
    assert file.read_text(encoding="utf-8") == '[{"id": 1'


def test_tab_left_open_overnight_keeps_yesterdays_dates(server, monkeypatch, tmp_path):
    task = TASK.model_copy(update={"deadline_text": "yarın"})
    monkeypatch.setattr(planner.extract, "extract_tasks", lambda dump: Extraction(tasks=[task]))
    at = parse(refresh())
    assert at.session_state["rows"][0]["deadline_text"] == "yarın"

    yesterday = date.today() - timedelta(days=1)
    at.session_state["saved_list"].save([task], yesterday)
    at.session_state["loaded_on"] = yesterday
    version = at.session_state["editor_version"]
    at.run(timeout=30)
    assert not at.exception
    assert at.session_state["rows"][0]["deadline_text"] == f"{date.today():%d.%m.%Y}"
    assert at.session_state["editor_version"] == version + 1
    assert SavedList(tmp_path / "list.json").load()[0].deadline_text == f"{date.today():%d.%m.%Y}"


def test_list_emptied_in_another_tab_is_not_written_back_the_next_day(server, tmp_path):
    old = parse(refresh())
    new = refresh()
    next(b for b in new.button if b.label == "Bütün işleri sil").click()
    new.run(timeout=30)

    old.session_state["loaded_on"] = date.today() - timedelta(days=1)
    old.run(timeout=30)
    assert not old.exception and not old.error
    assert "rows" not in old.session_state
    assert SavedList(tmp_path / "list.json").load() == []
