from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import planner.extract
import planner.ollama_server
from planner.config import settings
from planner.ollama_server import OllamaUnavailable
from planner.schemas import Extraction, Task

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
