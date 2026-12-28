from datetime import date

import pytest

import planner.guide
from planner.guide import generate_guide, past_block
from planner.llm import load_prompt
from planner.schemas import MemoryRecord, RankedTask

PAST = [
    MemoryRecord(id=7, title="Balkonu düzenle", how_started="Önce boş saksıları ayırdım.", helpful=True),
    MemoryRecord(id=2, title="Fatura öde", how_started="Şifremi aradım, bulamadım.", helpful=False),
]
TASK = RankedTask(
    id=1, title="Kileri düzenle", deadline_text=None, importance=2, effort="S", source_text="kileri düzenle",
    deadline=None, deadline_status="none", rank=1, label="now", score=0.5, effective_score=0.5, overdue=False, reason="",
)
USER_V1 = "title: Kileri düzenle\nsource_text: kileri düzenle\ndeadline: none\neffort: S"


@pytest.fixture
def sent(monkeypatch):
    calls = []
    monkeypatch.setattr(planner.guide, "call_structured", lambda messages, schema, **kw: calls.append((messages, kw)))
    return calls


def test_past_block_keeps_order_and_says_whether_the_start_helped():
    assert past_block(PAST) == (
        "past_tasks:\n"
        "- title: Balkonu düzenle\n"
        "  how_started: Önce boş saksıları ayırdım.\n"
        "  helped: yes\n"
        "- title: Fatura öde\n"
        "  how_started: Şifremi aradım, bulamadım.\n"
        "  helped: no"
    )


def test_guide_v2_only_adds_rules_to_v1():
    v1, v2 = load_prompt("guide_v1"), load_prompt("guide_v2")
    assert v2.startswith(v1 + "\n\n")
    assert "past_tasks" not in v1 and "past_tasks" in v2


@pytest.mark.parametrize("args", [(), ([],)])
def test_empty_memory_sends_the_v1_request(sent, args):
    generate_guide(TASK, date(2026, 12, 3), *args)
    messages, kw = sent[0]
    assert [m["content"] for m in messages] == [load_prompt("guide_v1"), USER_V1]
    assert kw["prompt_version"] == "guide_v1"


def test_past_tasks_switch_to_v2_and_follow_the_task(sent):
    generate_guide(TASK, date(2026, 12, 3), PAST)
    messages, kw = sent[0]
    assert [m["content"] for m in messages] == [load_prompt("guide_v2"), USER_V1 + "\n" + past_block(PAST)]
    assert kw["prompt_version"] == "guide_v2"
