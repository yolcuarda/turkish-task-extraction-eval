import pytest

import eval.run_memory_guides as run
from eval.run_memory_guides import from_records, main, make_pairs, summarize
from eval.schema import GuideScore, MemoryQuery
from planner.llm import LLMOutputError
from planner.schemas import Guide, MemoryRecord

RECORD = MemoryRecord(id=7, title="Balkonu düzenle", how_started="Boş saksıları ayırdım.", helpful=True)


def query(id, title):
    return MemoryQuery(id=id, split="dev", title=title, source_text=title, deadline=None, effort="S", relevant=[])


def score(relevance, items=()):
    return GuideScore(
        relevance=relevance, first_step_concrete=3, coherence=3, fabricated_items=list(items), fabrication=bool(items)
    )


class Store:
    def similar(self, title):
        return [RECORD] if title == "Kileri düzenle" else []


@pytest.fixture
def calls(monkeypatch):
    seen = []

    def generate(task, today, past=None):
        seen.append((task.id, bool(past)))
        if task.title == "bozuk":
            raise LLMOutputError("x", "y")
        return Guide(first_step=f"{len(seen)}", steps=["a", "b", "c"])

    monkeypatch.setattr(run, "generate_guide", generate)
    return seen


def test_same_request_is_generated_once_and_used_in_both_arms(calls, tmp_path):
    with_past, without = make_pairs([query(1, "Kileri düzenle"), query(2, "Ütü yap")], Store(), tmp_path / "g.jsonl")
    assert calls == [(1, False), (1, True), (2, False)]
    assert with_past.past == [7] and with_past.plain != with_past.memory
    assert without.past == [] and without.plain == without.memory


def test_interrupted_run_continues_without_new_guides_for_finished_tasks(calls, tmp_path):
    path = tmp_path / "g.jsonl"
    first = make_pairs([query(1, "Kileri düzenle"), query(2, "bozuk")], Store(), path)
    calls.clear()
    again = make_pairs([query(1, "Kileri düzenle"), query(2, "bozuk"), query(3, "Ütü yap")], Store(), path)
    assert calls == [(3, False)]
    assert again[:2] == first
    assert again[1].plain is None and again[1].memory is None


def test_summary_is_memory_minus_plain():
    out = summarize([score(2), score(3)], [score(3), score(3, ["Ali"])], [[0], [1]])
    assert out["relevance"] == {"plain": 2.5, "memory": 3, "diff": 0.5, "ci95": [0, 1]}
    assert out["fabrication"]["diff"] == 0.5


def test_fabricated_items_are_matched_with_the_records_of_their_own_task():
    scores = [score(1, ["saksılar", "Ali"]), score(1, ["saksılar"])]
    assert from_records(scores, [[RECORD], []]) == {"items": 3, "sharing_a_word_with_given_records": 1}


def test_second_look_at_the_test_split_is_refused(monkeypatch, tmp_path):
    (tmp_path / "test_guides_gemma.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(run, "MEMORY", tmp_path)
    with pytest.raises(SystemExit):
        main(["--split", "test"])
