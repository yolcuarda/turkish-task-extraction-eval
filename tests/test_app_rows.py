from datetime import date

import pytest

from planner.config import settings
from planner.dates import resolve_tasks
from planner.ranking import rank_tasks
from planner.schemas import Task
from planner.ui_rows import append_tasks, assign_ids, missing_dates, missing_refs, remove_task, rows_to_tasks

TODAY = date(2026, 12, 3)


def row(**kw):
    base = {"id": 1, "title": "a", "deadline_text": "", "importance": 2, "effort": "M", "depends_on": "", "source_text": "x"}
    return base | kw


def rank(tasks):
    return rank_tasks(resolve_tasks(tasks, TODAY), TODAY, settings.scoring)


def test_new_row_gets_next_id():
    tasks = rows_to_tasks([row(id=1), row(id=5, title="b"), row(id=float("nan"), title="c"), row(id=None, title="d")])
    assert [t.id for t in tasks] == [1, 5, 6, 7]
    assert len(rank(tasks).tasks) == 4


def test_new_row_defaults():
    t = rows_to_tasks([{"title": "yeni", "deadline_text": "  "}])[0]
    assert (t.id, t.importance, t.effort, t.deadline_text, t.source_text, t.depends_on) == (1, 2, "M", None, "", [])
    rank([t])


def test_empty_and_all_deleted():
    assert rows_to_tasks([]) == []
    assert rank([]).tasks == []


def test_deleted_dependency_reference_allowed():
    tasks = rows_to_tasks([row(id=2, depends_on="1")])
    assert tasks[0].depends_on == [1]
    assert len(rank(tasks).tasks) == 1


def test_blank_title_skipped():
    tasks = rows_to_tasks([row(id=1, title="  "), row(id=2, title=None), row(id=3, title="ok")])
    assert [t.id for t in tasks] == [3]
    rank(tasks)


def test_depends_on_parsing():
    tasks = rows_to_tasks([row(id=1), row(id=2, title="b"), row(id=3, title="c", depends_on="1, x, 3, 2")])
    assert tasks[2].depends_on == [1, 2]
    assert rows_to_tasks([row(id=3, depends_on="1, x, 3")])[0].depends_on == [1]
    rank(tasks)


def test_cycle_does_not_crash():
    tasks = rows_to_tasks([row(id=1, depends_on="2"), row(id=2, title="b", depends_on="1")])
    assert rank(tasks).dropped_edges


def test_duplicate_id_reassigned():
    tasks = rows_to_tasks([row(id=1), row(id=1, title="b")])
    assert sorted(t.id for t in tasks) == [1, 2]


def test_deleted_dependency_target_is_not_reused():
    rows = [row(id=1, title="a", depends_on="3"), row(id=2, title="b"), row(id=None, title="yeni")]
    tasks = rows_to_tasks(rows)
    assert [t.id for t in tasks] == [1, 2, 4]
    assert missing_refs(tasks) == [("a", 3)]


def test_assign_ids_persists_once_and_skips_untitled_rows():
    rows, changed = assign_ids([row(id=1), row(id=None, title="yeni"), row(id=None, title="")])
    assert changed is True
    assert [r["id"] for r in rows] == [1, 2, None]
    assert assign_ids(rows) == (rows, False)


def test_finished_task_leaves_the_table_and_other_tasks_stop_waiting_for_it():
    rows = [{"id": 1, "title": "Notları al"}, {"id": 2, "title": "Çalış", "depends_on": "1, 3"}, {"id": 3, "title": "Kitabı bul"}]
    left = rows_to_tasks(remove_task(rows, 1))
    assert [(t.id, t.depends_on) for t in left] == [(2, [3]), (3, [])]
    assert missing_refs(left) == []


def test_date_left_in_the_sentence_is_reported_until_it_is_filled_in():
    lost = row(title="Faturayı öde", source_text="öbür gün faturayı ödemem lazım")
    assert missing_dates(rows_to_tasks([lost]), TODAY) == [("Faturayı öde", "öbür gün faturayı ödemem lazım")]
    assert missing_dates(rows_to_tasks([lost | {"deadline_text": "öbür gün"}]), TODAY) == []
    assert missing_dates(rows_to_tasks([row(source_text="bir ara markete git"), row(id=2, source_text="")]), TODAY) == []


def test_new_tasks_are_added_below_with_their_own_dependencies():
    old = [row(id=1), row(id=3, title="b", depends_on="1, 7"), row(id=None, title="c", source_text="")]
    new = [
        Task(id=1, title="d", deadline_text="yarın", importance=3, effort="S", source_text="d"),
        Task(id=2, title="e", deadline_text=None, importance=1, effort="L", depends_on=[1], source_text="e"),
    ]
    rows = append_tasks(old, new)
    assert [(r["id"], r["title"], r["depends_on"]) for r in rows] == [
        (1, "a", ""),
        (3, "b", "1, 7"),
        (8, "c", ""),
        (9, "d", ""),
        (10, "e", "9"),
    ]
    assert missing_refs(rows_to_tasks(rows)) == [("b", 7)]
    assert append_tasks([], new)[1]["depends_on"] == "1"
