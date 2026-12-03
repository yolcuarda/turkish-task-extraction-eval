import random
from datetime import date, timedelta

import pytest

from planner.config import ScoringConfig
from planner.ranking import rank_tasks
from planner.schemas import ResolvedTask

TODAY = date(2026, 12, 3)
SC = ScoringConfig(
    w_urgency=0.6,
    w_importance=0.4,
    w_quick_win=0.1,
    null_deadline_days=14,
    effort_days={"S": 0.1, "M": 0.5, "L": 1.5},
)


def mk(id, days=None, imp=2, effort="M", deps=(), status=None, text=None):
    deadline = TODAY + timedelta(days=days) if days is not None else None
    if status is None:
        status = "resolved" if deadline else "none"
    return ResolvedTask(
        id=id,
        title=f"t{id}",
        deadline_text=text if text is not None else (deadline.isoformat() if deadline else None),
        importance=imp,
        effort=effort,
        depends_on=list(deps),
        source_text="x",
        deadline=deadline,
        deadline_status=status,
    )


def order(r):
    return [t.id for t in r.tasks]


def test_dependencies_never_violated():
    rng = random.Random(42)
    for _ in range(200):
        n = rng.randint(1, 15)
        tasks = [
            mk(
                i,
                days=rng.choice([None, -3, 0, 1, 5, 20]),
                imp=rng.randint(1, 3),
                effort=rng.choice("SML"),
                deps=rng.sample(range(1, i), rng.randint(0, min(3, i - 1))),
            )
            for i in range(1, n + 1)
        ]
        rng.shuffle(tasks)
        r = rank_tasks(tasks, TODAY, SC)
        pos = {t.id: t.rank for t in r.tasks}
        assert len(pos) == n
        assert not r.dropped_edges
        for t in tasks:
            for d in t.depends_on:
                assert pos[d] < pos[t.id]


def test_priority_inheritance():
    a = mk(1, days=None, imp=1, effort="L")
    b = mk(2, days=1, imp=3, effort="S", deps=[1])
    c = mk(3, days=10, imp=2, effort="M")
    r = rank_tasks([a, b, c], TODAY, SC)
    assert order(r) == [1, 2, 3]
    assert r.tasks[0].effective_score == r.tasks[1].score
    assert "B buna bağlı" in r.tasks[0].reason


def test_overdue_before_due_today():
    r = rank_tasks([mk(1, days=0), mk(2, days=-2)], TODAY, SC)
    assert order(r) == [2, 1]
    assert r.tasks[0].overdue and not r.tasks[1].overdue


def test_same_deadline_larger_effort_first():
    r = rank_tasks([mk(1, days=3, effort="S"), mk(2, days=3, effort="L")], TODAY, SC)
    assert order(r) == [2, 1]


def test_no_deadline_quick_win_and_null_days():
    r = rank_tasks([mk(1, effort="L"), mk(2, effort="S")], TODAY, SC)
    assert order(r) == [2, 1]
    plain = rank_tasks([mk(1, days=14, effort="L")], TODAY, SC).tasks[0].score
    assert r.tasks[1].score == pytest.approx(plain)
    s_nodl = r.tasks[0].score
    s_dl = rank_tasks([mk(1, days=14, effort="S")], TODAY, SC).tasks[0].score
    assert s_nodl - s_dl == pytest.approx(SC.w_quick_win)


def test_cycle_drops_one_edge():
    tasks = [mk(1, days=5, deps=[2]), mk(2, days=5, imp=3, deps=[1])]
    r = rank_tasks(tasks, TODAY, SC)
    assert len(r.dropped_edges) == 1
    assert sorted(order(r)) == [1, 2]
    assert r.dropped_edges[0][0] == 1


def kept_deps_respected(tasks, r):
    pos = {i: n for n, i in enumerate(order(r))}
    dropped = set(r.dropped_edges)
    return all(pos[d] < pos[t.id] for t in tasks for d in t.depends_on if (t.id, d) not in dropped)


def test_cycle_break_spares_edge_downstream_of_cycle():
    tasks = [
        mk(1, effort="L", deps=[2]),
        mk(2, effort="L", deps=[1]),
        mk(3, imp=1, effort="L", deps=[1]),
        mk(4, days=0, imp=3, effort="S", deps=[3]),
    ]
    r = rank_tasks(tasks, TODAY, SC)
    assert r.dropped_edges == [(2, 1)]
    assert order(r) == [2, 1, 3, 4]


def test_cycle_break_spares_bridge_between_cycles():
    tasks = [
        mk(1, deps=[2]),
        mk(2, deps=[1]),
        mk(3, imp=1, effort="L", deps=[1]),
        mk(5, deps=[3, 6]),
        mk(6, deps=[5]),
    ]
    r = rank_tasks(tasks, TODAY, SC)
    assert set(r.dropped_edges) == {(2, 1), (6, 5)}
    assert kept_deps_respected(tasks, r)


def test_random_cyclic_graphs_drop_only_cycle_edges():
    rng = random.Random(7)
    for _ in range(200):
        n = rng.randint(2, 12)
        tasks = [
            mk(
                i,
                days=rng.choice([None, 0, 3, 10]),
                imp=rng.randint(1, 3),
                effort=rng.choice("SML"),
                deps=rng.sample([j for j in range(1, n + 1) if j != i], rng.randint(0, min(3, n - 1))),
            )
            for i in range(1, n + 1)
        ]
        graph = {t.id: set(t.depends_on) for t in tasks}
        r = rank_tasks(tasks, TODAY, SC)
        assert sorted(order(r)) == list(range(1, n + 1))
        assert kept_deps_respected(tasks, r)
        for t, d in r.dropped_edges:
            seen, stack = {d}, [d]
            while stack:
                for m in graph[stack.pop()] - seen:
                    seen.add(m)
                    stack.append(m)
            assert t in seen


def test_unknown_dependency_ignored():
    r = rank_tasks([mk(1, deps=[99])], TODAY, SC)
    assert order(r) == [1]
    assert "önce" not in r.tasks[0].reason


def test_label_aa_on_27():
    r = rank_tasks([mk(i) for i in range(1, 28)], TODAY, SC)
    labels = [t.label for t in r.tasks]
    assert labels[0] == "A" and labels[25] == "Z" and labels[-1] == "AA"


def test_deterministic():
    rng = random.Random(7)
    tasks = [mk(i, days=rng.choice([None, 2, 5]), imp=rng.randint(1, 3), effort=rng.choice("SML")) for i in range(1, 20)]
    assert rank_tasks(tasks, TODAY, SC) == rank_tasks(list(reversed(tasks)), TODAY, SC)


def test_reasons():
    tasks = [
        mk(1, days=5, imp=1, effort="S"),
        mk(2, days=0, imp=3, deps=[1]),
        mk(3, days=-1),
        mk(4),
        mk(5, status="unresolved", text="ay sonu"),
    ]
    r = rank_tasks(tasks, TODAY, SC)
    by = {t.id: t for t in r.tasks}
    assert all(t.reason for t in r.tasks)
    assert by[1].reason.startswith("Deadline 8 Ara (5 gün) · önem düşük · efor S")
    assert f"{by[2].label} buna bağlı" in by[1].reason
    assert f"önce {by[1].label} bitmeli" in by[2].reason
    assert "Deadline bugün" in by[2].reason
    assert "Gecikmiş: 2 Ara" in by[3].reason
    assert "Deadline yok" in by[4].reason
    assert "Deadline çözülemedi: 'ay sonu'" in by[5].reason
