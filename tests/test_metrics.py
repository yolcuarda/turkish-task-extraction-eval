import random
from datetime import date

import numpy as np
import pytest
from scipy.stats import kendalltau

from eval.metrics import (
    Matching,
    coverage_split_rates,
    date_end_to_end,
    date_isolated,
    deadline_text_correct,
    dependency_violations,
    evaluable_edges,
    evaluate_dump,
    gold_as_resolved,
    kendall_tau_b,
    match_titles,
)
from eval.schema import GoldenDump, GoldTask
from planner.config import settings
from planner.schemas import Ranking, Task

TODAY = date(2026, 12, 9)


def fake_embed(vectors: dict[str, list[float]]):
    def embed(titles: list[str]) -> np.ndarray:
        m = np.array([vectors[t] for t in titles], dtype=float)
        return m / np.linalg.norm(m, axis=1, keepdims=True)

    return embed


def unit(deg: float) -> list[float]:
    r = np.radians(deg)
    return [float(np.cos(r)), float(np.sin(r))]


def gold(id, title, text=None, deadline=None, deps=()):
    return GoldTask(id=id, title=title, deadline_text=text, deadline=deadline, importance=2, effort="M", depends_on=list(deps), source_text=title)


def pred(id, title, text=None, deps=()):
    return Task(id=id, title=title, deadline_text=text, importance=2, effort="M", depends_on=list(deps), source_text=title)


def test_match_below_threshold():
    embed = fake_embed({"a": unit(0), "b": unit(60)})
    m = match_titles(["a"], ["b"], embed, 0.85)
    assert m.pairs == []
    m = match_titles(["a"], ["b"], embed, 0.4)
    assert m.pairs == [(0, 0)]


def test_match_greedy_conflict():
    embed = fake_embed({"p0": unit(0), "p1": unit(10), "g0": unit(2), "g1": unit(40)})
    m = match_titles(["p0", "p1"], ["g0", "g1"], embed, 0.9)
    assert m.pairs == [(0, 0)]
    m = match_titles(["p0", "p1"], ["g0", "g1"], embed, 0.7)
    assert sorted(m.pairs) == [(0, 0), (1, 1)]


def test_match_greedy_prefers_global_best_pair():
    embed = fake_embed({"p0": unit(0), "p1": unit(20), "g0": unit(1), "g1": unit(60)})
    m = match_titles(["p0", "p1"], ["g0", "g1"], embed, 0.5)
    assert sorted(m.pairs) == [(0, 0), (1, 1)]


def test_match_empty_sides():
    embed = fake_embed({"a": unit(0)})
    assert match_titles([], ["a"], embed, 0.5).pairs == []
    assert match_titles(["a"], [], embed, 0.5).pairs == []


def test_coverage_oversplit_spurious_hand_fixture():
    vecs = {
        "g0": unit(0), "g1": unit(90), "g2": unit(180),
        "p0": unit(1), "p1": unit(91), "p2": unit(10), "p3": unit(-90 + 360), "p4": unit(5),
    }
    embed = fake_embed(vecs)
    m = match_titles(["p0", "p1", "p2", "p3", "p4"], ["g0", "g1", "g2"], embed, 0.95)
    assert sorted(m.pairs) == [(0, 0), (1, 1)]
    r = coverage_split_rates(m, 5, 3)
    assert r["matched"] == 2 and r["n_gold"] == 3
    assert r["oversplit_n"] == 2
    assert r["spurious_n"] == 1
    assert r["matched"] / r["n_gold"] == pytest.approx(2 / 3)


def test_empty_pred_rates_zero():
    m = Matching([], np.zeros((0, 2)))
    r = coverage_split_rates(m, 0, 2)
    assert r["matched"] == 0 and r["oversplit_n"] == 0 and r["spurious_n"] == 0


def test_tau_known_values():
    assert kendall_tau_b([1, 2, 3], [1, 2, 3]) == pytest.approx(1.0)
    assert kendall_tau_b([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0)
    assert kendall_tau_b([1, 2, 3, 4], [1, 3, 2, 4]) == pytest.approx(4 / 6)
    assert kendall_tau_b([1, 2, 3], [1, 1, 2]) == pytest.approx(2 / np.sqrt(3 * 2))


def test_tau_undefined():
    assert kendall_tau_b([1], [1]) is None
    assert kendall_tau_b([], []) is None
    assert kendall_tau_b([1, 2, 3], [5, 5, 5]) is None


def test_tau_matches_scipy_random_with_ties():
    rng = random.Random(7)
    checked = 0
    for _ in range(200):
        n = rng.randint(2, 15)
        x = [rng.randint(1, 6) for _ in range(n)]
        y = [rng.randint(1, 6) for _ in range(n)]
        ours = kendall_tau_b(x, y)
        theirs = kendalltau(x, y, variant="b").statistic
        if ours is None:
            assert np.isnan(theirs)
        else:
            assert ours == pytest.approx(theirs, abs=1e-9)
            checked += 1
    assert checked > 100


def test_deadline_text():
    g = [gold(1, "a", "Cumaya kadar"), gold(2, "b", None), gold(3, "c", "yarın")]
    p = [pred(1, "a", " cumaya KADAR "), pred(2, "b", None), pred(3, "c", "haftaya")]
    assert deadline_text_correct(p, g, [(0, 0), (1, 1), (2, 2)]) == 2
    assert deadline_text_correct([pred(1, "a", "iki gün sonra")], [gold(1, "a", "İki gün sonra")], [(0, 0)]) == 1
    assert deadline_text_correct([pred(1, "a", "ılık")], [gold(1, "a", "ILIK")], [(0, 0)]) == 1
    p2 = [pred(1, "b", "x")]
    assert deadline_text_correct(p2, g, [(0, 1)]) == 0


def test_date_isolated_and_end_to_end():
    g = [
        gold(1, "a", "yarın", date(2026, 12, 10)),
        gold(2, "b", "hafta sonu", None),
        gold(3, "c", "yarın", date(2026, 12, 11)),
        gold(4, "d", None, None),
    ]
    assert date_isolated(g, TODAY) == (2, 3)
    p = [pred(1, "a", "yarın"), pred(2, "b", None), pred(3, "c", "yarın")]
    assert date_end_to_end(p, g, [(0, 0), (1, 1), (2, 2)], TODAY) == (2, 3)
    assert date_end_to_end([pred(1, "d", "yarın")], g, [(0, 3)], TODAY) == (0, 1)
    assert date_end_to_end(p, g, [(0, 0), (1, 1), (2, 2)], TODAY, dated_only=True) == (1, 2)


def test_gold_as_resolved_status():
    g = [gold(1, "a", None), gold(2, "b", "yarın", date(2026, 12, 10)), gold(3, "c", "hafta sonu", None)]
    r = gold_as_resolved(g)
    assert [t.deadline_status for t in r] == ["none", "resolved", "unresolved"]


def golden(tasks, order):
    return GoldenDump(id="d", today=TODAY, dump="x", tasks=tasks, order=order)


def test_dependency_violations():
    g = golden([gold(1, "a", deps=[2]), gold(2, "b"), gold(3, "c", deps=[2])], [[2], [1], [3]])
    p = [pred(1, "a"), pred(2, "b"), pred(3, "c")]
    from planner.schemas import RankedTask

    def ranked(t, rank):
        return RankedTask(**t.model_dump(), deadline=None, deadline_status="none", rank=rank, label="A", score=0.0, effective_score=0.0, overdue=False, reason="")

    pairs = [(0, 0), (1, 1), (2, 2)]
    ok = Ranking(tasks=[ranked(p[1], 1), ranked(p[0], 2), ranked(p[2], 3)], dropped_edges=[])
    assert dependency_violations(ok, p, g, pairs) == 0
    bad = Ranking(tasks=[ranked(p[0], 1), ranked(p[2], 2), ranked(p[1], 3)], dropped_edges=[])
    assert dependency_violations(bad, p, g, pairs) == 2
    assert dependency_violations(bad, p, g, [(0, 0), (2, 2)]) == 0
    assert evaluable_edges(g, pairs) == 2
    assert evaluable_edges(g, [(0, 0), (2, 2)]) == 0


def test_match_nan_similarity_never_matches():
    m = match_titles(["a"], ["b"], lambda titles: np.full((len(titles), 2), np.nan), 0.5)
    assert m.pairs == []


def test_evaluate_dump_perfect_prediction():
    g = golden(
        [gold(1, "a", "yarın", date(2026, 12, 10), deps=[2]), gold(2, "b"), gold(3, "c", "yarın", date(2026, 12, 10))],
        [[2], [3], [1]],
    )
    p = [pred(1, "a", "yarın", deps=[2]), pred(2, "b"), pred(3, "c", "yarın")]
    embed = fake_embed({"a": unit(0), "b": unit(90), "c": unit(180)})
    row, ranking = evaluate_dump(g, p, embed, settings.scoring, 0.9)
    assert row["matched"] == 3 and row["oversplit_n"] == 0 and row["spurious_n"] == 0
    assert row["deadline_text_ok"] == 3 - 0
    assert row["date_e2e_ok"] == row["date_e2e_n"] == 3
    assert row["violations"] == 0
    assert len(ranking.tasks) == 3
