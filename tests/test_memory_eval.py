import json

import numpy as np
import pytest

from eval.run_memory_eval import (
    MEMORY,
    compare,
    diff_interval,
    e5_search,
    evaluate,
    evaluate_words,
    floor_report,
    group_queries,
    hit_at_k,
    main,
    recall_at_k,
    title,
    title_and_start,
    word_search,
)
from eval.schema import MemoryQuery
from planner.config import settings
from planner.schemas import MemoryRecord


def record(id, title):
    return MemoryRecord(id=id, title=title, how_started="x", helpful=True)


def query(id, title, relevant):
    return MemoryQuery(id=id, split="dev", title=title, source_text=title, deadline=None, effort="S", relevant=relevant)


RECORDS = [
    record(38, "Yeni kulaklık al"),
    record(39, "Ofis sandalyesi sipariş et"),
    record(40, "Anneme hediye al"),
    record(45, "Memlekete uçak bileti al"),
]


@pytest.mark.parametrize(("k", "expected"), [(1, 1 / 3), (3, 2 / 3), (5, 2 / 3)])
def test_recall_divides_by_number_of_relevant_records(k, expected):
    assert recall_at_k([38, 45, 40], [38, 39, 40], k) == pytest.approx(expected)


def test_recall_is_one_when_all_relevant_found_below_k():
    assert recall_at_k([7, 26], [26], 5) == 1


@pytest.mark.parametrize(("k", "expected"), [(1, 0), (2, 1)])
def test_hit_needs_one_relevant_record_in_first_k(k, expected):
    assert hit_at_k([45, 40], [38, 39, 40], k) == expected


def test_word_search_returns_only_records_sharing_a_word():
    found = word_search(RECORDS)("Spor ayakkabı al")
    assert set(found) == {38, 40, 45}


def test_word_search_puts_larger_overlap_first():
    assert word_search(RECORDS)("Tren bileti al")[0] == 45


def test_evaluate_scores_answered_queries_only():
    answers = {"a": [1], "b": [9], "c": [1, 2]}
    queries = [query(1, "a", [1]), query(2, "b", [1, 2]), query(3, "c", [])]
    scores = evaluate(answers.__getitem__, queries)
    assert scores["recall@1"] == [1, 0]
    assert scores["hit@5"] == [1, 0]


def test_word_ties_are_averaged_over_record_orders():
    ties = [record(1, "Süt al"), record(2, "Ekmek al")]
    scores = evaluate_words(ties, title, [query(1, "Kalem al", [1])])
    assert scores["recall@1"][0] == pytest.approx(0.5, abs=0.05)
    assert scores["recall@3"][0] == 1


def test_e5_search_ranks_by_similarity_and_uses_chosen_text_and_prefix():
    calls = []

    def embed(texts, prefix):
        calls.append((prefix, texts))
        return np.array([[1.0, 0.0], [0.8, 0.6]] if len(texts) == 2 else [[0.6, 0.8]])

    found = e5_search(RECORDS[:2], title_and_start, "passage: ", embed)("Spor ayakkabı al")
    assert found == [39, 38]
    assert calls == [
        ("passage: ", ["Yeni kulaklık al. x", "Ofis sandalyesi sipariş et. x"]),
        ("query: ", ["Spor ayakkabı al"]),
    ]


def test_queries_sharing_a_record_are_grouped_even_through_a_third_query():
    queries = [query(1, "a", [1]), query(2, "b", [2]), query(3, "c", [5]), query(4, "d", [1, 2])]
    assert sorted(group_queries(queries)) == [[0, 1, 3], [2]]


def test_interval_is_exact_when_every_query_gains_the_same():
    assert diff_interval([1, 1, 1], [0.5, 0.5, 0.5], [[0, 1], [2]]) == (0.5, 0.5)


def test_interval_resamples_groups_not_queries():
    low, high = diff_interval([1, 1, 0], [0, 0, 0], [[0, 1], [2]])
    assert (low, high) == (0, 1)


def floor_embed(texts, prefix):
    table = {"a": [1, 0], "b": [0, 1], "r1": [0.9, 0.2], "r2": [0.8, 0.7], "r3": [0.1, 0.3]}
    return np.array([table[t] for t in texts], dtype=float)


FLOOR_RECORDS = [record(1, "r1"), record(2, "r2"), record(3, "r3")]
FLOOR_QUERIES = [query(1, "a", [1, 3]), query(2, "b", [2])]


def test_floor_is_the_lowest_correct_score_in_the_top_k():
    report = floor_report(FLOOR_RECORDS, FLOOR_QUERIES, 2, floor_embed)
    assert report == {
        "min_score": 0.7,
        "correct_in_top_k": 2,
        "correct_in_top_k_kept": 2,
        "unrelated_in_top_k": 2,
        "unrelated_in_top_k_kept": 1,
        "all_unrelated_dropped": 0.667,
        "all_correct": 3,
        "all_correct_kept": 2,
    }


def test_config_uses_the_measured_floor_of_the_current_embedder():
    results = json.loads((MEMORY / "dev_results.json").read_text(encoding="utf-8"))
    assert settings.memory.min_score == results["score_floor"]["min_score"]
    assert settings.eval.embed_model == results["config"]["embed_model"]


def test_given_floor_is_applied_and_not_measured_again():
    report = floor_report(FLOOR_RECORDS, FLOOR_QUERIES, 2, floor_embed, floor=0.8)
    assert (report["min_score"], report["correct_in_top_k"], report["correct_in_top_k_kept"]) == (0.8, 2, 1)


@pytest.mark.parametrize(("split", "count"), [("dev", 6), ("test", 2)])
def test_only_the_chosen_search_is_run_on_the_test_split(monkeypatch, split, count):
    monkeypatch.setattr("eval.run_memory_eval.e5_search", lambda records, text, prefix: lambda title: [38])
    monkeypatch.setattr("eval.run_memory_eval.SHUFFLES", 1)
    rows = compare(RECORDS, [query(1, "Kitap al", [38])], split)
    assert len(rows) == count
    assert {"word overlap, title", "e5 query/passage, title"} <= rows.keys()


def test_second_look_at_the_test_split_is_refused(monkeypatch, tmp_path):
    (tmp_path / "test_results.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr("eval.run_memory_eval.MEMORY", tmp_path)
    with pytest.raises(SystemExit):
        main(["--split", "test"])
