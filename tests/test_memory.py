import numpy as np
import pytest

from planner.memory import MemoryStore, MemoryUnavailable
from planner.schemas import MemoryRecord

VECTORS = {
    "Spor ayakkabı al": [0.6, 0.8],
    "Ofis sandalyesi sipariş et": [0.8, 0.6],
    "Banyoyu temizle": [1.0, 0.0],
    "Anneme hediye al": [0.6, 0.8],
}


class FakeEmbed:
    def __init__(self):
        self.calls = []

    def __call__(self, texts, prefix):
        self.calls.append((prefix, texts))
        return np.array([VECTORS[t] for t in texts])


def record(id, title):
    return MemoryRecord(id=id, title=title, how_started="Önce küçük bir adım attım.", helpful=True)


@pytest.fixture
def embed():
    return FakeEmbed()


@pytest.fixture
def store(tmp_path, embed):
    s = MemoryStore(tmp_path / "personal", embed)
    s.add(record(1, "Banyoyu temizle"))
    s.add(record(2, "Ofis sandalyesi sipariş et"))
    return s


def test_search_returns_closest_record_first(store):
    found = store.search("Spor ayakkabı al", 2)
    assert [r.id for r, _ in found] == [2, 1]
    assert [s for _, s in found] == pytest.approx([0.96, 0.6])


@pytest.mark.parametrize(("k", "count"), [(1, 1), (10, 2)])
def test_search_returns_at_most_k_records(store, k, count):
    assert len(store.search("Spor ayakkabı al", k)) == count


def test_empty_store_finds_nothing_without_embedding(tmp_path, embed):
    assert MemoryStore(tmp_path, embed).search("Spor ayakkabı al", 3) == []
    assert embed.calls == []


def test_records_get_passage_prefix_and_search_text_gets_query_prefix(store, embed):
    store.search("Spor ayakkabı al", 1)
    assert embed.calls == [
        ("passage: ", ["Banyoyu temizle", "Ofis sandalyesi sipariş et"]),
        ("query: ", ["Spor ayakkabı al"]),
    ]


def test_record_added_after_search_is_found_and_only_it_is_embedded(store, embed):
    store.search("Spor ayakkabı al", 1)
    store.add(record(3, "Anneme hediye al"))
    embed.calls.clear()
    assert store.search("Spor ayakkabı al", 1)[0][0].id == 3
    assert embed.calls[0] == ("passage: ", ["Anneme hediye al"])


def test_second_search_during_the_first_embedding_keeps_vectors_and_records_aligned(tmp_path, embed):
    results = []

    def interrupted(texts, prefix):
        if prefix == "passage: " and not results:
            results.append(None)
            results[0] = s.search("Anneme hediye al", 3)
        return embed(texts, prefix)

    s = MemoryStore(tmp_path, interrupted)
    s.add(record(1, "Spor ayakkabı al"))
    s.add(record(2, "Ofis sandalyesi sipariş et"))
    results.append(s.search("Anneme hediye al", 3))
    s.add(record(3, "Banyoyu temizle"))
    results.append(s.search("Anneme hediye al", 3))
    assert [[(r.id, round(score, 2)) for r, score in found] for found in results] == [
        [(1, 1.0), (2, 0.96)],
        [(1, 1.0), (2, 0.96)],
        [(1, 1.0), (2, 0.96), (3, 0.6)],
    ]


def test_records_survive_restart(store, tmp_path, embed):
    reopened = MemoryStore(tmp_path / "personal", embed)
    assert reopened.records == store.records
    assert reopened.search("Spor ayakkabı al", 2) == store.search("Spor ayakkabı al", 2)


def test_duplicate_id_is_rejected_and_nothing_is_saved(store, tmp_path, embed):
    with pytest.raises(ValueError, match="id zaten var"):
        store.add(record(2, "Anneme hediye al"))
    assert len(store.records) == len(MemoryStore(tmp_path / "personal", embed).records) == 2


def test_broken_file_raises_instead_of_starting_empty(tmp_path, embed):
    (tmp_path / "records.json").write_text('[{"id": 1', encoding="utf-8")
    with pytest.raises(MemoryUnavailable, match="records.json"):
        MemoryStore(tmp_path, embed)


def test_missing_embedding_model_is_reported_as_unavailable_memory(tmp_path):
    def offline(texts, prefix):
        raise OSError("no connection")

    s = MemoryStore(tmp_path, offline)
    s.add(record(1, "Banyoyu temizle"))
    with pytest.raises(MemoryUnavailable):
        s.similar("Anneme hediye al")


def test_next_id_follows_the_largest_id(tmp_path, embed):
    s = MemoryStore(tmp_path, embed)
    assert s.next_id == 1
    s.add(record(7, "Banyoyu temizle"))
    s.add(record(3, "Anneme hediye al"))
    assert s.next_id == 8


@pytest.mark.parametrize(("min_score", "ids"), [(0.6, [2, 1]), (0.7, [2]), (0.99, [])])
def test_records_below_the_score_floor_are_dropped(store, min_score, ids):
    assert [r.id for r, _ in store.search("Spor ayakkabı al", 3, min_score)] == ids


def test_two_running_apps_keep_each_others_records(tmp_path, embed):
    first, second = MemoryStore(tmp_path, embed), MemoryStore(tmp_path, embed)
    first.add(record(first.next_id, "Spor ayakkabı al"))
    second.add(record(second.next_id, "Banyoyu temizle"))
    assert [(r.id, r.title) for r in MemoryStore(tmp_path, embed).records] == [
        (1, "Spor ayakkabı al"),
        (2, "Banyoyu temizle"),
    ]


def test_record_deleted_from_the_file_stays_deleted_and_scores_stay_right(tmp_path, embed):
    s, editor = MemoryStore(tmp_path, embed), MemoryStore(tmp_path / "edited", embed)
    s.add(record(1, "Spor ayakkabı al"))
    s.add(record(2, "Ofis sandalyesi sipariş et"))
    s.search("Anneme hediye al", 3)
    editor.add(record(2, "Ofis sandalyesi sipariş et"))
    (tmp_path / "edited" / "records.json").replace(tmp_path / "records.json")
    s.add(record(3, "Banyoyu temizle"))
    assert [(r.id, round(score, 2)) for r, score in s.search("Anneme hediye al", 3)] == [(2, 0.96), (3, 0.6)]


def test_file_damaged_while_running_is_not_overwritten(tmp_path, embed):
    s = MemoryStore(tmp_path, embed)
    s.add(record(1, "Spor ayakkabı al"))
    (tmp_path / "records.json").write_text('[{"id": 1', encoding="utf-8")
    with pytest.raises(MemoryUnavailable):
        s.add(record(2, "Banyoyu temizle"))
    assert (tmp_path / "records.json").read_text(encoding="utf-8") == '[{"id": 1'
