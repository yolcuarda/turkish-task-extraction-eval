from collections import Counter

from eval.run_memory_eval import read_jsonl
from eval.schema import MemoryQuery
from planner.schemas import MemoryRecord

RECORDS = read_jsonl("records.jsonl", MemoryRecord)
QUERIES = read_jsonl("queries.jsonl", MemoryQuery)


def test_ids_and_titles_are_unique():
    for items in (RECORDS, QUERIES):
        assert [i.id for i in items] == list(range(1, 61))
        assert len({i.title for i in items}) == 60


def test_relevant_ids_exist():
    known = {r.id for r in RECORDS}
    for q in QUERIES:
        assert set(q.relevant) <= known
        assert len(q.relevant) == len(set(q.relevant))


def test_split_sizes():
    assert Counter((q.split, bool(q.relevant)) for q in QUERIES) == {
        ("dev", True): 16,
        ("dev", False): 4,
        ("test", True): 33,
        ("test", False): 7,
    }


def test_dev_and_test_share_no_relevant_record():
    dev, test = ({i for q in QUERIES if q.split == s for i in q.relevant} for s in ("dev", "test"))
    assert not dev & test
