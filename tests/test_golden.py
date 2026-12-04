import json
import re
from pathlib import Path

import pytest

from eval.schema import GoldenDump

GOLDEN = Path(__file__).resolve().parent.parent / "eval" / "golden"
FILES = sorted(GOLDEN.glob("dump_*.json"))

CONTAMINATION = [
    "market alışverişi",
    "faturayı yatır",
    "fatura yatır",
    "kira öde",
    "kirayı öde",
    "ağaçlar konusu",
    "ağaçlara bak",
    "staj başvuru",
    "cv'yi",
    "odayı topla",
    "anneyi ara",
    "annemi ara",
    "diş randevu",
    "dişçi",
    "veri setini",
    "modeli eğit",
    "proje teslim",
    "spor salonu",
    "kassel",
    "erasmus",
    "lineer cebir",
    "makine öğrenmesi ödev",
    "doğum günü hediye",
    "kütüphane",
    "kitabı iade",
    "slayt",
    "sunum",
    "kargo",
    "pencere",
    "raporu bitir",
    "fizik sınav",
    "dinamik konusu",
    "şablon",
    "dolabı düzenle",
    "dolap düzenle",
]


def load(path):
    return GoldenDump.model_validate_json(path.read_text(encoding="utf-8"))


def test_count():
    assert [p.name for p in FILES] == [f"dump_{i:02d}.json" for i in range(1, 26)]


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_valid_and_ids(path):
    g = load(path)
    assert g.id == path.stem
    assert 3 <= len(g.tasks) <= 12


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_spans_verbatim(path):
    g = load(path)
    for t in g.tasks:
        if t.deadline_text is not None:
            assert t.deadline_text in g.dump, (t.id, t.deadline_text)
        else:
            assert t.deadline is None
        for piece in t.source_text.split(" … "):
            assert piece and piece in g.dump, (t.id, piece)


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_no_contamination(path):
    text = load(path).dump.casefold()
    hits = [p for p in CONTAMINATION if p.casefold() in text]
    assert not hits


def test_today_spread():
    todays = [load(p).today for p in FILES]
    assert {d.weekday() for d in todays} == set(range(7))
    assert sum(1 for d in todays if d.month == 12 and 28 <= d.day <= 31) >= 3


def test_coverage_table():
    rows = [ln for ln in (GOLDEN / "COVERAGE.md").read_text(encoding="utf-8").splitlines() if ln.startswith("| ") and "dump_" in ln.split("|")[2]]
    assert rows
    for row in rows:
        label = row.split("|")[1].strip()
        if label.startswith("-meden"):
            continue
        assert len(re.findall(r"dump_\d\d", row)) >= 3, label
