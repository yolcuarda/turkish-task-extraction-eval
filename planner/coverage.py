import re

from planner.dates import normalize
from planner.schemas import Task

TITLES = ["dr", "prof", "doç", "av", "sn", "no"]
SENTENCE_END = re.compile(
    "".join(rf"(?<!(?i:\b{a}\.))" for a in TITLES)
    + r"(?<=[.!?…])(?:\s+(?=[A-ZÇĞİÖŞÜ])|(?<!\d\.)(?<!\bvb\.)(?<!\bvs\.)\s+)|\n+"
)
TWO_JOBS = re.compile(r"\bondan once\b|\bama once\b|\b(?!cumadan\b)\w+m[ae]d[ae]n once\b|\bonce\b.*\bsonra\b")
STEM = 5


def stems(text: str) -> set[str]:
    return {w[:STEM] for w in re.findall(r"\w+", normalize(text)) if len(w) > 1}


def split_sentences(dump: str) -> list[str]:
    parts = (p.strip(" \t-*•") for p in SENTENCE_END.split(dump))
    return [p for p in parts if any(not s.isdigit() for s in stems(p))]


def check_coverage(dump: str, tasks: list[Task]) -> tuple[list[str], list[str]]:
    sentences = split_sentences(dump)
    words = [stems(s) for s in sentences]
    claims = [0] * len(sentences)
    covered: set[int] = set()
    for t in tasks:
        source = stems(t.source_text) or stems(t.title)
        overlap = [len(source & w) / len(source | w) for w in words]
        best = max(range(len(words)), key=overlap.__getitem__, default=None)
        if best is not None and overlap[best] > 0:
            claims[best] += 1
            covered.add(best)
        covered |= {i for i, w in enumerate(words) if w <= source}
    no_task = [s for i, s in enumerate(sentences) if i not in covered]
    one_of_two = [s for s, n in zip(sentences, claims) if n == 1 and TWO_JOBS.search(normalize(s))]
    return no_task, one_of_two
