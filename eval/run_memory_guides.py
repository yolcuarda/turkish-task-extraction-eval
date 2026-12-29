import argparse
import json
from datetime import date
from pathlib import Path
from statistics import mean

from pydantic import BaseModel

from eval.judge import PROMPT_VERSION as JUDGE_PROMPT
from eval.judge import score_guides
from eval.run_memory_eval import MEMORY, RESAMPLES, SEED, diff_interval, group_queries, read_jsonl
from eval.schema import GuideRecord, GuideScore, MemoryQuery
from planner.config import ROOT, settings
from planner.coverage import stems
from planner.guide import MEMORY_PROMPT_VERSION, PROMPT_VERSION, generate_guide
from planner.llm import LLMOutputError
from planner.memory import MemoryStore
from planner.ollama_server import ensure_ollama
from planner.schemas import Guide, MemoryRecord, RankedTask

RUNS = ROOT / "eval" / "runs" / "memory"
METRICS = ("relevance", "first_step_concrete", "coherence", "fabrication")


class GuidePair(BaseModel):
    query_id: int
    past: list[int]
    plain: Guide | None
    memory: Guide | None


def make_pair(q: MemoryQuery, store: MemoryStore) -> GuidePair:
    task = RankedTask(
        id=q.id, title=q.title, deadline_text=None, importance=2, effort=q.effort, source_text=q.source_text,
        deadline=q.deadline, deadline_status="resolved" if q.deadline else "none",
        rank=1, label="", score=0, effective_score=0, overdue=False, reason="",
    )
    past = store.similar(q.title)
    pair = GuidePair(query_id=q.id, past=[r.id for r in past], plain=None, memory=None)
    try:
        pair.plain = generate_guide(task, date.today())
        pair.memory = generate_guide(task, date.today(), past) if past else pair.plain
    except LLMOutputError:
        pass
    return pair


def make_pairs(queries: list[MemoryQuery], store: MemoryStore, path: Path) -> list[GuidePair]:
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    done = {p.query_id: p for p in map(GuidePair.model_validate_json, lines)}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for q in queries:
            if q.id not in done:
                done[q.id] = make_pair(q, store)
                f.write(done[q.id].model_dump_json() + "\n")
                f.flush()
    return [done[q.id] for q in queries]


def judge(queries: list[MemoryQuery], guides: list[Guide]) -> list[GuideScore]:
    return score_guides([
        GuideRecord(
            dump_id="memory", task_id=q.id, title=q.title, source_text=q.source_text,
            deadline=q.deadline, effort=q.effort, guide=g,
        )
        for q, g in zip(queries, guides)
    ])


def from_records(scores: list[GuideScore], past: list[list[MemoryRecord]]) -> dict[str, int]:
    words = [set().union(*(stems(f"{r.title} {r.how_started}") for r in records)) for records in past]
    items = [bool(stems(item) & w) for s, w in zip(scores, words) for item in s.fabricated_items]
    return {"items": len(items), "sharing_a_word_with_given_records": sum(items)}


def summarize(plain: list[GuideScore], memory: list[GuideScore], groups: list[list[int]]) -> dict[str, dict]:
    out = {}
    for m in METRICS:
        a, b = ([float(getattr(s, m)) for s in arm] for arm in (memory, plain))
        low, high = diff_interval(a, b, groups)
        out[m] = {
            "plain": round(mean(b), 3), "memory": round(mean(a), 3),
            "diff": round(mean(a) - mean(b), 3), "ci95": [round(low, 3), round(high, 3)],
        }
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="eval.run_memory_guides")
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--profile", choices=sorted(settings.profiles), default="gemma")
    args = parser.parse_args(argv)
    out = MEMORY / f"{args.split}_guides_{args.profile}.json"
    if args.split == "test" and out.exists():
        parser.error(f"test setine zaten bakıldı: {out}")
    settings.apply_profile(args.profile)
    if settings.llm.api_key_env is None:
        ensure_ollama(settings.llm.base_url, settings.ollama.ready_timeout_s)

    store = MemoryStore(MEMORY)
    store.records = read_jsonl("records.jsonl", MemoryRecord)
    by_id = {r.id: r for r in store.records}
    queries = [q for q in read_jsonl("queries.jsonl", MemoryQuery) if q.split == args.split]
    pairs = make_pairs(queries, store, RUNS / f"{args.split}_{args.profile}.jsonl")

    kept = [(q, p) for q, p in zip(queries, pairs) if p.plain and p.memory]
    failed = len(pairs) - len(kept)
    queries, pairs = [q for q, _ in kept], [p for _, p in kept]
    plain, memory = judge(queries, [p.plain for p in pairs]), judge(queries, [p.memory for p in pairs])
    past = [[by_id[i] for i in p.past] for p in pairs]
    groups = group_queries(queries)
    results = {
        "config": {
            "split": args.split, "model": settings.llm.model, "prompts": [PROMPT_VERSION, MEMORY_PROMPT_VERSION],
            "judge": settings.judge.model, "judge_prompt": JUDGE_PROMPT, "top_k": settings.memory.top_k,
            "min_score": settings.memory.min_score, "records": len(by_id), "seed": SEED, "resamples": RESAMPLES,
        },
        "tasks": len(pairs), "groups": len(groups), "failed": failed,
        "tasks_given_records": sum(bool(p.past) for p in pairs),
        "scores": summarize(plain, memory, groups),
        "fabricated": {"plain": from_records(plain, past), "memory": from_records(memory, past)},
    }
    out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
