import math
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date

import numpy as np

from eval.schema import GoldenDump, GoldTask
from planner.config import ScoringConfig, settings
from planner.dates import resolve_deadline, resolve_tasks
from planner.ranking import rank_tasks
from planner.schemas import Ranking, ResolvedTask, Task

Embedder = Callable[[list[str]], np.ndarray]

_model = None


def real_embedder(titles: list[str]) -> np.ndarray:
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer

        _model = SentenceTransformer(settings.eval.embed_model, device="cpu")
    vecs = _model.encode(["query: " + t for t in titles], normalize_embeddings=True, convert_to_numpy=True)
    return np.asarray(vecs, dtype=np.float64)


@dataclass
class Matching:
    pairs: list[tuple[int, int]]
    sim: np.ndarray


def match_titles(pred: list[str], gold: list[str], embed: Embedder, threshold: float) -> Matching:
    if not pred or not gold:
        return Matching([], np.zeros((len(pred), len(gold))))
    sim = embed(pred) @ embed(gold).T
    order = np.argsort(-sim, axis=None, kind="stable")
    used_p: set[int] = set()
    used_g: set[int] = set()
    pairs: list[tuple[int, int]] = []
    for flat in order:
        p, g = divmod(int(flat), len(gold))
        if not sim[p, g] >= threshold:
            break
        if p in used_p or g in used_g:
            continue
        used_p.add(p)
        used_g.add(g)
        pairs.append((p, g))
    return Matching(pairs, sim)


def coverage_split_rates(m: Matching, n_pred: int, n_gold: int) -> dict[str, float | int]:
    matched_p = {p for p, _ in m.pairs}
    matched_g = {g for _, g in m.pairs}
    over = spurious = 0
    for p in range(n_pred):
        if p in matched_p:
            continue
        if n_gold and int(np.argmax(m.sim[p])) in matched_g:
            over += 1
        else:
            spurious += 1
    return {
        "matched": len(m.pairs),
        "n_gold": n_gold,
        "n_pred": n_pred,
        "oversplit_n": over,
        "spurious_n": spurious,
    }


def deadline_text_correct(pred: list[Task], gold: list[GoldTask], pairs: list[tuple[int, int]]) -> int:
    def norm(s: str | None) -> str | None:
        return None if s is None else s.strip().replace("İ", "i").replace("I", "ı").casefold()

    return sum(norm(pred[p].deadline_text) == norm(gold[g].deadline_text) for p, g in pairs)


def date_isolated(gold: list[GoldTask], today: date) -> tuple[int, int]:
    rows = [t for t in gold if t.deadline_text is not None]
    return sum(resolve_deadline(t.deadline_text, today) == t.deadline for t in rows), len(rows)


def date_end_to_end(pred: list[Task], gold: list[GoldTask], pairs: list[tuple[int, int]], today: date, dated_only: bool = False) -> tuple[int, int]:
    if dated_only:
        pairs = [(p, g) for p, g in pairs if gold[g].deadline is not None]
    ok = sum(resolve_deadline(pred[p].deadline_text, today) == gold[g].deadline for p, g in pairs)
    return ok, len(pairs)


def gold_as_resolved(gold: list[GoldTask]) -> list[ResolvedTask]:
    out = []
    for t in gold:
        if t.deadline_text is None:
            status = "none"
        elif t.deadline is not None:
            status = "resolved"
        else:
            status = "unresolved"
        base = t.model_dump(exclude={"deadline"})
        out.append(ResolvedTask(**base, deadline=t.deadline, deadline_status=status))
    return out


def gold_rank(order: list[list[int]]) -> dict[int, int]:
    return {i: n for n, group in enumerate(order) for i in group}


def kendall_tau_b(x: list[float], y: list[float]) -> float | None:
    n = len(x)
    if n < 2:
        return None
    conc_minus_disc = 0
    tied_x = tied_y = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = x[i] - x[j]
            dy = y[i] - y[j]
            if dx == 0:
                tied_x += 1
            if dy == 0:
                tied_y += 1
            if dx != 0 and dy != 0:
                conc_minus_disc += 1 if (dx > 0) == (dy > 0) else -1
    n0 = n * (n - 1) // 2
    denom = math.sqrt((n0 - tied_x) * (n0 - tied_y))
    if denom == 0:
        return None
    return conc_minus_disc / denom


def tau_gold_fields(g: GoldenDump, scoring: ScoringConfig) -> float | None:
    ranking = rank_tasks(gold_as_resolved(g.tasks), g.today, scoring)
    pred_rank = {t.id: t.rank for t in ranking.tasks}
    gr = gold_rank(g.order)
    ids = sorted(gr)
    return kendall_tau_b([pred_rank[i] for i in ids], [gr[i] for i in ids])


def rank_pred(pred: list[Task], today: date, scoring: ScoringConfig) -> Ranking:
    return rank_tasks(resolve_tasks(pred, today), today, scoring)


def tau_extract_fields(ranking: Ranking, pred: list[Task], g: GoldenDump, pairs: list[tuple[int, int]]) -> float | None:
    pred_rank = {t.id: t.rank for t in ranking.tasks}
    gr = gold_rank(g.order)
    xs = [pred_rank[pred[p].id] for p, _ in pairs]
    ys = [gr[g.tasks[q].id] for _, q in pairs]
    return kendall_tau_b(xs, ys)


def dependency_violations(ranking: Ranking, pred: list[Task], g: GoldenDump, pairs: list[tuple[int, int]]) -> int:
    pred_rank = {t.id: t.rank for t in ranking.tasks}
    gold_to_rank = {g.tasks[q].id: pred_rank[pred[p].id] for p, q in pairs}
    bad = 0
    for t in g.tasks:
        for d in t.depends_on:
            if t.id in gold_to_rank and d in gold_to_rank and gold_to_rank[d] > gold_to_rank[t.id]:
                bad += 1
    return bad


def evaluable_edges(g: GoldenDump, pairs: list[tuple[int, int]]) -> int:
    matched = {g.tasks[q].id for _, q in pairs}
    return sum(t.id in matched and d in matched for t in g.tasks for d in t.depends_on)


def evaluate_dump(g: GoldenDump, pred: list[Task], embed: Embedder, scoring: ScoringConfig, threshold: float) -> tuple[dict, Ranking]:
    m = match_titles([t.title for t in pred], [t.title for t in g.tasks], embed, threshold)
    ranking = rank_pred(pred, g.today, scoring)
    res = coverage_split_rates(m, len(pred), len(g.tasks))
    res["deadline_text_ok"] = deadline_text_correct(pred, g.tasks, m.pairs)
    res["date_iso_ok"], res["date_iso_n"] = date_isolated(g.tasks, g.today)
    res["date_e2e_ok"], res["date_e2e_n"] = date_end_to_end(pred, g.tasks, m.pairs, g.today)
    res["date_e2e_dated_ok"], res["date_e2e_dated_n"] = date_end_to_end(pred, g.tasks, m.pairs, g.today, dated_only=True)
    res["tau_gold"] = tau_gold_fields(g, scoring)
    res["tau_extract"] = tau_extract_fields(ranking, pred, g, m.pairs)
    res["violations"] = dependency_violations(ranking, pred, g, m.pairs)
    res["dep_edges"] = evaluable_edges(g, m.pairs)
    res["pairs"] = [(pred[p].title, g.tasks[q].title, float(m.sim[p, q])) for p, q in m.pairs]
    return res, ranking


def _ratio(num: float, den: float) -> float | None:
    return num / den if den else None


def _mean(xs: list[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def aggregate(rows: list[dict]) -> dict:
    def total(key: str) -> int:
        return sum(r[key] for r in rows)

    taus_g = [r["tau_gold"] for r in rows if r["tau_gold"] is not None]
    taus_e = [r["tau_extract"] for r in rows if r["tau_extract"] is not None]
    return {
        "dumps": len(rows),
        "coverage": _ratio(total("matched"), total("n_gold")),
        "oversplit": _ratio(total("oversplit_n"), total("n_pred")),
        "spurious": _ratio(total("spurious_n"), total("n_pred")),
        "deadline_text_acc": _ratio(total("deadline_text_ok"), total("matched")),
        "date_isolated_acc": _ratio(total("date_iso_ok"), total("date_iso_n")),
        "date_e2e_acc": _ratio(total("date_e2e_ok"), total("date_e2e_n")),
        "date_e2e_dated_acc": _ratio(total("date_e2e_dated_ok"), total("date_e2e_dated_n")),
        "schema_first_try": _ratio(sum(r["first_try"] for r in rows), len(rows)),
        "schema_final": _ratio(sum(r["final_ok"] for r in rows), len(rows)),
        "tau_gold_mean": _mean(taus_g),
        "tau_gold_undefined": len(rows) - len(taus_g),
        "tau_extract_mean": _mean(taus_e),
        "tau_extract_undefined": len(rows) - len(taus_e),
        "violations": total("violations"),
        "dep_edges": total("dep_edges"),
    }
