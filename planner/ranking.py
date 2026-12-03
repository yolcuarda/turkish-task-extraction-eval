import heapq
from collections import defaultdict
from datetime import date

from planner.config import ScoringConfig
from planner.schemas import RankedTask, Ranking, ResolvedTask

MONTHS = ["Oca", "Şub", "Mar", "Nis", "May", "Haz", "Tem", "Ağu", "Eyl", "Eki", "Kas", "Ara"]
IMPORTANCE_WORDS = {1: "düşük", 2: "orta", 3: "yüksek"}
QUICK = {"S": 1.0, "M": 0.5, "L": 0.0}


def label_of(rank: int) -> str:
    s = ""
    while rank:
        rank, r = divmod(rank - 1, 26)
        s = chr(65 + r) + s
    return s


def short_date(d: date) -> str:
    return f"{d.day} {MONTHS[d.month - 1]}"


def score_of(t: ResolvedTask, today: date, sc: ScoringConfig) -> float:
    days_left = (t.deadline - today).days if t.deadline is not None else sc.null_deadline_days
    slack = days_left - sc.effort_days[t.effort]
    urgency = 1.0 if slack <= 0 else 1 / (1 + slack)
    imp = (t.importance - 1) / 2
    quick = QUICK[t.effort] if t.deadline is None else 0.0
    return sc.w_urgency * urgency + sc.w_importance * imp + sc.w_quick_win * quick


def topo_order(ids: list[int], deps: dict[int, set[int]]) -> list[int]:
    indeg = {i: len(deps[i]) for i in ids}
    dependents = defaultdict(list)
    for t in ids:
        for d in deps[t]:
            dependents[d].append(t)
    stack = [i for i in ids if indeg[i] == 0]
    out = []
    while stack:
        n = stack.pop()
        out.append(n)
        for m in dependents[n]:
            indeg[m] -= 1
            if indeg[m] == 0:
                stack.append(m)
    return out


def reaches(src: int, dst: int, deps: dict[int, set[int]]) -> bool:
    seen, stack = {src}, [src]
    while stack:
        n = stack.pop()
        if n == dst:
            return True
        for m in deps[n] - seen:
            seen.add(m)
            stack.append(m)
    return False


def break_cycles(ids: list[int], deps: dict[int, set[int]], score: dict[int, float]) -> list[tuple[int, int]]:
    dropped = []
    while True:
        done = set(topo_order(ids, deps))
        if len(done) == len(ids):
            return dropped
        rest = {i for i in ids if i not in done}
        edges = [(t, d) for t in rest for d in deps[t] if d in rest and reaches(d, t, deps)]
        t, d = min(edges, key=lambda e: (score[e[0]], -e[0], -e[1]))
        deps[t].discard(d)
        dropped.append((t, d))


def deadline_text(t: ResolvedTask, today: date, overdue: bool) -> str:
    if t.deadline is None:
        if t.deadline_status == "unresolved":
            return f"Deadline çözülemedi: '{t.deadline_text}'"
        return "Deadline yok"
    if overdue:
        return f"Gecikmiş: {short_date(t.deadline)}"
    days = (t.deadline - today).days
    if days == 0:
        return "Deadline bugün"
    return f"Deadline {short_date(t.deadline)} ({days} gün)"


def rank_tasks(tasks: list[ResolvedTask], today: date, scoring: ScoringConfig) -> Ranking:
    by_id = {t.id: t for t in tasks}
    ids = sorted(by_id)
    deps = {i: {d for d in by_id[i].depends_on if d in by_id and d != i} for i in ids}
    score = {i: score_of(by_id[i], today, scoring) for i in ids}
    overdue = {i: by_id[i].deadline is not None and by_id[i].deadline < today for i in ids}

    dropped = break_cycles(ids, deps, score)

    dependents = defaultdict(list)
    for t in ids:
        for d in deps[t]:
            dependents[d].append(t)

    eff = dict(score)
    source: dict[int, int] = {}
    for n in reversed(topo_order(ids, deps)):
        for m in sorted(dependents[n]):
            if eff[m] > eff[n]:
                eff[n] = eff[m]
                source[n] = m

    def key(i: int) -> tuple:
        return (-eff[i], not overdue[i], by_id[i].deadline or date.max, i)

    indeg = {i: len(deps[i]) for i in ids}
    heap = [(key(i), i) for i in ids if indeg[i] == 0]
    heapq.heapify(heap)
    order = []
    while heap:
        _, n = heapq.heappop(heap)
        order.append(n)
        for m in dependents[n]:
            indeg[m] -= 1
            if indeg[m] == 0:
                heapq.heappush(heap, (key(m), m))

    rank = {i: r for r, i in enumerate(order, 1)}
    label = {i: label_of(r) for i, r in rank.items()}

    ranked = []
    for i in order:
        t = by_id[i]
        parts = [
            deadline_text(t, today, overdue[i]),
            f"önem {IMPORTANCE_WORDS[t.importance]}",
            f"efor {t.effort}",
        ]
        if deps[i]:
            parts.append("önce " + ", ".join(label[d] for d in sorted(deps[i], key=rank.get)) + " bitmeli")
        if i in source:
            parts.append(f"{label[source[i]]} buna bağlı")
        ranked.append(
            RankedTask(
                **t.model_dump(),
                rank=rank[i],
                label=label[i],
                score=score[i],
                effective_score=eff[i],
                overdue=overdue[i],
                reason=" · ".join(parts),
            )
        )
    return Ranking(tasks=ranked, dropped_edges=dropped)
