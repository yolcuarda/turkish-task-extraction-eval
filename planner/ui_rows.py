import math
from datetime import date

from planner.dates import resolve_deadline
from planner.schemas import Task


def blank(value) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return str(value).strip() == ""


def parse_ids(text) -> list[int]:
    if blank(text):
        return []
    out = []
    for token in str(text).replace(";", ",").split(","):
        token = token.strip()
        if token.isdigit() and int(token) >= 1 and int(token) not in out:
            out.append(int(token))
    return out


def to_int(value) -> int | None:
    if blank(value):
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def last_id(rows: list[dict]) -> int:
    taken = [to_int(r.get("id")) or 0 for r in rows]
    referenced = [d for r in rows for d in parse_ids(r.get("depends_on"))]
    return max(taken + referenced, default=0)


def assign_ids(rows: list[dict]) -> tuple[list[dict], bool]:
    taken = [to_int(r.get("id")) or 0 for r in rows]
    next_id = last_id(rows) + 1
    used: set[int] = set()
    out = []
    changed = False
    for r, i in zip(rows, taken):
        if (i < 1 or i in used) and not blank(r.get("title")):
            r = {**r, "id": next_id}
            i = next_id
            next_id += 1
            changed = True
        used.add(i)
        out.append(r)
    return out, changed


def remove_task(rows: list[dict], task_id: int) -> list[dict]:
    return [
        {**r, "depends_on": ", ".join(str(d) for d in parse_ids(r.get("depends_on")) if d != task_id)}
        for r in rows
        if to_int(r.get("id")) != task_id
    ]


def missing_refs(tasks: list[Task]) -> list[tuple[str, int]]:
    ids = {t.id for t in tasks}
    return [(t.title, d) for t in tasks for d in t.depends_on if d not in ids]


def missing_dates(tasks: list[Task], today: date) -> list[tuple[str, str]]:
    return [(t.title, t.source_text) for t in tasks if not t.deadline_text and resolve_deadline(t.source_text, today)]


def rows_to_tasks(rows: list[dict]) -> list[Task]:
    tasks = []
    for r in assign_ids(rows)[0]:
        if blank(r.get("title")):
            continue
        i = int(r["id"])
        importance = to_int(r.get("importance"))
        effort = r.get("effort")
        deadline = r.get("deadline_text")
        source = r.get("source_text")
        tasks.append(
            Task(
                id=i,
                title=str(r["title"]).strip(),
                deadline_text=None if blank(deadline) else str(deadline).strip(),
                importance=importance if importance in (1, 2, 3) else 2,
                effort=effort if effort in ("S", "M", "L") else "M",
                depends_on=[d for d in parse_ids(r.get("depends_on")) if d != i],
                source_text="" if blank(source) else str(source),
            )
        )
    return tasks


def tasks_to_rows(tasks: list[Task]) -> list[dict]:
    return [
        {
            "id": t.id,
            "title": t.title,
            "deadline_text": t.deadline_text or "",
            "importance": t.importance,
            "effort": t.effort,
            "depends_on": ", ".join(map(str, t.depends_on)),
            "source_text": t.source_text,
        }
        for t in tasks
    ]


def append_tasks(rows: list[dict], tasks: list[Task]) -> list[dict]:
    rows = assign_ids(rows)[0]
    shift = last_id(rows)
    return rows + tasks_to_rows(
        [t.model_copy(update={"id": t.id + shift, "depends_on": [d + shift for d in t.depends_on]}) for t in tasks]
    )
