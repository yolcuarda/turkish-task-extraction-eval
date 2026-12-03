import math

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


def rows_to_tasks(rows: list[dict]) -> list[Task]:
    kept = [r for r in rows if not blank(r.get("title"))]
    used: set[int] = set()
    ids: list[int | None] = []
    for r in kept:
        i = to_int(r.get("id"))
        if i is None or i < 1 or i in used:
            ids.append(None)
        else:
            used.add(i)
            ids.append(i)
    next_id = max(used, default=0) + 1
    tasks = []
    for r, i in zip(kept, ids):
        if i is None:
            i = next_id
            next_id += 1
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
