from datetime import date

from planner.llm import call_structured, load_prompt
from planner.schemas import Guide, MemoryRecord, RankedTask

PROMPT_VERSION = "guide_v1"
MEMORY_PROMPT_VERSION = "guide_v2"


def past_block(past: list[MemoryRecord]) -> str:
    items = [
        f"- title: {r.title}\n  how_started: {r.how_started}\n  helped: {'yes' if r.helpful else 'no'}" for r in past
    ]
    return "\n".join(["past_tasks:", *items])


def generate_guide(task: RankedTask, today: date, past: list[MemoryRecord] | None = None) -> Guide:
    version = MEMORY_PROMPT_VERSION if past else PROMPT_VERSION
    deadline = task.deadline.isoformat() if task.deadline else "none"
    user = (
        f"title: {task.title}\n"
        f"source_text: {task.source_text}\n"
        f"deadline: {deadline}\n"
        f"effort: {task.effort}"
    )
    if past:
        user += "\n" + past_block(past)
    messages = [
        {"role": "system", "content": load_prompt(version)},
        {"role": "user", "content": user},
    ]
    return call_structured(messages, Guide, purpose="guide", prompt_version=version)


if __name__ == "__main__":
    today = date(2026, 12, 3)
    sample = RankedTask(
        id=1,
        title="Staj başvurusunu bitir",
        deadline_text="Cumaya kadar",
        importance=3,
        effort="M",
        depends_on=[],
        source_text="Cumaya kadar staj başvurusunu bitirmeliyim.",
        deadline=date(2026, 12, 4),
        deadline_status="resolved",
        rank=1,
        label="now",
        score=0.9,
        effective_score=0.9,
        overdue=False,
        reason="yakın deadline",
    )
    print(generate_guide(sample, today).model_dump_json(indent=2))
