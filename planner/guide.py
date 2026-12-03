from datetime import date

from planner.llm import call_structured, load_prompt
from planner.schemas import Guide, RankedTask

PROMPT_VERSION = "guide_v1"


def generate_guide(task: RankedTask, today: date) -> Guide:
    deadline = task.deadline.isoformat() if task.deadline else "none"
    user = (
        f"title: {task.title}\n"
        f"source_text: {task.source_text}\n"
        f"deadline: {deadline}\n"
        f"effort: {task.effort}"
    )
    messages = [
        {"role": "system", "content": load_prompt(PROMPT_VERSION)},
        {"role": "user", "content": user},
    ]
    return call_structured(messages, Guide, purpose="guide", prompt_version=PROMPT_VERSION)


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
