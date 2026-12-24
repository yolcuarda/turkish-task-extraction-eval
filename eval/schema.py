from datetime import date
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from planner.schemas import Effort, Extraction, Guide, Task

Score3 = Literal[1, 2, 3]


class GoldTask(Task):
    deadline: date | None


class GoldenDump(BaseModel):
    id: str
    today: date
    dump: str = Field(min_length=1)
    tasks: list[GoldTask] = Field(min_length=1)
    order: list[list[int]]

    @model_validator(mode="after")
    def check(self) -> "GoldenDump":
        Extraction(tasks=self.tasks)
        flat = [i for group in self.order for i in group]
        ids = sorted(t.id for t in self.tasks)
        if any(not g for g in self.order) or sorted(flat) != ids:
            raise ValueError(f"order must list every task id exactly once in non-empty groups; got {self.order}")
        pos = {i: n for n, group in enumerate(self.order) for i in group}
        for t in self.tasks:
            for d in t.depends_on:
                if pos[d] >= pos[t.id]:
                    raise ValueError(f"order violates dependency {t.id} -> {d}")
        return self


class GuideRecord(BaseModel):
    dump_id: str
    task_id: int
    title: str
    source_text: str
    deadline: date | None
    effort: Effort
    guide: Guide


class GuideScore(BaseModel):
    first_step_concrete: Score3
    coherence: Score3
    relevance: Score3
    fabricated_items: list[str] = []
    fabrication: bool

    @model_validator(mode="after")
    def consistent(self) -> "GuideScore":
        if self.fabrication != bool(self.fabricated_items):
            raise ValueError("fabrication must be true exactly when fabricated_items is not empty")
        return self


class JudgeRecord(BaseModel):
    dump_id: str
    task_id: int
    model: str
    score: GuideScore


class MemoryQuery(BaseModel):
    id: int = Field(ge=1)
    split: Literal["dev", "test"]
    title: str = Field(min_length=1)
    source_text: str
    deadline: date | None
    effort: Effort
    relevant: list[int]
