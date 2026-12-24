from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Importance = Literal[1, 2, 3]
Effort = Literal["S", "M", "L"]
DeadlineStatus = Literal["none", "resolved", "unresolved"]


class Task(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    id: int = Field(ge=1)
    title: str = Field(min_length=1)
    deadline_text: str | None
    importance: Importance
    effort: Effort
    depends_on: list[int] = []
    source_text: str

    @field_validator("deadline_text")
    @classmethod
    def blank_deadline_to_none(cls, v: str | None) -> str | None:
        return None if v is None or v.lower() in {"", "null", "none"} else v


class Extraction(BaseModel):
    tasks: list[Task]

    @model_validator(mode="after")
    def check_references(self) -> "Extraction":
        ids = [t.id for t in self.tasks]
        if len(ids) != len(set(ids)):
            raise ValueError(f"task ids must be unique, got {ids}")
        known = set(ids)
        for t in self.tasks:
            if t.id in t.depends_on:
                raise ValueError(f"task {t.id} depends on itself")
            unknown = set(t.depends_on) - known
            if unknown:
                raise ValueError(f"task {t.id} depends on unknown ids {sorted(unknown)}")
        return self


class ResolvedTask(Task):
    deadline: date | None
    deadline_status: DeadlineStatus


class RankedTask(ResolvedTask):
    rank: int = Field(ge=1)
    label: str
    score: float
    effective_score: float
    overdue: bool
    reason: str


class Ranking(BaseModel):
    tasks: list[RankedTask]
    dropped_edges: list[tuple[int, int]] = []


class Guide(BaseModel):
    first_step: str = Field(min_length=1)
    steps: list[str] = Field(min_length=3, max_length=7)
    missing_info: list[str] = []


class MemoryRecord(BaseModel):
    id: int = Field(ge=1)
    title: str = Field(min_length=1)
    how_started: str = Field(min_length=1)
    helpful: bool
