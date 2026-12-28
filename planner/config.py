import tomllib
from pathlib import Path

from pydantic import BaseModel, Field, field_validator

from planner.schemas import Effort

ROOT = Path(__file__).resolve().parent.parent


class LLMConfig(BaseModel):
    base_url: str
    model: str
    temperature: float
    keep_alive: str
    max_retries: int
    request_timeout_s: float
    api_key_env: str | None = None


class OllamaConfig(BaseModel):
    ready_timeout_s: float
    ollama_bin: str | None = None


class ScoringConfig(BaseModel):
    w_urgency: float
    w_importance: float
    w_quick_win: float
    null_deadline_days: int
    effort_days: dict[Effort, float]

    @field_validator("effort_days")
    @classmethod
    def all_efforts_present(cls, v: dict[str, float]) -> dict[str, float]:
        if set(v) != {"S", "M", "L"}:
            raise ValueError(f"effort_days must define exactly S, M, L; got {sorted(v)}")
        return v


class LoggingConfig(BaseModel):
    path: Path


class MemoryConfig(BaseModel):
    path: Path
    top_k: int = Field(ge=1)
    min_score: float = Field(ge=-1, le=1)


class EvalConfig(BaseModel):
    embed_model: str
    match_threshold: float
    guide_top_k: int


class JudgeConfig(BaseModel):
    base_url: str
    model: str
    api_key_env: str
    fallback_model: str
    temperature: float


class ProfileConfig(BaseModel):
    base_url: str
    model: str
    api_key_env: str | None = None


class Settings(BaseModel):
    llm: LLMConfig
    ollama: OllamaConfig
    scoring: ScoringConfig
    logging: LoggingConfig
    memory: MemoryConfig
    eval: EvalConfig
    judge: JudgeConfig
    profiles: dict[str, ProfileConfig] = {}

    def apply_profile(self, name: str) -> None:
        if name not in self.profiles:
            raise KeyError(f"profil yok: {name}; tanımlı: {', '.join(sorted(self.profiles))}")
        p = self.profiles[name]
        self.llm.base_url, self.llm.model, self.llm.api_key_env = p.base_url, p.model, p.api_key_env


def load_settings(path: Path = ROOT / "config.toml") -> Settings:
    with path.open("rb") as f:
        s = Settings.model_validate(tomllib.load(f))
    s.logging.path = ROOT / s.logging.path
    s.memory.path = ROOT / s.memory.path
    return s


settings = load_settings()
