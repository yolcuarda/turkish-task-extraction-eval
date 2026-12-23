import json
import os
import time
from datetime import datetime, timezone
from typing import TypeVar

import openai
from pydantic import BaseModel, ValidationError

from planner.config import ROOT, settings

T = TypeVar("T", bound=BaseModel)
BACKOFF_S = (2, 4, 8, 16, 32)
MAX_BACKOFF_S = 120
TRANSIENT = (openai.RateLimitError, openai.InternalServerError, openai.APITimeoutError, openai.APIConnectionError)


class LLMError(Exception):
    pass


class LLMOutputError(LLMError):
    def __init__(self, raw: str, errors: str):
        super().__init__(f"model output failed validation: {errors}")
        self.raw = raw
        self.errors = errors


class LLMTooLongError(LLMOutputError):
    def __str__(self) -> str:
        return "Metin çok uzun: model hepsini işleyemedi. Metni parçalara bölüp tekrar dene."


def get_client() -> openai.OpenAI:
    key = "ollama"
    if settings.llm.api_key_env:
        key = os.environ.get(settings.llm.api_key_env, "").strip()
        if not key:
            raise LLMError(f"{settings.llm.api_key_env} ortam değişkeni tanımlı değil.")
    return openai.OpenAI(
        base_url=settings.llm.base_url,
        api_key=key,
        timeout=settings.llm.request_timeout_s,
        max_retries=0,
    )


def load_prompt(version: str) -> str:
    return (ROOT / "prompts" / f"{version}.md").read_text(encoding="utf-8").strip()


def _short_error(exc: Exception) -> str:
    if isinstance(exc, ValidationError):
        parts = [f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()[:5]]
        return "; ".join(parts)
    return str(exc)[:300]


def _log(purpose: str, prompt_version: str, usage: list[int], start: float, counter: dict, error: str | None) -> None:
    record = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "purpose": purpose,
        "model": settings.llm.model,
        "prompt_version": prompt_version,
        "prompt_tokens": usage[0],
        "completion_tokens": usage[1],
        "latency_ms": round((time.perf_counter() - start) * 1000),
        "retries": counter["retries"],
        "backoff_ms": counter["backoff_ms"],
        "ok": error is None,
        "error": error,
    }
    path = settings.logging.path
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _retry_after(exc: Exception) -> float:
    if not isinstance(exc, openai.RateLimitError):
        return 0
    try:
        return float(exc.response.headers.get("retry-after", 0))
    except ValueError:
        return 0


def _create(client: openai.OpenAI, msgs: list[dict], schema: type[BaseModel], counter: dict):
    delays = BACKOFF_S if settings.llm.api_key_env else ()
    for delay in (*delays, None):
        try:
            return client.chat.completions.create(
                model=settings.llm.model,
                temperature=settings.llm.temperature,
                messages=msgs,
                response_format={
                    "type": "json_schema",
                    "json_schema": {"name": schema.__name__, "schema": schema.model_json_schema()},
                },
                extra_body=None if settings.llm.api_key_env else {"keep_alive": settings.llm.keep_alive},
            )
        except TRANSIENT as exc:
            if delay is None:
                raise LLMError(f"LLM request failed after retries ({type(exc).__name__}): {exc}") from exc
            wait = min(max(delay, _retry_after(exc)), MAX_BACKOFF_S)
            time.sleep(wait)
            counter["backoff_ms"] += round(wait * 1000)
        except openai.OpenAIError as exc:
            if isinstance(exc, openai.BadRequestError) and ("context length" in str(exc) or "context_length" in str(exc)):
                raise LLMTooLongError("", str(exc)) from exc
            raise LLMError(f"LLM request failed ({type(exc).__name__}): {exc}") from exc


def _attempt_loop(msgs: list[dict], schema: type[T], usage: list[int], counter: dict) -> T:
    client = get_client()
    attempts = settings.llm.max_retries + 1
    raw = errors = ""
    previous_prompt = 0
    for attempt in range(attempts):
        resp = _create(client, msgs, schema, counter)
        prompt_tokens = 0
        if resp.usage is not None:
            prompt_tokens = resp.usage.prompt_tokens or 0
            usage[0] += prompt_tokens
            usage[1] += resp.usage.completion_tokens or 0
        raw = resp.choices[0].message.content or ""
        if resp.choices[0].finish_reason == "length":
            raise LLMTooLongError(raw, "response hit the context limit")
        if prompt_tokens < previous_prompt:
            raise LLMTooLongError(raw, f"server dropped messages: prompt {previous_prompt} -> {prompt_tokens} tokens")
        previous_prompt = prompt_tokens
        try:
            return schema.model_validate_json(raw)
        except ValueError as exc:
            errors = _short_error(exc)
            if attempt < attempts - 1:
                counter["retries"] += 1
                msgs = msgs + [
                    {"role": "assistant", "content": raw},
                    {
                        "role": "user",
                        "content": f"Your previous output was invalid: {errors}. Return only valid JSON for the schema.",
                    },
                ]
    raise LLMOutputError(raw, errors)


def call_structured(messages: list[dict], schema: type[T], *, purpose: str, prompt_version: str) -> T:
    usage = [0, 0]
    counter = {"retries": 0, "backoff_ms": 0}
    start = time.perf_counter()
    try:
        result = _attempt_loop(list(messages), schema, usage, counter)
    except LLMError as exc:
        _log(purpose, prompt_version, usage, start, counter, str(exc))
        raise
    _log(purpose, prompt_version, usage, start, counter, None)
    return result
