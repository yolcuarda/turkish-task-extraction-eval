import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

import openai
from pydantic import ValidationError

from eval.schema import GuideRecord, GuideScore, JudgeRecord
from planner.config import ROOT, settings
from planner.llm import load_prompt
from planner.schemas import Guide

PROMPT_VERSION = "judge_v1"
CACHE_PATH = ROOT / "eval" / "cache" / "judge.jsonl"
BACKOFF_S = (2, 4, 8, 16, 32)
FILLERS = ("elbette", "tabii ki", "umarım yardımcı olur", "başarılar")
THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
TRANSIENT = (openai.RateLimitError, openai.InternalServerError, openai.APITimeoutError, openai.APIConnectionError)


def is_remote(model: str) -> bool:
    return model == settings.judge.model or model.startswith("gemini")


class JudgeError(Exception):
    pass


def get_client(model: str) -> openai.OpenAI:
    if is_remote(model):
        key = os.environ.get(settings.judge.api_key_env)
        if not key:
            raise JudgeError(
                f"{settings.judge.api_key_env} ortam değişkeni tanımlı değil. "
                f"Anahtarı ayarla veya --judge {settings.judge.fallback_model} ile yerel modeli kullan."
            )
        return openai.OpenAI(
            base_url=settings.judge.base_url,
            api_key=key.strip(),
            timeout=settings.llm.request_timeout_s,
            max_retries=0,
        )
    return openai.OpenAI(
        base_url=settings.llm.base_url,
        api_key="ollama",
        timeout=settings.llm.request_timeout_s * 5,
        max_retries=0,
    )


def build_messages(record: GuideRecord) -> list[dict]:
    payload = {
        "task": {
            "title": record.title,
            "source_text": record.source_text,
            "deadline": record.deadline.isoformat() if record.deadline else "none",
            "effort": record.effort,
        },
        "guide": record.guide.model_dump(),
    }
    return [
        {"role": "system", "content": load_prompt(PROMPT_VERSION)},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]


def cache_key(model: str, messages: list[dict]) -> str:
    blob = model + PROMPT_VERSION + json.dumps(messages, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def load_cache() -> dict[str, GuideScore]:
    if not CACHE_PATH.exists():
        return {}
    cache = {}
    for line in CACHE_PATH.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            cache[row["key"]] = GuideScore.model_validate(row["score"])
    return cache


def append_cache(key: str, score: GuideScore) -> None:
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with CACHE_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"key": key, "score": score.model_dump()}, ensure_ascii=False) + "\n")


def _create(client: openai.OpenAI, model: str, messages: list[dict]):
    kwargs = {}
    if not is_remote(model):
        kwargs["extra_body"] = {"keep_alive": settings.llm.keep_alive}
    for delay in (*BACKOFF_S, None):
        try:
            return client.chat.completions.create(
                model=model,
                temperature=settings.judge.temperature,
                messages=messages,
                response_format={
                    "type": "json_schema",
                    "json_schema": {"name": "GuideScore", "schema": GuideScore.model_json_schema()},
                },
                **kwargs,
            )
        except TRANSIENT as exc:
            if delay is None:
                raise JudgeError(f"geçici hata ({type(exc).__name__}), tekrar denemeler tükendi: {exc}") from exc
            time.sleep(delay)
        except openai.OpenAIError as exc:
            raise JudgeError(f"judge isteği başarısız ({type(exc).__name__}): {exc}") from exc


def judge_one(client: openai.OpenAI, model: str, messages: list[dict]) -> GuideScore:
    msgs = list(messages)
    errors = raw = ""
    for attempt in range(2):
        resp = _create(client, model, msgs)
        raw = THINK_RE.sub("", resp.choices[0].message.content or "").strip()
        try:
            return GuideScore.model_validate_json(raw)
        except ValidationError as exc:
            errors = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()[:5])
            msgs = msgs + [
                {"role": "assistant", "content": raw},
                {"role": "user", "content": f"Your previous output was invalid: {errors}. Return only valid JSON for the schema."},
            ]
    raise JudgeError(f"judge çıktısı doğrulanamadı: {errors}; raw={raw[:200]}")


def score_guides(records: list[GuideRecord], model: str | None = None) -> list[GuideScore]:
    model = model or settings.judge.model
    cache = load_cache()
    client = None
    scores = []
    for record in records:
        messages = build_messages(record)
        key = cache_key(model, messages)
        if key not in cache:
            client = client or get_client(model)
            cache[key] = judge_one(client, model, messages)
            append_cache(key, cache[key])
        scores.append(cache[key])
    return scores


def _norm(text: str) -> str:
    return " ".join(text.casefold().split()).strip(" .!?:;,")


def rule_checks(guide: Guide) -> dict[str, bool]:
    text = " ".join([guide.first_step, *guide.steps]).casefold()
    return {
        "step_count_ok": 3 <= len(guide.steps) <= 7,
        "has_filler": any(f in text for f in FILLERS),
        "first_step_duplicate": _norm(guide.first_step) == _norm(guide.steps[0]) if guide.steps else False,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="eval.judge")
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--judge", default=None)
    args = parser.parse_args(argv)
    model = args.judge or settings.judge.model
    guides_path = args.run_dir / "guides.jsonl"
    if not guides_path.exists():
        print(f"{guides_path} bulunamadı.", file=sys.stderr)
        return 1
    records = [GuideRecord.model_validate_json(line) for line in guides_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    try:
        scores = score_guides(records, model)
    except JudgeError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    with (args.run_dir / "judge.jsonl").open("w", encoding="utf-8") as f:
        for r, s in zip(records, scores):
            f.write(JudgeRecord(dump_id=r.dump_id, task_id=r.task_id, model=model, score=s).model_dump_json() + "\n")
    print(f"{len(scores)} rehber skorlandı -> {args.run_dir / 'judge.jsonl'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
