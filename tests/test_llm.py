import json
from types import SimpleNamespace

import httpx
import openai
import pytest

from planner import llm
from planner.llm import LLMError, LLMOutputError, LLMTooLongError, call_structured
from planner.schemas import Extraction

VALID = {
    "tasks": [
        {
            "id": 1,
            "title": "Rapor",
            "deadline_text": None,
            "importance": 2,
            "effort": "S",
            "depends_on": [],
            "source_text": "rapor",
        }
    ]
}
BAD_REF = {"tasks": [{**VALID["tasks"][0], "depends_on": [9]}]}
MESSAGES = [{"role": "user", "content": "x"}]


class FakeClient:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.calls += 1
        out = self.outputs.pop(0)
        if isinstance(out, Exception):
            raise out
        return out if isinstance(out, SimpleNamespace) else reply(out)


def reply(content, finish="stop", prompt=10):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content), finish_reason=finish)],
        usage=SimpleNamespace(prompt_tokens=prompt, completion_tokens=5),
    )


@pytest.fixture
def setup(monkeypatch, tmp_path):
    log = tmp_path / "sub" / "calls.jsonl"
    monkeypatch.setattr(llm.settings.logging, "path", log)

    def install(outputs):
        client = FakeClient(outputs)
        monkeypatch.setattr(llm, "get_client", lambda: client)
        return client

    return install, log


def read_log(path):
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    return [json.loads(line) for line in lines]


def test_invalid_json_then_valid(setup):
    install, log = setup
    client = install(["not json", json.dumps(VALID)])
    result = call_structured(MESSAGES, Extraction, purpose="t", prompt_version="v")
    assert result.tasks[0].id == 1
    assert client.calls == 2
    rec = read_log(log)
    assert len(rec) == 1
    assert rec[0]["retries"] == 1 and rec[0]["ok"] is True
    assert rec[0]["prompt_tokens"] == 20 and rec[0]["completion_tokens"] == 10


def test_unknown_dependency_triggers_retry(setup):
    install, log = setup
    client = install([json.dumps(BAD_REF), json.dumps(VALID)])
    result = call_structured(MESSAGES, Extraction, purpose="t", prompt_version="v")
    assert result.tasks[0].depends_on == []
    assert client.calls == 2
    assert read_log(log)[0]["retries"] == 1


def test_three_invalid_outputs_raise(setup):
    install, log = setup
    install(["bad1", "bad2", "bad3"])
    with pytest.raises(LLMOutputError) as info:
        call_structured(MESSAGES, Extraction, purpose="t", prompt_version="v")
    assert info.value.raw == "bad3"
    assert info.value.errors
    rec = read_log(log)
    assert len(rec) == 1 and rec[0]["ok"] is False and rec[0]["retries"] == 2


def test_transport_error_raises_llm_error(setup):
    install, log = setup
    request = httpx.Request("POST", "http://localhost:11434/v1/chat/completions")
    install([openai.APIConnectionError(request=request)])
    with pytest.raises(LLMError):
        call_structured(MESSAGES, Extraction, purpose="t", prompt_version="v")
    assert read_log(log)[0]["ok"] is False


@pytest.mark.parametrize("header,expected_ms", [("7", 7000), ("500", 120000), ("soon", 2000)])
def test_retry_after_header_sets_backoff(setup, monkeypatch, header, expected_ms):
    install, log = setup
    monkeypatch.setattr(llm.settings.llm, "api_key_env", "X")
    slept = []
    monkeypatch.setattr(llm.time, "sleep", slept.append)
    response = httpx.Response(429, headers={"retry-after": header}, request=httpx.Request("POST", "https://api.example/v1/chat/completions"))
    install([openai.RateLimitError("slow down", response=response, body=None), json.dumps(VALID)])
    call_structured(MESSAGES, Extraction, purpose="t", prompt_version="v")
    assert slept == [expected_ms / 1000] and read_log(log)[0]["backoff_ms"] == expected_ms


def test_remote_rate_limit_is_retried(setup, monkeypatch):
    install, log = setup
    monkeypatch.setattr(llm.settings.llm, "api_key_env", "X")
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    response = httpx.Response(429, request=httpx.Request("POST", "https://api.example/v1/chat/completions"))
    client = install([openai.RateLimitError("slow down", response=response, body=None), json.dumps(VALID)])
    assert call_structured(MESSAGES, Extraction, purpose="t", prompt_version="v").tasks[0].id == 1
    assert client.calls == 2 and read_log(log)[0]["retries"] == 0 and read_log(log)[0]["backoff_ms"] == 2000


@pytest.mark.parametrize(
    "outputs,calls",
    [
        ([reply('{"tasks": [', finish="length")], 1),
        ([reply(json.dumps(VALID), finish="length")], 1),
        ([reply("not json", prompt=3000), reply(json.dumps(VALID), prompt=1900)], 2),
    ],
)
def test_truncated_context_raises_instead_of_returning(setup, outputs, calls):
    install, log = setup
    client = install(outputs)
    with pytest.raises(LLMTooLongError, match="Metin çok uzun"):
        call_structured(MESSAGES, Extraction, purpose="t", prompt_version="v")
    assert client.calls == calls
    assert read_log(log)[0]["ok"] is False


@pytest.mark.parametrize(
    "message,expected",
    [("the prompt is longer than the context length", LLMTooLongError), ("bad schema", LLMError)],
)
def test_context_length_400_becomes_too_long(setup, message, expected):
    install, _ = setup
    request = httpx.Request("POST", "http://x")
    install([openai.BadRequestError(message, response=httpx.Response(400, request=request), body=None)])
    with pytest.raises(LLMError) as info:
        call_structured(MESSAGES, Extraction, purpose="t", prompt_version="v")
    assert type(info.value) is expected
