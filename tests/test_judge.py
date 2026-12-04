import json
from types import SimpleNamespace

import pytest

from eval import judge
from eval.schema import GuideRecord
from planner.schemas import Guide

VALID = json.dumps(
    {"first_step_concrete": 3, "coherence": 2, "relevance": 3, "fabricated_items": [], "fabrication": False}
)


class FakeClient:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.calls += 1
        out = self.outputs.pop(0) if len(self.outputs) > 1 else self.outputs[0]
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=out))])


def make_record(i, first="Notlarını aç ve konuları yaz"):
    return GuideRecord(
        dump_id="d1",
        task_id=i,
        title=f"İş {i}",
        source_text=f"iş {i} yapılacak",
        deadline=None,
        effort="S",
        guide=Guide(first_step=first, steps=["Bir", "İki", "Üç"], missing_info=[]),
    )


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setattr(judge, "CACHE_PATH", tmp_path / "cache" / "judge.jsonl")
    monkeypatch.setattr(judge.time, "sleep", lambda s: None)


def test_cache_second_run_makes_no_calls(cache, monkeypatch):
    fake = FakeClient([VALID])
    monkeypatch.setattr(judge, "get_client", lambda model: fake)
    records = [make_record(i) for i in (1, 2, 3)]
    first = judge.score_guides(records, model="qwen3:8b")
    assert fake.calls == 3
    second = judge.score_guides(records, model="qwen3:8b")
    assert fake.calls == 3
    assert first == second
    assert first[0].coherence == 2


def test_cache_key_depends_on_model(cache, monkeypatch):
    fake = FakeClient([VALID])
    monkeypatch.setattr(judge, "get_client", lambda model: fake)
    judge.score_guides([make_record(1)], model="a")
    judge.score_guides([make_record(1)], model="b")
    assert fake.calls == 2


def test_invalid_json_retries_once(cache, monkeypatch):
    fake = FakeClient(["not json", VALID])
    monkeypatch.setattr(judge, "get_client", lambda model: fake)
    scores = judge.score_guides([make_record(1)], model="qwen3:8b")
    assert fake.calls == 2
    assert scores[0].relevance == 3


def test_invalid_twice_raises(cache, monkeypatch):
    fake = FakeClient(['{"coherence": 9}'])
    monkeypatch.setattr(judge, "get_client", lambda model: fake)
    with pytest.raises(judge.JudgeError):
        judge.score_guides([make_record(1)], model="qwen3:8b")
    assert fake.calls == 2


def test_think_block_is_stripped(cache, monkeypatch):
    fake = FakeClient([f"<think>hmm</think>\n{VALID}"])
    monkeypatch.setattr(judge, "get_client", lambda model: fake)
    assert judge.score_guides([make_record(1)], model="qwen3:8b")[0].first_step_concrete == 3


def test_rate_limit_backoff_then_fail(cache, monkeypatch):
    import httpx
    import openai

    sleeps = []
    monkeypatch.setattr(judge.time, "sleep", sleeps.append)

    def boom(**kwargs):
        raise openai.RateLimitError("slow", response=httpx.Response(429, request=httpx.Request("POST", "http://x")), body=None)

    fake = FakeClient([VALID])
    fake.chat.completions.create = boom
    monkeypatch.setattr(judge, "get_client", lambda model: fake)
    with pytest.raises(judge.JudgeError):
        judge.score_guides([make_record(1)], model="qwen3:8b")
    assert sleeps == [2, 4, 8, 16, 32]


def test_overloaded_then_ok_retries(cache, monkeypatch):
    import httpx
    import openai

    sleeps = []
    monkeypatch.setattr(judge.time, "sleep", sleeps.append)
    fake = FakeClient([VALID])
    real_create = fake.chat.completions.create
    calls = []

    def flaky(**kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise openai.InternalServerError("busy", response=httpx.Response(503, request=httpx.Request("POST", "http://x")), body=None)
        return real_create(**kwargs)

    fake.chat.completions.create = flaky
    monkeypatch.setattr(judge, "get_client", lambda model: fake)
    assert judge.score_guides([make_record(7)], model="qwen3:8b")[0].fabrication is False
    assert sleeps == [2]


def test_gemini_prefix_routes_remote(monkeypatch):
    monkeypatch.delenv(judge.settings.judge.api_key_env, raising=False)
    with pytest.raises(judge.JudgeError):
        judge.get_client("gemini-x-flash")
    assert judge.is_remote("gemini-x-flash") and not judge.is_remote("qwen3:8b")


def guide(first, steps):
    return Guide.model_construct(first_step=first, steps=steps, missing_info=[])


def test_rule_checks_clean():
    r = judge.rule_checks(guide("Dosyayı aç", ["Başlıkları yaz", "Özetle", "Kontrol et"]))
    assert r == {"step_count_ok": True, "has_filler": False, "first_step_duplicate": False}


def test_rule_checks_step_count():
    assert not judge.rule_checks(guide("a", ["x", "y"]))["step_count_ok"]
    assert not judge.rule_checks(guide("a", ["x"] * 8))["step_count_ok"]
    assert judge.rule_checks(guide("a", ["x"] * 7))["step_count_ok"]


def test_rule_checks_filler_casefold():
    assert judge.rule_checks(guide("ELBETTE, başla", ["x", "y", "z"]))["has_filler"]
    assert judge.rule_checks(guide("a", ["x", "y", "Umarım yardımcı olur."]))["has_filler"]


def test_rule_checks_duplicate_normalized():
    assert judge.rule_checks(guide("Notlarını aç.", ["  notlarını   AÇ", "y", "z"]))["first_step_duplicate"]


def test_missing_key_exits_nonzero(cache, tmp_path, monkeypatch, capsys):
    monkeypatch.delenv(judge.settings.judge.api_key_env, raising=False)
    run = tmp_path / "run"
    run.mkdir()
    (run / "guides.jsonl").write_text(make_record(1).model_dump_json() + "\n", encoding="utf-8")
    assert judge.main([str(run)]) != 0
    assert judge.settings.judge.api_key_env in capsys.readouterr().err
    assert not (run / "judge.jsonl").exists()


def test_cli_writes_judge_jsonl(cache, tmp_path, monkeypatch):
    monkeypatch.setattr(judge, "get_client", lambda model: FakeClient([VALID]))
    run = tmp_path / "run"
    run.mkdir()
    (run / "guides.jsonl").write_text(
        "".join(make_record(i).model_dump_json() + "\n" for i in (1, 2)), encoding="utf-8"
    )
    assert judge.main([str(run), "--judge", "qwen3:8b"]) == 0
    lines = (run / "judge.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["model"] == "qwen3:8b"
