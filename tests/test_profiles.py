import pytest

from eval.run_eval import perf_summary
from eval.vram import VramPeak
from planner import llm
from planner.config import load_settings


def test_apply_profile_overrides_llm():
    s = load_settings()
    s.apply_profile("qwen")
    assert s.llm.model == "qwen2.5:7b" and s.llm.api_key_env is None
    with pytest.raises(KeyError):
        s.apply_profile("yok")


def test_remote_client_requires_key(monkeypatch):
    monkeypatch.setattr(llm.settings.llm, "api_key_env", "X_TEST_KEY")
    monkeypatch.delenv("X_TEST_KEY", raising=False)
    with pytest.raises(llm.LLMError):
        llm.get_client()
    monkeypatch.setenv("X_TEST_KEY", " abc ")
    assert llm.get_client().api_key == "abc"


def test_perf_summary_percentiles_and_tok_s():
    recs = [{"purpose": "extract", "model": "other", "latency_ms": 9999, "completion_tokens": 1}]
    recs += [{"purpose": "extract", "model": "m", "latency_ms": ms, "completion_tokens": 100} for ms in (50000, 100, 200, 300, 400, 1000)]
    p = perf_summary(recs, "m")
    assert p["cold_start_ms"] == 50000
    assert p["extract"]["n"] == 5 and p["extract"]["p50_ms"] == 300
    assert p["extract"]["p95_ms"] == pytest.approx(880)
    assert p["extract"]["tok_s"] == pytest.approx(500 / 2.0)
    assert p["guide"]["n"] == 0 and p["guide"]["p50_ms"] is None


def test_perf_summary_subtracts_backoff():
    recs = [{"purpose": "guide", "model": "m", "latency_ms": ms, "completion_tokens": 100, "backoff_ms": b} for ms, b in ((900, 0), (5000, 4000), (1000, 0))]
    p = perf_summary(recs, "m")
    assert p["guide"]["latencies_ms"] == [1000, 1000] and p["backoff_ms_total"] == 4000


def test_vram_peak_tracks_max():
    values = iter([10, 50, 30] + [20] * 1000)
    with VramPeak(interval_s=0.001, read=lambda: next(values)) as v:
        while v.peak is None or v.peak < 50:
            pass
    assert v.baseline == 10 and v.peak == 50
