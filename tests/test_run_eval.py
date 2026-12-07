import json
from types import SimpleNamespace

import numpy as np
import pytest

from eval import run_eval
from eval.judge import JudgeError
from eval.vram import VramPeak
from planner.config import ROOT, settings
from planner.llm import LLMError, LLMOutputError
from planner.schemas import Task


def test_metrics_survive_judge_failure(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(run_eval, "ROOT", tmp_path)
    monkeypatch.setattr(run_eval, "ensure_ollama", lambda *a: None)
    monkeypatch.setattr(run_eval, "unload_all", lambda *a: [])
    monkeypatch.setattr(run_eval, "VramPeak", lambda: VramPeak(interval_s=0.01, read=lambda: 1234))
    monkeypatch.setattr(run_eval, "extract_tasks", lambda dump: SimpleNamespace(tasks=[]))
    monkeypatch.setattr(run_eval, "real_embedder", lambda titles: np.eye(len(titles)))

    def no_guide(*a):
        raise LLMError("x")

    def broken_judge(*a):
        raise JudgeError("503")

    monkeypatch.setattr(run_eval, "generate_guide", no_guide)
    monkeypatch.setattr(run_eval, "run_judge", broken_judge)
    assert run_eval.main(["--limit", "1", "--golden-dir", str(ROOT / "eval" / "golden")]) == 0
    run_dir = next((tmp_path / "eval" / "runs").iterdir())
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["total"]["dumps"] == 1 and metrics["judge"] is None
    assert metrics["perf"]["vram_peak_mib"] == 1234 and metrics["perf"]["extract"]["n"] == 0
    md = next((tmp_path / "results").iterdir()).read_text(encoding="utf-8")
    assert "judge: yok" in md and "extract_v1" in md and "gold tarihli" in md
    assert "Judge başarısız" in capsys.readouterr().err


TASK = Task(id=1, title="a", deadline_text=None, importance=2, effort="S", depends_on=[], source_text="a")


def fake_env(tmp_path, monkeypatch):
    monkeypatch.setattr(run_eval, "ROOT", tmp_path)
    monkeypatch.setattr(run_eval, "ensure_ollama", lambda *a: None)
    monkeypatch.setattr(run_eval, "unload_all", lambda *a: [])
    monkeypatch.setattr(run_eval, "real_embedder", lambda titles: np.eye(len(titles), 32))
    meters = []

    def meter():
        meters.append(VramPeak(interval_s=0.01, read=lambda: 1))
        return meters[-1]

    monkeypatch.setattr(run_eval, "VramPeak", meter)
    return meters


def raising(exc):
    def f(*a):
        raise exc

    return f


@pytest.mark.parametrize("extract_exc,guide_exc,code,infra", [
    (LLMError("429"), None, 3, {"extract": 1, "guide": 0}),
    (LLMOutputError("x", "y"), None, 0, {"extract": 0, "guide": 0}),
    (None, LLMError("429"), 3, {"extract": 0, "guide": 1}),
    (None, LLMOutputError("x", "y"), 0, {"extract": 0, "guide": 0}),
])
def test_request_errors_are_counted_as_infra(tmp_path, monkeypatch, extract_exc, guide_exc, code, infra):
    fake_env(tmp_path, monkeypatch)
    monkeypatch.setattr(run_eval, "extract_tasks", raising(extract_exc) if extract_exc else lambda dump: SimpleNamespace(tasks=[TASK]))
    monkeypatch.setattr(run_eval, "generate_guide", raising(guide_exc or LLMOutputError("x", "y")))
    assert run_eval.main(["--limit", "1", "--no-judge", "--golden-dir", str(ROOT / "eval" / "golden")]) == code
    run_dir = next((tmp_path / "eval" / "runs").iterdir())
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["infra_errors"] == infra
    assert metrics["threshold"] == settings.eval.match_threshold and metrics["embed_model"] == settings.eval.embed_model


def test_vram_thread_stops_when_run_crashes(tmp_path, monkeypatch):
    meters = fake_env(tmp_path, monkeypatch)
    monkeypatch.setattr(run_eval, "extract_tasks", raising(RuntimeError("boom")))
    with pytest.raises(RuntimeError):
        run_eval.main(["--limit", "1", "--no-judge", "--golden-dir", str(ROOT / "eval" / "golden")])
    assert not meters[0]._thread.is_alive()
