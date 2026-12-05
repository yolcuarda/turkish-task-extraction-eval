import json
from types import SimpleNamespace

import numpy as np

from eval import run_eval
from eval.judge import JudgeError
from eval.vram import VramPeak
from planner.config import ROOT
from planner.llm import LLMError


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
