import json

import numpy as np

from eval.compare import compare_markdown, corrected_coverage, load_labels, load_runs


def test_corrected_coverage_overrides_threshold_with_labels(tmp_path):
    vecs = {"a": [1, 0, 0], "A": [1, 0, 0], "b": [0, 1, 0], "B": [0, 0.5, 0.866], "c": [0, 0, 1], "C": [0, 0, 1]}
    tasks = [{"id": i, "title": t, "deadline_text": None, "deadline": None, "importance": 2, "effort": "M", "depends_on": [], "source_text": t} for i, t in enumerate("ABC", 1)]
    (tmp_path / "d1.json").write_text(json.dumps({"id": "d1", "today": "2026-12-01", "dump": "x", "tasks": tasks, "order": [[1], [2], [3]]}), encoding="utf-8")
    (tmp_path / "extractions.jsonl").write_text(json.dumps({"dump_id": "d1", "tasks": [{"title": t} for t in "abc"]}), encoding="utf-8")
    csv = tmp_path / "labels.csv"
    csv.write_text("dump_id,pred_title,gold_title,cosine,is_match\nd1,b,B,0.5,1\nd1,c,C,1.0,0\nd1,a,A,1.0,\n", encoding="utf-8")
    embed = lambda titles: np.array([vecs[t] for t in titles], dtype=float)
    labels = load_labels(csv)
    assert len(labels) == 2
    assert corrected_coverage(tmp_path, tmp_path, labels, embed, 0.9) == 2 / 3
    assert corrected_coverage(tmp_path, tmp_path, {}, embed, 0.9) == 2 / 3
    assert corrected_coverage(tmp_path, tmp_path, {("d1", "b", "B"): 1}, embed, 0.9) == 1
    assert corrected_coverage(tmp_path / "missing", tmp_path, {}, embed, 0.9) is None


def run(tmp_path, name, model, coverage, lat, vram=(100, 3500), backoff=None):
    d = tmp_path / name
    d.mkdir()
    perf = {
        "extract": {"latencies_ms": lat, "tok_s": 40.0},
        "guide": {"latencies_ms": [], "tok_s": None},
        "vram_baseline_mib": vram[0] if vram else None,
        "vram_peak_mib": vram[1] if vram else None,
    }
    if backoff is not None:
        perf["backoff_ms_total"] = backoff
    m = {"model": model, "total": {"coverage": coverage, "violations": 1, "dep_edges": 5}, "judge": {"coherence": 2.5}, "perf": perf}
    (d / "metrics.json").write_text(json.dumps(m), encoding="utf-8")
    return d


def test_compare_groups_runs_and_pools_latency(tmp_path):
    dirs = [
        run(tmp_path, "a", "gemma", 0.9, [100, 200]),
        run(tmp_path, "b", "gemma", 0.8, [300, 400]),
        run(tmp_path, "c", "groq-x", 0.95, [50], vram=None, backoff=0),
        run(tmp_path, "d", "groq-x", 0.85, [99999], vram=None),
    ]
    (tmp_path / "old").mkdir()
    (tmp_path / "old" / "metrics.json").write_text(json.dumps({"total": {}}), encoding="utf-8")
    by_model = load_runs(dirs + [tmp_path / "old"])
    assert sorted(by_model) == ["gemma", "groq-x"] and len(by_model["gemma"]) == 2
    md = compare_markdown(by_model)
    gemma = next(l for l in md.splitlines() if l.startswith("| gemma"))
    assert "85.0 ± 7.1" in gemma and "250 / 385" in gemma and "2 / 10" in gemma and "3400" in gemma and "$0 (yerel)" in gemma
    groq = next(l for l in md.splitlines() if l.startswith("| groq-x"))
    assert "n/a" in groq and "free tier" in groq and "| 90.0 ± 7.1 |" in groq and "| 2 (perf 1) |" in groq and "| 50 / 50 |" in groq


def test_default_scan_skips_limited_runs(tmp_path):
    d = run(tmp_path, "smoke", "gemma", 1.0, [100])
    m = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
    (d / "metrics.json").write_text(json.dumps({**m, "limit": 2}), encoding="utf-8")
    assert load_runs([d], full_only=True) == {}
    assert len(load_runs([d])["gemma"]) == 1
