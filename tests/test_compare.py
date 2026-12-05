import json

from eval.compare import compare_markdown, load_runs


def run(tmp_path, name, model, coverage, lat, vram=(100, 3500)):
    d = tmp_path / name
    d.mkdir()
    perf = {
        "extract": {"latencies_ms": lat, "tok_s": 40.0},
        "guide": {"latencies_ms": [], "tok_s": None},
        "vram_baseline_mib": vram[0] if vram else None,
        "vram_peak_mib": vram[1] if vram else None,
    }
    m = {"model": model, "total": {"coverage": coverage, "violations": 1, "dep_edges": 5}, "judge": {"coherence": 2.5}, "perf": perf}
    (d / "metrics.json").write_text(json.dumps(m), encoding="utf-8")
    return d


def test_compare_groups_runs_and_pools_latency(tmp_path):
    dirs = [
        run(tmp_path, "a", "gemma", 0.9, [100, 200]),
        run(tmp_path, "b", "gemma", 0.8, [300, 400]),
        run(tmp_path, "c", "groq-x", 0.95, [50], vram=None),
    ]
    (tmp_path / "old").mkdir()
    (tmp_path / "old" / "metrics.json").write_text(json.dumps({"total": {}}), encoding="utf-8")
    by_model = load_runs(dirs + [tmp_path / "old"])
    assert sorted(by_model) == ["gemma", "groq-x"] and len(by_model["gemma"]) == 2
    md = compare_markdown(by_model)
    gemma = next(l for l in md.splitlines() if l.startswith("| gemma"))
    assert "85.0 ± 7.1" in gemma and "250 / 385" in gemma and "2 / 10" in gemma and "3400" in gemma and "$0 (yerel)" in gemma
    groq = next(l for l in md.splitlines() if l.startswith("| groq-x"))
    assert "n/a" in groq and "free tier" in groq and "| 95.0 |" in groq


def test_default_scan_skips_limited_runs(tmp_path):
    d = run(tmp_path, "smoke", "gemma", 1.0, [100])
    m = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
    (d / "metrics.json").write_text(json.dumps({**m, "limit": 2}), encoding="utf-8")
    assert load_runs([d], full_only=True) == {}
    assert len(load_runs([d])["gemma"]) == 1
