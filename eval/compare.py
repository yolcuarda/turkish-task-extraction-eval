import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from planner.config import ROOT

QUALITY = [
    ("coverage", "total", "coverage", True),
    ("oversplit", "total", "oversplit", True),
    ("deadline_text", "total", "deadline_text_acc", True),
    ("date e2e (gold tarihli)", "total", "date_e2e_dated_acc", True),
    ("tau extract", "total", "tau_extract_mean", False),
    ("judge fsc", "judge", "first_step_concrete", False),
    ("judge coh", "judge", "coherence", False),
    ("judge rel", "judge", "relevance", False),
    ("uydurma", "judge", "fabrication rate", True),
]


def load_runs(dirs: list[Path], full_only: bool = False) -> dict[str, list[dict]]:
    by_model: dict[str, list[dict]] = defaultdict(list)
    for d in dirs:
        path = d / "metrics.json"
        if not path.exists():
            continue
        m = json.loads(path.read_text(encoding="utf-8"))
        if full_only and m.get("limit") is not None:
            continue
        if m.get("perf") and m.get("model"):
            by_model[m["model"]].append(m)
    return by_model


def mean_sd(values: list[float], pct: bool) -> str:
    values = [v for v in values if v is not None]
    if not values:
        return "-"
    k = 100 if pct else 1
    fmt = "{:.1f}" if pct else "{:.3f}" if max(values) <= 1 else "{:.2f}"
    mean = fmt.format(statistics.mean(values) * k)
    return mean if len(values) < 2 else f"{mean} ± {fmt.format(statistics.stdev(values) * k)}"


def pooled(runs: list[dict], purpose: str) -> str:
    lat = [ms for r in runs for ms in r["perf"][purpose]["latencies_ms"]]
    if not lat:
        return "-"
    return f"{np.percentile(lat, 50):.0f} / {np.percentile(lat, 95):.0f}"


def vram(runs: list[dict]) -> str:
    deltas = [r["perf"]["vram_peak_mib"] - r["perf"]["vram_baseline_mib"] for r in runs if r["perf"].get("vram_peak_mib") is not None]
    return f"{max(deltas)}" if deltas else "n/a"


def compare_markdown(by_model: dict[str, list[dict]]) -> str:
    head = ["model", "koşu"] + [q[0] for q in QUALITY] + [
        "ihlal / kenar", "soğuk ilk çağrı ms", "extract p50 / p95 ms", "guide p50 / p95 ms", "tok/s extract", "VRAM MiB (peak − baseline)", "maliyet"]
    lines = ["# Model karşılaştırması", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for model, runs in sorted(by_model.items()):
        cells = [model, str(len(runs))]
        for _, section, key, pct in QUALITY:
            cells.append(mean_sd([(r.get(section) or {}).get(key) for r in runs], pct))
        cells.append(f"{sum(r['total']['violations'] for r in runs)} / {sum(r['total'].get('dep_edges', 0) for r in runs)}")
        colds = [r["perf"].get("cold_start_ms") for r in runs if r["perf"].get("cold_start_ms") is not None]
        cells.append(f"{statistics.median(colds):.0f}" if colds else "-")
        cells += [pooled(runs, "extract"), pooled(runs, "guide"), mean_sd([r["perf"]["extract"]["tok_s"] for r in runs], False)]
        local = any(r["perf"].get("vram_peak_mib") is not None for r in runs)
        cells += [vram(runs), "$0 (yerel)" if local else "$0 (free tier)"]
        lines.append("| " + " | ".join(cells) + " |")
    lines += [
        "",
        "Oranlar %; ± koşular arası örnek standart sapma. Latency yüzdelikleri tüm koşuların çağrıları birleştirilerek hesaplanır, retry dahil; her koşunun ilk çağrısı (model yükleme) hariç tutulur ve 'soğuk ilk çağrı' sütununda medyan olarak verilir. "
        "VRAM, koşu başında Ollama modelleri boşaltıldıktan sonraki baseline'a göre en yüksek artış; tüm GPU belleği ölçülür.",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="eval.compare")
    ap.add_argument("run_dirs", nargs="*", type=Path)
    args = ap.parse_args(argv)
    dirs = args.run_dirs or sorted((ROOT / "eval" / "runs").iterdir())
    by_model = load_runs(dirs, full_only=not args.run_dirs)
    if not by_model:
        print("perf bilgisi olan koşu yok; önce run_eval --profile ile koş.", file=sys.stderr)
        return 2
    out = ROOT / "results" / "compare.md"
    out.write_text(compare_markdown(by_model), encoding="utf-8")
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
