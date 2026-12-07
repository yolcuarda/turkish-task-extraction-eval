import argparse
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from eval.metrics import Embedder, aggregate, evaluate_dump, match_titles, real_embedder
from eval.schema import GoldenDump
from planner.config import ROOT, settings
from planner.schemas import Task

QUALITY = [
    ("coverage", "total", "coverage", True),
    ("coverage (düzeltilmiş)", "total", "coverage_corrected", True),
    ("oversplit", "total", "oversplit", True),
    ("deadline_text (tüm gold)", "total", "deadline_text_all", True),
    ("date e2e (tüm gold-tarihli)", "total", "date_e2e_all", True),
    ("deadline_text (eşleşenler)", "total", "deadline_text_acc", True),
    ("date e2e (gold tarihli, eşleşenler)", "total", "date_e2e_dated_acc", True),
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
        infra = sum((m.get("infra_errors") or {}).values())
        if full_only and infra:
            print(f"atlandı: {d.name} ({infra} altyapı hatası)", file=sys.stderr)
            continue
        if m.get("perf") and m.get("model"):
            by_model[m["model"]].append({**m, "dir": d})
    return by_model


def load_labels(path: Path) -> dict[tuple[str, str, str], int]:
    with path.open(encoding="utf-8", newline="") as f:
        return {(r["dump_id"], r["pred_title"], r["gold_title"]): int(r["is_match"]) for r in csv.DictReader(f) if r["is_match"] in ("0", "1")}


def cached(embed: Embedder) -> Embedder:
    seen: dict[str, np.ndarray] = {}

    def run(titles: list[str]) -> np.ndarray:
        new = [t for t in dict.fromkeys(titles) if t not in seen]
        if new:
            seen.update(zip(new, embed(new)))
        return np.stack([seen[t] for t in titles])

    return run


def rescore(run: dict, golden_dir: Path, embed: Embedder) -> None:
    path = run["dir"] / "extractions.jsonl"
    if not path.exists():
        return
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        gold = GoldenDump.model_validate_json((golden_dir / f"{rec['dump_id']}.json").read_text(encoding="utf-8"))
        pred = [Task.model_validate(t) for t in rec["tasks"]]
        row, _ = evaluate_dump(gold, pred, embed, settings.scoring, settings.eval.match_threshold)
        row.update(dump_id=gold.id, first_try=rec["ok"] and rec["retries"] == 0, final_ok=rec["ok"])
        rows.append(row)
    run["per_dump"] = rows
    run["total"] = aggregate(rows)


def corrected_coverage(run_dir: Path, golden_dir: Path, labels: dict, embed: Embedder, threshold: float) -> float | None:
    path = run_dir / "extractions.jsonl"
    if not path.exists():
        return None
    matched = total = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        gold = GoldenDump.model_validate_json((golden_dir / f"{rec['dump_id']}.json").read_text(encoding="utf-8"))
        pred = [t["title"] for t in rec["tasks"]]
        titles = [t.title for t in gold.tasks]
        total += len(titles)
        m = match_titles(pred, titles, embed, -1.0)
        matched += sum(labels.get((rec["dump_id"], pred[p], titles[g]), int(m.sim[p, g] >= threshold)) for p, g in m.pairs)
    return matched / total if total else None


def fixed_denominator(per_dump: list[dict], golden_dir: Path) -> dict[str, float | None]:
    golds = [GoldenDump.model_validate_json((golden_dir / f"{r['dump_id']}.json").read_text(encoding="utf-8")) for r in per_dump]
    tasks = sum(len(g.tasks) for g in golds)
    dated = sum(t.deadline is not None for g in golds for t in g.tasks)
    return {
        "deadline_text_all": sum(r["deadline_text_ok"] for r in per_dump) / tasks if tasks else None,
        "date_e2e_all": sum(r["date_e2e_dated_ok"] for r in per_dump) / dated if dated else None,
    }


def mean_sd(values: list[float], pct: bool) -> str:
    values = [v for v in values if v is not None]
    if not values:
        return "-"
    k = 100 if pct else 1
    fmt = "{:.1f}" if pct else "{:.3f}" if max(values) <= 1 else "{:.2f}"
    mean = fmt.format(statistics.mean(values) * k)
    return mean if len(values) < 2 else f"{mean} ± {fmt.format(statistics.stdev(values) * k)}"


def timed(runs: list[dict]) -> list[dict]:
    return [r for r in runs if r["perf"].get("vram_peak_mib") is not None or "backoff_ms_total" in r["perf"]]


def pooled(runs: list[dict], purpose: str) -> str:
    lat = [ms for r in timed(runs) for ms in r["perf"][purpose]["latencies_ms"]]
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
        cells = [model, str(len(runs)) if len(timed(runs)) == len(runs) else f"{len(runs)} (perf {len(timed(runs))})"]
        for _, section, key, pct in QUALITY:
            cells.append(mean_sd([(r.get(section) or {}).get(key) for r in runs], pct))
        cells.append(f"{sum(r['total']['violations'] for r in runs)} / {sum(r['total'].get('dep_edges', 0) for r in runs)}")
        colds = [r["perf"].get("cold_start_ms") for r in timed(runs) if r["perf"].get("cold_start_ms") is not None]
        cells.append(f"{statistics.median(colds):.0f}" if colds else "-")
        cells += [pooled(runs, "extract"), pooled(runs, "guide"), mean_sd([r["perf"]["extract"]["tok_s"] for r in timed(runs)], False)]
        local = any(r["perf"].get("vram_peak_mib") is not None for r in runs)
        cells += [vram(runs), "$0 (yerel)" if local else "$0 (free tier)"]
        lines.append("| " + " | ".join(cells) + " |")
    lines += [
        "",
        "Oranlar %; ± koşular arası örnek standart sapma. Latency yüzdelikleri tüm koşuların çağrıları birleştirilerek hesaplanır, retry dahil; her koşunun ilk çağrısı (model yükleme) hariç tutulur ve 'soğuk ilk çağrı' sütununda medyan olarak verilir. "
        "Uzak API'de rate-limit backoff beklemeleri latency'den çıkarılır; bu bilgi loglanmadan önceki uzak koşular perf sütunlarına katılmaz (koşu sütununda 'perf n'). VRAM, koşu başında Ollama modelleri boşaltıldıktan sonraki baseline'a göre en yüksek artış; tüm GPU belleği ölçülür.",
        "",
        "'coverage' embedding eşiğine göre otomatik eşleşmedir. 'coverage (düzeltilmiş)' aynı greedy eşleştirmede elle etiketlenmiş çiftler için insan kararını, etiketsizler için eşiği kullanır.",
        "",
        "'(tüm gold)' sütunlarında payda her model için aynıdır ve eşleşmeyen iş yanlış sayılır; '(eşleşenler)' sütunlarının paydası yalnızca eşleşen çiftlerdir ve modele göre değişir.",
        "",
        "± 0.0 koşuların aynı çıktıyı verdiğini gösterir, örneklem belirsizliğini ölçmez; 134 golden işte 1 iş yaklaşık 0.75 puandır.",
        "",
        "Kalite metrikleri kayıtlı extraction'lardan güncel kodla (tarih çözücü, sıralama, eşik) yeniden hesaplanır; judge, uydurma ve perf sütunları koşu anındaki değerlerdir.",
        "",
        "tok/s modeller arasında kıyaslanamaz: gpt-oss reasoning modelidir ve completion_tokens gizli düşünme token'larını da içerir; iş başına latency kıyaslanır. Uzak API'de 'soğuk ilk çağrı' model yükleme değil bağlantı kurma süresidir.",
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
    labels = load_labels(ROOT / "eval" / "human_labels" / "match_pairs.csv")
    embed = cached(real_embedder)
    for run in (r for runs in by_model.values() for r in runs):
        rescore(run, ROOT / "eval" / "golden", embed)
        run["total"].update(fixed_denominator(run["per_dump"], ROOT / "eval" / "golden"))
        run["total"]["coverage_corrected"] = corrected_coverage(run["dir"], ROOT / "eval" / "golden", labels, embed, settings.eval.match_threshold)
    out = ROOT / "results" / "compare.md"
    out.write_text(compare_markdown(by_model), encoding="utf-8")
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
