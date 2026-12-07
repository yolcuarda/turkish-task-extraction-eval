import argparse
import contextlib
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from eval.metrics import aggregate, evaluate_dump, real_embedder
from eval.vram import VramPeak
from eval.schema import GoldenDump, GuideRecord, JudgeRecord
from planner import extract, guide
from planner.config import ROOT, settings
from planner.extract import extract_tasks
from planner.guide import generate_guide
from planner.llm import LLMError, LLMOutputError
from planner.ollama_server import ensure_ollama, unload_all
from planner.schemas import Task


def log_line_count() -> int:
    path = settings.logging.path
    if not path.exists():
        return 0
    with path.open(encoding="utf-8") as f:
        return sum(1 for _ in f)


def new_records(before: int) -> list[dict]:
    path = settings.logging.path
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        lines = f.read().splitlines()[before:]
    return [json.loads(line) for line in lines if line.strip()]


def new_extract_record(before: int) -> dict | None:
    records = [r for r in new_records(before) if r.get("purpose") == "extract" and r.get("model") == settings.llm.model]
    return records[-1] if records else None


def perf_summary(records: list[dict], model: str) -> dict:
    mine = [r for r in records if r.get("model") == model]
    net = lambda r: r["latency_ms"] - r.get("backoff_ms", 0)
    out = {"cold_start_ms": net(mine[0]) if mine else None, "backoff_ms_total": sum(r.get("backoff_ms", 0) for r in mine)}
    for purpose in ("extract", "guide"):
        rs = [r for r in mine[1:] if r.get("purpose") == purpose]
        lat = sorted(net(r) for r in rs)
        total_s = sum(lat) / 1000
        out[purpose] = {
            "n": len(lat),
            "p50_ms": float(np.percentile(lat, 50)) if lat else None,
            "p95_ms": float(np.percentile(lat, 95)) if lat else None,
            "tok_s": sum(r["completion_tokens"] for r in rs) / total_s if total_s else None,
            "latencies_ms": lat,
        }
    return out


def load_golden(golden_dir: Path, limit: int | None) -> list[GoldenDump]:
    files = sorted(golden_dir.glob("dump_*.json"))
    if limit is not None:
        files = files[:limit]
    return [GoldenDump.model_validate_json(f.read_text(encoding="utf-8")) for f in files]


def fmt(v: float | int | None, pct: bool = True) -> str:
    if v is None:
        return "-"
    if isinstance(v, int):
        return str(v)
    return f"{v * 100:.1f}%" if pct else f"{v:.3f}"


def results_markdown(name: str, agg: dict, rows: list[dict], judge_agg: dict | None, judge_model: str | None, perf: dict | None = None, infra: dict | None = None) -> str:
    from eval.judge import PROMPT_VERSION as JUDGE_PROMPT

    judge = f"{judge_model} ({JUDGE_PROMPT})" if judge_model else "yok"
    lines = [
        f"# Eval run {name}",
        "",
        f"model: {settings.llm.model} | embed: {settings.eval.embed_model} | threshold: {settings.eval.match_threshold} | dumps: {agg['dumps']}",
        "",
        f"prompts: {extract.PROMPT_VERSION}, {guide.PROMPT_VERSION} | judge: {judge}",
        "",
        "## Toplam",
        "",
        "| metrik | değer |",
        "|---|---|",
        f"| coverage | {fmt(agg['coverage'])} |",
        f"| oversplit | {fmt(agg['oversplit'])} |",
        f"| spurious | {fmt(agg['spurious'])} |",
        f"| deadline_text doğruluğu | {fmt(agg['deadline_text_acc'])} |",
        f"| date izole | {fmt(agg['date_isolated_acc'])} |",
        f"| date uçtan uca | {fmt(agg['date_e2e_acc'])} |",
        f"| date uçtan uca (gold tarihli) | {fmt(agg['date_e2e_dated_acc'])} |",
        f"| schema ilk deneme | {fmt(agg['schema_first_try'])} |",
        f"| schema final | {fmt(agg['schema_final'])} |",
        f"| tau-b (golden alanlar) | {fmt(agg['tau_gold_mean'], False)} (tanımsız: {agg['tau_gold_undefined']}) |",
        f"| tau-b (extract alanlar) | {fmt(agg['tau_extract_mean'], False)} (tanımsız: {agg['tau_extract_undefined']}) |",
        f"| bağımlılık ihlali | {agg['violations']} / {agg['dep_edges']} değerlendirilebilir kenar |",
    ]
    if infra:
        lines.append(f"| altyapı hatası (extract / guide) | {infra['extract']} / {infra['guide']} |")
    if judge_agg:
        for k, v in judge_agg.items():
            lines.append(f"| judge: {k} | {fmt(v, False)} |")
    if perf:
        for purpose in ("extract", "guide"):
            p = perf[purpose]
            if p["n"]:
                lines.append(f"| latency {purpose} p50 / p95 (ms) | {p['p50_ms']:.0f} / {p['p95_ms']:.0f} (n={p['n']}) |")
                lines.append(f"| tok/s {purpose} | {p['tok_s']:.1f} |")
        if perf["cold_start_ms"] is not None:
            lines.append(f"| ilk çağrı (soğuk, ms) | {perf['cold_start_ms']} |")
        peak, base = perf["vram_peak_mib"], perf["vram_baseline_mib"]
        lines.append(f"| peak VRAM MiB (baseline) | {'n/a' if peak is None else f'{peak} ({base})'} |")
    lines += [
        "",
        "## Dump başına",
        "",
        "| dump | gold | pred | eşleşen | oversplit | spurious | dl_text | date iso | date e2e | tau gold | tau extract | ihlal | schema ilk/final |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['dump_id']} | {r['n_gold']} | {r['n_pred']} | {r['matched']} | {r['oversplit_n']} | {r['spurious_n']} "
            f"| {r['deadline_text_ok']}/{r['matched']} | {r['date_iso_ok']}/{r['date_iso_n']} | {r['date_e2e_ok']}/{r['date_e2e_n']} "
            f"| {fmt(r['tau_gold'], False)} | {fmt(r['tau_extract'], False)} | {r['violations']} "
            f"| {int(r['first_try'])}/{int(r['final_ok'])} |"
        )
    return "\n".join(lines) + "\n"


def run_judge(records: list[GuideRecord], judge_model: str | None, out_path: Path) -> dict:
    from eval.judge import rule_checks, score_guides

    scores = score_guides(records, model=judge_model)
    model = judge_model or settings.judge.model
    with out_path.open("w", encoding="utf-8") as f:
        for rec, sc in zip(records, scores):
            f.write(JudgeRecord(dump_id=rec.dump_id, task_id=rec.task_id, model=model, score=sc).model_dump_json() + "\n")
    if not scores:
        return {}
    n = len(scores)
    agg = {
        "first_step_concrete": sum(s.first_step_concrete for s in scores) / n,
        "coherence": sum(s.coherence for s in scores) / n,
        "relevance": sum(s.relevance for s in scores) / n,
        "fabrication rate": sum(s.fabrication for s in scores) / n,
    }
    checks = [rule_checks(r.guide) for r in records]
    for key in checks[0]:
        agg[f"rule {key}"] = sum(c[key] for c in checks) / n
    return agg


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="eval.run_eval")
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--judge", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--golden-dir", type=Path, default=ROOT / "eval" / "golden")
    ap.add_argument("--profile", default=None)
    args = ap.parse_args(argv)
    if args.profile:
        settings.apply_profile(args.profile)
    local = settings.llm.api_key_env is None

    dumps = load_golden(args.golden_dir, args.limit)
    if not dumps:
        print(f"Golden dosyası bulunamadı: {args.golden_dir}", file=sys.stderr)
        return 2

    if local:
        ensure_ollama(settings.llm.base_url, settings.ollama.ready_timeout_s)
        unload_all(settings.llm.base_url)

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    name = f"{stamp}_{settings.llm.model.replace(':', '-').replace('/', '-')}"
    run_dir = ROOT / "eval" / "runs" / name
    run_dir.mkdir(parents=True, exist_ok=True)
    results_dir = ROOT / "results"
    results_dir.mkdir(exist_ok=True)

    rows: list[dict] = []
    records: list[GuideRecord] = []
    t0 = time.perf_counter()
    log_start = log_line_count()
    infra = {"extract": 0, "guide": 0}
    with (VramPeak() if local else contextlib.nullcontext()) as vram, (run_dir / "extractions.jsonl").open("w", encoding="utf-8") as ext_f:
        for g in dumps:
            before = log_line_count()
            pred: list[Task] = []
            error = None
            try:
                pred = list(extract_tasks(g.dump).tasks)
            except LLMError as exc:
                error = str(exc)
                infra["extract"] += not isinstance(exc, LLMOutputError)
            rec = new_extract_record(before)
            final_ok = error is None and bool(rec and rec["ok"])
            first_try = final_ok and rec["retries"] == 0
            row, ranking = evaluate_dump(g, pred, real_embedder, settings.scoring, settings.eval.match_threshold)
            row.update(dump_id=g.id, first_try=first_try, final_ok=final_ok)
            rows.append(row)
            ext_f.write(
                json.dumps(
                    {
                        "dump_id": g.id,
                        "ok": final_ok,
                        "retries": rec["retries"] if rec else None,
                        "error": error,
                        "tasks": [t.model_dump(mode="json") for t in pred],
                        "pairs": row["pairs"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            for rt in ranking.tasks[: settings.eval.guide_top_k]:
                try:
                    guide = generate_guide(rt, g.today)
                except LLMError as exc:
                    infra["guide"] += not isinstance(exc, LLMOutputError)
                    continue
                records.append(
                    GuideRecord(
                        dump_id=g.id,
                        task_id=rt.id,
                        title=rt.title,
                        source_text=rt.source_text,
                        deadline=rt.deadline,
                        effort=rt.effort,
                        guide=guide,
                    )
                )
            print(f"{g.id}: pred={len(pred)} gold={len(g.tasks)} matched={row['matched']} ok={final_ok}", flush=True)

    perf = perf_summary(new_records(log_start), settings.llm.model)
    perf["vram_peak_mib"] = vram.peak if vram else None
    perf["vram_baseline_mib"] = vram.baseline if vram else None
    perf["wall_s"] = round(time.perf_counter() - t0)

    with (run_dir / "guides.jsonl").open("w", encoding="utf-8") as f:
        for r in records:
            f.write(r.model_dump_json() + "\n")

    agg = aggregate(rows)
    for r in rows:
        r.pop("pairs", None)

    def write_outputs(judge_agg: dict | None, judge_model: str | None) -> None:
        (run_dir / "metrics.json").write_text(
            json.dumps(
                {"model": settings.llm.model, "profile": args.profile, "limit": args.limit, "threshold": settings.eval.match_threshold,
                 "embed_model": settings.eval.embed_model, "infra_errors": infra, "total": agg, "perf": perf,
                 "judge_model": judge_model, "judge": judge_agg, "per_dump": rows},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        (results_dir / f"{name}.md").write_text(results_markdown(name, agg, rows, judge_agg, judge_model, perf, infra), encoding="utf-8")

    write_outputs(None, None)
    if not args.no_judge:
        from eval.judge import JudgeError

        judge_model = args.judge or settings.judge.model
        try:
            write_outputs(run_judge(records, args.judge, run_dir / "judge.jsonl"), judge_model)
        except JudgeError as exc:
            print(f"Judge başarısız, metrikler judge'sız yazıldı: {exc}", file=sys.stderr)
    print(f"run: {run_dir}\nresults: {results_dir / (name + '.md')}\nwall: {time.perf_counter() - t0:.0f}s")
    if any(infra.values()):
        print(f"Uyarı: altyapı hatası (extract {infra['extract']}, guide {infra['guide']}); bu koşu karşılaştırmaya alınmaz.", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
