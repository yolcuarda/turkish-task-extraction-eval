import argparse
import csv
import json
import random
import sys
from pathlib import Path

from eval.metrics import Embedder, match_titles, real_embedder
from eval.schema import GoldenDump, GuideRecord, JudgeRecord
from planner.config import ROOT, settings
from planner.schemas import Task

OUT = ROOT / "eval" / "human_labels"
BINS = [(0.75, 0.80), (0.80, 0.85), (0.85, 0.90), (0.90, 0.95)]
N_PAIRS = 30
N_GUIDES = 20
SEED = 0


def candidate_pairs(run_dir: Path, golden_dir: Path, embed: Embedder = real_embedder) -> list[dict]:
    out = []
    for line in (run_dir / "extractions.jsonl").read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        g = GoldenDump.model_validate_json((golden_dir / f"{rec['dump_id']}.json").read_text(encoding="utf-8"))
        pred = [Task.model_validate(t) for t in rec["tasks"]]
        if not pred:
            continue
        m = match_titles([t.title for t in pred], [t.title for t in g.tasks], embed, -1.0)
        for p, j in m.pairs:
            out.append({"dump_id": g.id, "pred_title": pred[p].title, "gold_title": g.tasks[j].title,
                        "cosine": round(float(m.sim[p, j]), 4)})
    return out


def sample_pairs(cands: list[dict], rng: random.Random) -> list[dict]:
    per_bin = -(-N_PAIRS // len(BINS))
    chosen: list[dict] = []
    for lo, hi in BINS:
        pool = [c for c in cands if lo <= c["cosine"] < hi]
        chosen += rng.sample(pool, min(per_bin, len(pool)))
    rest = sorted((c for c in cands if c not in chosen), key=lambda c: abs(c["cosine"] - settings.eval.match_threshold))
    chosen += rest[: max(0, N_PAIRS - len(chosen))]
    chosen = chosen[:N_PAIRS]
    rng.shuffle(chosen)
    return chosen


def sample_guides(run_dir: Path, rng: random.Random) -> list[GuideRecord]:
    guides = [GuideRecord.model_validate_json(l) for l in (run_dir / "guides.jsonl").read_text(encoding="utf-8").splitlines()]
    judged = [JudgeRecord.model_validate_json(l) for l in (run_dir / "judge.jsonl").read_text(encoding="utf-8").splitlines()]
    flagged = {(j.dump_id, j.task_id) for j in judged if j.score.fabrication}
    pos = [g for g in guides if (g.dump_id, g.task_id) in flagged]
    neg = [g for g in guides if (g.dump_id, g.task_id) not in flagged]
    chosen = pos[:N_GUIDES] + rng.sample(neg, max(0, min(len(neg), N_GUIDES - len(pos))))
    rng.shuffle(chosen)
    return chosen


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--golden-dir", type=Path, default=ROOT / "eval" / "golden")
    args = ap.parse_args()
    existing = [p for p in (OUT / "match_pairs.csv", OUT / "guide_labels.csv") if p.exists()]
    if existing:
        print(f"Etiket dosyası zaten var, üzerine yazılmadı: {', '.join(map(str, existing))}. Yeni şablon için önce taşı.", file=sys.stderr)
        sys.exit(1)
    rng = random.Random(SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    cands = candidate_pairs(args.run_dir, args.golden_dir)
    pairs = sample_pairs(cands, rng)
    write_csv(OUT / "match_pairs.csv", [{**p, "is_match": ""} for p in pairs])
    guides = sample_guides(args.run_dir, rng)
    write_csv(OUT / "guide_labels.csv", [
        {"dump_id": g.dump_id, "task_id": g.task_id, "title": g.title, "source_text": g.source_text,
         "deadline": g.deadline or "", "effort": g.effort, "first_step": g.guide.first_step,
         "steps": " | ".join(g.guide.steps), "missing_info": " | ".join(g.guide.missing_info),
         "first_step_concrete": "", "coherence": "", "relevance": "",
         "fabrication": ""}
        for g in guides
    ])
    hist = {f"{lo:.2f}-{hi:.2f}": sum(lo <= c["cosine"] < hi for c in cands) for lo, hi in [(0, 0.75), *BINS, (0.95, 1.01)]}
    print(f"candidates={len(cands)} hist={hist} pairs={len(pairs)} guides={len(guides)}")


if __name__ == "__main__":
    main()
