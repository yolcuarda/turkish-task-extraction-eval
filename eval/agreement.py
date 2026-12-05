import argparse
import csv
import json
import sys
from pathlib import Path

from eval.schema import JudgeRecord
from planner.config import ROOT

LABELS_PATH = ROOT / "eval" / "human_labels" / "guide_labels.csv"
THRESHOLD = 0.6
ORDINAL = ("first_step_concrete", "coherence", "relevance")
TRUE_VALUES = {"1", "true", "evet", "yes", "var"}
FALSE_VALUES = {"0", "false", "hayır", "hayir", "no", "yok"}


def kappa(a: list[int], b: list[int], categories: list[int], quadratic: bool) -> float:
    k = len(categories)
    idx = {c: i for i, c in enumerate(categories)}
    n = len(a)
    observed = [[0.0] * k for _ in range(k)]
    for x, y in zip(a, b):
        observed[idx[x]][idx[y]] += 1
    row = [sum(r) for r in observed]
    col = [sum(observed[i][j] for i in range(k)) for j in range(k)]
    num = den = 0.0
    for i in range(k):
        for j in range(k):
            w = ((i - j) / (k - 1)) ** 2 if quadratic else float(i != j)
            num += w * observed[i][j]
            den += w * row[i] * col[j] / n
    return 1.0 if den == 0 else 1.0 - num / den


def quadratic_weighted_kappa(a: list[int], b: list[int], categories: list[int] = [1, 2, 3]) -> float:
    return kappa(a, b, categories, True)


def cohen_kappa(a: list[bool], b: list[bool]) -> float:
    return kappa([int(x) for x in a], [int(x) for x in b], [0, 1], False)


def parse_bool(value: str) -> bool | None:
    v = value.strip().casefold()
    if v in TRUE_VALUES:
        return True
    if v in FALSE_VALUES:
        return False
    return None


def load_pairs(run_dir: Path, labels_path: Path | None = None) -> tuple[list[tuple[dict, JudgeRecord]], int]:
    judged = {}
    for line in (run_dir / "judge.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = JudgeRecord.model_validate_json(line)
            judged[(r.dump_id, r.task_id)] = r
    guides = {}
    for line in (run_dir / "guides.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            g = json.loads(line)
            guides[(g["dump_id"], g["task_id"])] = (g["guide"]["first_step"], " | ".join(g["guide"]["steps"]))
    pairs = []
    mismatched = 0
    with (labels_path or LABELS_PATH).open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            key = (row["dump_id"].strip(), int(row["task_id"]))
            if key not in judged:
                continue
            if any(not row[c].strip() for c in ORDINAL) or parse_bool(row["fabrication"]) is None:
                continue
            if guides.get(key) != (row["first_step"], row["steps"]):
                mismatched += 1
                continue
            pairs.append((row, judged[key]))
    return pairs, mismatched


def compute(pairs: list[tuple[dict, JudgeRecord]]) -> dict[str, float]:
    result = {}
    for c in ORDINAL:
        human = [int(row[c]) for row, _ in pairs]
        judge = [getattr(j.score, c) for _, j in pairs]
        result[c] = quadratic_weighted_kappa(human, judge)
    result["fabrication"] = cohen_kappa(
        [parse_bool(row["fabrication"]) for row, _ in pairs], [j.score.fabrication for _, j in pairs]
    )
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="eval.agreement")
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args(argv)
    for name in ("judge.jsonl", "guides.jsonl"):
        if not (args.run_dir / name).exists():
            print(f"{args.run_dir / name} bulunamadı; önce eval.run_eval / eval.judge çalıştır.", file=sys.stderr)
            return 1
    if not LABELS_PATH.exists():
        print(f"{LABELS_PATH} bulunamadı; etiketli satır yok.")
        return 2
    pairs, mismatched = load_pairs(args.run_dir)
    if mismatched:
        print(f"UYARI: {mismatched} etiketli satırın rehberi bu koşudakinden farklı, atlandı (etiketler başka koşuya ait olabilir).", file=sys.stderr)
    if not pairs:
        print("Etiketli satır yok; guide_labels.csv dosyasını doldur.")
        return 2
    result = compute(pairs)
    print(f"n = {len(pairs)}")
    for name, value in result.items():
        print(f"{name}: kappa = {value:.3f}")
    low = [n for n, v in result.items() if v < THRESHOLD]
    if low:
        print(f"UYARI: kappa < {THRESHOLD}: {', '.join(low)}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
