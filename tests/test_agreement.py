import csv
import json
import random

import pytest
from sklearn.metrics import cohen_kappa_score

from eval import agreement
from eval.agreement import cohen_kappa, main, quadratic_weighted_kappa
from eval.schema import GuideScore, JudgeRecord


def test_quadratic_hand_computed():
    assert quadratic_weighted_kappa([1, 2, 3], [1, 3, 3]) == pytest.approx(0.8)


def test_cohen_hand_computed():
    assert cohen_kappa([True, True, False, False], [True, False, False, False]) == pytest.approx(0.5)


def test_perfect_agreement_is_one():
    assert quadratic_weighted_kappa([1, 2, 3, 3], [1, 2, 3, 3]) == pytest.approx(1.0)
    assert cohen_kappa([True, False], [True, False]) == pytest.approx(1.0)


@pytest.mark.parametrize("seed", range(20))
def test_matches_sklearn(seed):
    rng = random.Random(seed)
    n = rng.randint(5, 60)
    a = [rng.choice([1, 2, 3]) for _ in range(n)]
    b = [rng.choice([1, 2, 3]) for _ in range(n)]
    x = [rng.random() < 0.5 for _ in range(n)]
    y = [rng.random() < 0.5 for _ in range(n)]
    if len(set(a)) > 1 or len(set(b)) > 1:
        assert quadratic_weighted_kappa(a, b) == pytest.approx(cohen_kappa_score(a, b, weights="quadratic", labels=[1, 2, 3]), abs=1e-9)
    if len(set(x)) > 1 or len(set(y)) > 1:
        assert cohen_kappa(x, y) == pytest.approx(cohen_kappa_score(x, y), abs=1e-9)


def write_run(tmp_path, scores):
    run = tmp_path / "run"
    run.mkdir()
    with (run / "judge.jsonl").open("w", encoding="utf-8") as f:
        for i, (c, co, r, fab) in enumerate(scores, 1):
            s = GuideScore(first_step_concrete=c, coherence=co, relevance=r, fabrication=fab, fabricated_items=["x"] if fab else [])
            f.write(JudgeRecord(dump_id="d1", task_id=i, model="m", score=s).model_dump_json() + "\n")
    with (run / "guides.jsonl").open("w", encoding="utf-8") as f:
        for i in range(1, len(scores) + 1):
            f.write(json.dumps({"dump_id": "d1", "task_id": i, "guide": {"first_step": "f", "steps": ["s"]}}) + "\n")
    return run


def write_labels(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dump_id", "task_id", "title", "first_step", "steps", "first_step_concrete", "coherence", "relevance", "fabrication"])
        for i, vals in enumerate(rows, 1):
            w.writerow(["d1", i, "t", "f", "s", *vals])


def test_cli_no_labeled_rows_exits_2(tmp_path, monkeypatch, capsys):
    labels = tmp_path / "labels.csv"
    write_labels(labels, [["", "", "", ""]])
    monkeypatch.setattr(agreement, "LABELS_PATH", labels)
    run = write_run(tmp_path, [(3, 3, 3, False)])
    assert main([str(run)]) == 2


def test_cli_skips_unlabeled_and_exits_0(tmp_path, monkeypatch, capsys):
    labels = tmp_path / "labels.csv"
    rows = [[1, 1, 1, 0], [2, 2, 2, 1], [3, 3, 3, 0], [1, 2, 3, 1], ["", "", "", ""]]
    write_labels(labels, rows)
    monkeypatch.setattr(agreement, "LABELS_PATH", labels)
    run = write_run(tmp_path, [(1, 1, 1, False), (2, 2, 2, True), (3, 3, 3, False), (1, 2, 3, True), (3, 3, 3, False)])
    assert main([str(run)]) == 0
    assert "n = 4" in capsys.readouterr().out


def test_cli_low_kappa_exits_1(tmp_path, monkeypatch, capsys):
    labels = tmp_path / "labels.csv"
    write_labels(labels, [[1, 1, 1, 0], [2, 2, 2, 1], [3, 3, 3, 0], [1, 2, 3, 1]])
    monkeypatch.setattr(agreement, "LABELS_PATH", labels)
    run = write_run(tmp_path, [(3, 1, 3, True), (1, 3, 1, False), (2, 1, 2, True), (3, 3, 1, False)])
    assert main([str(run)]) == 1
    assert "UYARI" in capsys.readouterr().out


def test_cli_skips_rows_whose_guide_differs(tmp_path, monkeypatch, capsys):
    labels = tmp_path / "labels.csv"
    write_labels(labels, [[1, 1, 1, 0], [2, 2, 2, 1], [3, 3, 3, 0]])
    monkeypatch.setattr(agreement, "LABELS_PATH", labels)
    run = write_run(tmp_path, [(1, 1, 1, False), (2, 2, 2, True), (3, 3, 3, False)])
    lines = (run / "guides.jsonl").read_text(encoding="utf-8").splitlines()
    lines[2] = json.dumps({"dump_id": "d1", "task_id": 3, "guide": {"first_step": "other", "steps": ["s"]}})
    (run / "guides.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert main([str(run)]) == 0
    out = capsys.readouterr()
    assert "n = 2" in out.out
    assert "1 etiketli satırın rehberi" in out.err
