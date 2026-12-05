import json
import sys

import numpy as np
import pytest

from eval import label_sheets
from eval.schema import GoldenDump
from planner.config import ROOT


def one_hot_embedder():
    vocab: dict[str, int] = {}

    def embed(titles):
        for t in titles:
            vocab.setdefault(t, len(vocab))
        out = np.zeros((len(titles), 64))
        for i, t in enumerate(titles):
            out[i, vocab[t]] = 1.0
        return out

    return embed


def test_candidates_are_greedy_one_to_one(tmp_path):
    g = GoldenDump.model_validate_json((ROOT / "eval" / "golden" / "dump_01.json").read_text(encoding="utf-8"))
    pred = [t.model_dump(mode="json", exclude={"deadline"}) for t in g.tasks[:3]]
    pred.append({**pred[0], "id": 99, "title": "Tamamen alakasız iş"})
    run = tmp_path / "run"
    run.mkdir()
    (run / "extractions.jsonl").write_text(json.dumps({"dump_id": g.id, "tasks": pred}, ensure_ascii=False) + "\n", encoding="utf-8")
    cands = label_sheets.candidate_pairs(run, ROOT / "eval" / "golden", one_hot_embedder())
    assert len(cands) == min(len(pred), len(g.tasks))
    assert len({c["pred_title"] for c in cands}) == len(cands)
    assert len({c["gold_title"] for c in cands}) == len(cands)
    exact = [c for c in cands if c["cosine"] == 1.0]
    assert sorted(c["pred_title"] for c in exact) == sorted(t["title"] for t in pred[:3])


def test_main_refuses_to_overwrite_labels(tmp_path, monkeypatch):
    existing = tmp_path / "match_pairs.csv"
    existing.write_text("dump_id,pred_title,gold_title,cosine,is_match\nd,a,b,0.9,1\n", encoding="utf-8")
    monkeypatch.setattr(label_sheets, "OUT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["label_sheets", str(tmp_path / "run")])
    with pytest.raises(SystemExit) as exc:
        label_sheets.main()
    assert exc.value.code == 1
    assert existing.read_text(encoding="utf-8").endswith("0.9,1\n")
