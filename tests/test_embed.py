import sys
from types import SimpleNamespace

import numpy as np
import pytest

import planner.embed


@pytest.mark.parametrize(("cached", "loads"), [(True, [True]), (False, [True, False])])
def test_model_is_downloaded_only_when_it_is_not_on_disk(monkeypatch, cached, loads):
    seen = []

    def load(name, device, local_files_only=False):
        seen.append(local_files_only)
        if local_files_only and not cached:
            raise OSError("not on disk")
        return SimpleNamespace(encode=lambda texts, **kwargs: np.ones((len(texts), 2)))

    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=load))
    monkeypatch.setattr(planner.embed, "_model", None)
    assert planner.embed.embed(["a"], "query: ").shape == (1, 2)
    assert seen == loads
