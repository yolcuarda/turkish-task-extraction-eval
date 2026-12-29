import numpy as np

from planner.config import settings

_model = None


def embed(texts: list[str], prefix: str) -> np.ndarray:
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer

        try:
            _model = SentenceTransformer(settings.eval.embed_model, device="cpu", local_files_only=True)
        except OSError:
            _model = SentenceTransformer(settings.eval.embed_model, device="cpu")
    vecs = _model.encode([prefix + t for t in texts], normalize_embeddings=True, convert_to_numpy=True)
    return np.asarray(vecs, dtype=np.float64)
