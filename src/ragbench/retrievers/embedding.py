"""Dense retrieval over any ``encode(list[str]) -> 2D array`` callable (needs numpy)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .base import Retriever


class EmbeddingRetriever(Retriever):
    """Cosine-similarity search with brute-force matrix product (fine up to ~1e5 docs)."""

    def __init__(self, encode: Callable[[list[str]], Any], name: str = "embedding") -> None:
        self.encode, self.name = encode, name
        self._ids: list[str] = []
        self._matrix: Any = None

    @staticmethod
    def _normalise(x: Any) -> Any:
        import numpy as np

        x = np.asarray(x, dtype="float32")
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        return x / np.where(norms == 0, 1.0, norms)

    def index(self, corpus: dict[str, str]) -> None:
        self._ids = list(corpus)
        self._matrix = self._normalise(self.encode([corpus[i] for i in self._ids]))

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        import numpy as np

        q = self._normalise(self.encode([query]))[0]
        scores = self._matrix @ q
        top = np.argsort(-scores, kind="stable")[:k]
        return [(self._ids[i], float(scores[i])) for i in top]


def sentence_transformer_encoder(model_name: str) -> Callable[[list[str]], Any]:
    """Wrap a sentence-transformers model. Downloads weights on first use."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("Install extras first: pip install -e '.[embeddings]'") from exc
    model = SentenceTransformer(model_name)
    return lambda texts: model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
