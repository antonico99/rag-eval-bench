from __future__ import annotations

import math
from collections import Counter, defaultdict

from ..tokenize import tokenize
from .base import Retriever


class BM25Retriever(Retriever):
    """Okapi BM25 with an inverted index, implemented from scratch."""

    def __init__(self, k1: float = 1.5, b: float = 0.75, use_stem: bool = False,
                 name: str | None = None) -> None:
        self.k1, self.b, self.use_stem = k1, b, use_stem
        self.name = name or ("bm25-stem" if use_stem else "bm25")
        self._postings: dict[str, list[tuple[str, int]]] = {}
        self._doc_len: dict[str, int] = {}
        self._avgdl = 0.0
        self._n = 0

    def index(self, corpus: dict[str, str]) -> None:
        postings: dict[str, list[tuple[str, int]]] = defaultdict(list)
        self._doc_len = {}
        for doc_id, text in corpus.items():
            counts = Counter(tokenize(text, self.use_stem))
            self._doc_len[doc_id] = sum(counts.values())
            for term, tf in counts.items():
                postings[term].append((doc_id, tf))
        self._postings = dict(postings)
        self._n = len(corpus)
        self._avgdl = sum(self._doc_len.values()) / max(self._n, 1)

    def _idf(self, term: str) -> float:
        df = len(self._postings[term])
        return math.log(1 + (self._n - df + 0.5) / (df + 0.5))

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        scores: dict[str, float] = defaultdict(float)
        for term in set(tokenize(query, self.use_stem)):
            if term not in self._postings:
                continue
            idf = self._idf(term)
            for doc_id, tf in self._postings[term]:
                norm = 1 - self.b + self.b * self._doc_len[doc_id] / self._avgdl
                scores[doc_id] += idf * tf * (self.k1 + 1) / (tf + self.k1 * norm)
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
        return ranked[:k]
