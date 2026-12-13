from __future__ import annotations

import math
from collections import Counter, defaultdict

from ..tokenize import char_ngrams, tokenize
from .base import Retriever


class TfidfRetriever(Retriever):
    """Cosine similarity over sublinear TF-IDF vectors, using words or character n-grams."""

    def __init__(self, analyzer: str = "word", use_stem: bool = False,
                 name: str | None = None) -> None:
        if analyzer not in {"word", "char"}:
            raise ValueError("analyzer must be 'word' or 'char'")
        self.analyzer, self.use_stem = analyzer, use_stem
        self.name = name or ("tfidf-char" if analyzer == "char" else "tfidf")
        self._idf: dict[str, float] = {}
        self._postings: dict[str, list[tuple[str, float]]] = {}

    def _terms(self, text: str) -> list[str]:
        if self.analyzer == "char":
            return char_ngrams(text)
        return tokenize(text, self.use_stem)

    def _vector(self, text: str) -> dict[str, float]:
        counts = Counter(t for t in self._terms(text) if t in self._idf)
        vec = {t: (1 + math.log(tf)) * self._idf[t] for t, tf in counts.items()}
        norm = math.sqrt(sum(w * w for w in vec.values())) or 1.0
        return {t: w / norm for t, w in vec.items()}

    def index(self, corpus: dict[str, str]) -> None:
        term_lists = {doc_id: self._terms(text) for doc_id, text in corpus.items()}
        df: Counter[str] = Counter()
        for terms in term_lists.values():
            df.update(set(terms))
        n = len(corpus)
        self._idf = {t: math.log((1 + n) / (1 + c)) + 1 for t, c in df.items()}
        postings: dict[str, list[tuple[str, float]]] = defaultdict(list)
        for doc_id, text in corpus.items():
            for term, weight in self._vector(text).items():
                postings[term].append((doc_id, weight))
        self._postings = dict(postings)

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        scores: dict[str, float] = defaultdict(float)
        for term, q_weight in self._vector(query).items():
            for doc_id, d_weight in self._postings.get(term, ()):
                scores[doc_id] += q_weight * d_weight
        return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
