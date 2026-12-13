from __future__ import annotations

from collections import defaultdict

from .base import Retriever


def reciprocal_rank_fusion(
    rankings: list[list[tuple[str, float]]], k_rrf: int = 60
) -> list[tuple[str, float]]:
    """Fuse ranked lists: score(d) = sum over lists of 1 / (k_rrf + rank)."""
    fused: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, (doc_id, _) in enumerate(ranking, start=1):
            fused[doc_id] += 1.0 / (k_rrf + rank)
    return sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))


class HybridRetriever(Retriever):
    """Reciprocal Rank Fusion over several retrievers (rank-based, so scales never need tuning)."""

    def __init__(self, retrievers: list[Retriever], k_rrf: int = 60, depth: int = 50,
                 name: str = "hybrid-rrf") -> None:
        if not retrievers:
            raise ValueError("need at least one retriever")
        self.retrievers, self.k_rrf, self.depth, self.name = retrievers, k_rrf, depth, name

    def index(self, corpus: dict[str, str]) -> None:
        for r in self.retrievers:
            r.index(corpus)

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        depth = max(self.depth, k)
        rankings = [r.search(query, depth) for r in self.retrievers]
        return reciprocal_rank_fusion(rankings, self.k_rrf)[:k]
