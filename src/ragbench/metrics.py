"""Standard ranking metrics. ``relevant`` maps doc id to a graded relevance (>0 is relevant)."""

from __future__ import annotations

import math


def _rel_ids(relevant: dict[str, int]) -> set[str]:
    return {d for d, g in relevant.items() if g > 0}


def recall_at_k(ranked: list[str], relevant: dict[str, int], k: int) -> float:
    rel = _rel_ids(relevant)
    return len(rel & set(ranked[:k])) / len(rel) if rel else 0.0


def precision_at_k(ranked: list[str], relevant: dict[str, int], k: int) -> float:
    rel = _rel_ids(relevant)
    return len(rel & set(ranked[:k])) / k if k else 0.0


def mrr_at_k(ranked: list[str], relevant: dict[str, int], k: int) -> float:
    rel = _rel_ids(relevant)
    for rank, doc_id in enumerate(ranked[:k], start=1):
        if doc_id in rel:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked: list[str], relevant: dict[str, int], k: int) -> float:
    def dcg(gains: list[int]) -> float:
        return sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(gains))

    gains = [max(relevant.get(d, 0), 0) for d in ranked[:k]]
    ideal = sorted((g for g in relevant.values() if g > 0), reverse=True)[:k]
    return dcg(gains) / dcg(ideal) if ideal else 0.0


METRICS = {
    "recall": recall_at_k,
    "mrr": mrr_at_k,
    "ndcg": ndcg_at_k,
}
