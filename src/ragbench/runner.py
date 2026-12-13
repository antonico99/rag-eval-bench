"""Run retrievers over a dataset and aggregate metrics, latency and failures."""

from __future__ import annotations

import statistics
import time
from collections import defaultdict
from typing import Any

from .data import Dataset
from .metrics import METRICS
from .retrievers import Retriever

DEFAULT_KS = (1, 3, 5, 10)


def _percentile(values: list[float], q: float) -> float:
    xs = sorted(values)
    if not xs:
        return 0.0
    pos = (len(xs) - 1) * q / 100
    lo, hi = int(pos), min(int(pos) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def _mean_metrics(rows: list[dict[str, float]]) -> dict[str, float]:
    keys = rows[0].keys() if rows else []
    return {k: round(statistics.fmean(r[k] for r in rows), 4) for k in keys}


def evaluate(retriever: Retriever, data: Dataset, ks: tuple[int, ...] = DEFAULT_KS,
             max_failures: int = 10) -> dict[str, Any]:
    """Evaluate one retriever. Returns metrics, per-query-type metrics, latency and failures."""
    t0 = time.perf_counter()
    retriever.index(data.corpus)
    index_ms = (time.perf_counter() - t0) * 1000

    depth = max(ks)
    per_query: dict[str, dict[str, float]] = {}
    search_ms: list[float] = []
    failures: list[dict[str, Any]] = []
    for qid, text in data.queries.items():
        t = time.perf_counter()
        ranked = [doc_id for doc_id, _ in retriever.search(text, depth)]
        search_ms.append((time.perf_counter() - t) * 1000)
        rel = data.qrels[qid]
        per_query[qid] = {
            f"{name}@{k}": fn(ranked, rel, k) for name, fn in METRICS.items() for k in ks
        }
        if per_query[qid][f"recall@{ks[-1]}"] == 0 or per_query[qid]["mrr@" + str(ks[-1])] < 0.5:
            failures.append({"query_id": qid, "query": text, "relevant": sorted(rel),
                             "top3": ranked[:3], "type": data.query_types.get(qid)})

    by_type: dict[str, list[dict[str, float]]] = defaultdict(list)
    for qid, row in per_query.items():
        by_type[data.query_types.get(qid, "all")].append(row)

    return {
        "metrics": _mean_metrics(list(per_query.values())),
        "by_type": {t: _mean_metrics(rows) for t, rows in sorted(by_type.items())},
        "latency_ms": {
            "index": round(index_ms, 2),
            "search_p50": round(_percentile(search_ms, 50), 3),
            "search_p95": round(_percentile(search_ms, 95), 3),
        },
        "failures": failures[:max_failures],
    }


def run_benchmark(systems: list[Retriever], data: Dataset,
                  ks: tuple[int, ...] = DEFAULT_KS) -> dict[str, Any]:
    return {
        "dataset": {"name": data.name, "docs": len(data.corpus), "queries": len(data.queries)},
        "ks": list(ks),
        "systems": {s.name: evaluate(s, data, ks) for s in systems},
    }
