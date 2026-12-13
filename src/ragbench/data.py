"""Load datasets in BEIR layout: corpus.jsonl, queries.jsonl, qrels.tsv (or qrels/<split>.tsv)."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Dataset:
    name: str
    corpus: dict[str, str]
    queries: dict[str, str]
    qrels: dict[str, dict[str, int]]
    query_types: dict[str, str] = field(default_factory=dict)


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _find_qrels(root: Path, split: str) -> Path:
    for candidate in (root / "qrels.tsv", root / "qrels" / f"{split}.tsv"):
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"No qrels.tsv or qrels/{split}.tsv under {root}")


def load_beir(root: str | Path, split: str = "test") -> Dataset:
    root = Path(root)
    corpus = {
        row["_id"]: f"{row.get('title', '')} {row['text']}".strip()
        for row in _read_jsonl(root / "corpus.jsonl")
    }
    query_rows = _read_jsonl(root / "queries.jsonl")
    qrels: dict[str, dict[str, int]] = {}
    with _find_qrels(root, split).open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            qrels.setdefault(row["query-id"], {})[row["corpus-id"]] = int(row["score"])
    # Keep only queries that have judgements (BEIR test splits often drop the rest).
    queries = {r["_id"]: r["text"] for r in query_rows if r["_id"] in qrels}
    types = {r["_id"]: r["type"] for r in query_rows if r["_id"] in qrels and "type" in r}
    missing = {d for rel in qrels.values() for d in rel} - set(corpus)
    if missing:
        raise ValueError(f"qrels reference unknown documents: {sorted(missing)[:5]}")
    return Dataset(root.name, corpus, queries, qrels, types)
