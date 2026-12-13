"""Named retrieval systems the CLI can build."""

from __future__ import annotations

from .retrievers import (
    BM25Retriever,
    EmbeddingRetriever,
    HybridRetriever,
    Retriever,
    TfidfRetriever,
)
from .retrievers.embedding import sentence_transformer_encoder

DEFAULT_SYSTEMS = ("bm25", "bm25-stem", "tfidf", "tfidf-char", "hybrid-rrf")


def build_system(name: str) -> Retriever:
    if name == "bm25":
        return BM25Retriever()
    if name == "bm25-stem":
        return BM25Retriever(use_stem=True)
    if name == "tfidf":
        return TfidfRetriever("word")
    if name == "tfidf-char":
        return TfidfRetriever("char")
    if name == "hybrid-rrf":  # lexical (stemmed BM25) + character n-gram TF-IDF
        return HybridRetriever([BM25Retriever(use_stem=True), TfidfRetriever("char")])
    if name.startswith("embedding:"):
        model = name.split(":", 1)[1]
        return EmbeddingRetriever(sentence_transformer_encoder(model), name=name)
    if name.startswith("hybrid-embedding:"):
        model = name.split(":", 1)[1]
        dense = EmbeddingRetriever(sentence_transformer_encoder(model), name=f"embedding:{model}")
        return HybridRetriever([BM25Retriever(use_stem=True), dense], name=name)
    raise ValueError(f"Unknown system: {name!r}")
