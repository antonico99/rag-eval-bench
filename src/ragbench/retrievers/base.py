from __future__ import annotations

from abc import ABC, abstractmethod


class Retriever(ABC):
    """Index a corpus once, then return ranked ``(doc_id, score)`` pairs for a query."""

    name: str = "retriever"

    @abstractmethod
    def index(self, corpus: dict[str, str]) -> None: ...

    @abstractmethod
    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]: ...
