"""Text normalisation shared by the lexical retrievers (pure Python)."""

from __future__ import annotations

import re

_TOKEN = re.compile(r"[a-z0-9]+")

STOPWORDS = frozenset(
    "a an the of to in on for and or is are was were be do does did i my me we our you your "
    "it its this that these those can how what when who which with at by from as if so there "
    "any about after before into than then".split()
)

_SUFFIXES = (("ies", "y"), ("ing", ""), ("edly", ""), ("ed", ""), ("es", ""), ("ly", ""), ("s", ""))


def stem(token: str) -> str:
    """Very crude suffix stripper (not Porter). Good enough to show the effect of stemming."""
    for suffix, replacement in _SUFFIXES:
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            if suffix == "s" and token.endswith("ss"):
                continue
            return token[: -len(suffix)] + replacement
    return token


def tokenize(text: str, use_stem: bool = False, drop_stopwords: bool = True) -> list[str]:
    tokens = _TOKEN.findall(text.lower())
    if drop_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    return [stem(t) for t in tokens] if use_stem else tokens


def char_ngrams(text: str, n_min: int = 3, n_max: int = 5) -> list[str]:
    """Character n-grams per word with boundary padding, robust to morphology and typos."""
    grams: list[str] = []
    for word in tokenize(text, drop_stopwords=True):
        padded = f" {word} "
        for n in range(n_min, n_max + 1):
            grams.extend(padded[i : i + n] for i in range(max(len(padded) - n + 1, 0)))
    return grams
