# rag-eval-bench

[![CI](https://github.com/antonico99/rag-eval-bench/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/antonico99/rag-eval-bench/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

A small, reproducible **retrieval benchmark for RAG systems**. It compares BM25, TF-IDF,
character n-gram TF-IDF, hybrid Reciprocal Rank Fusion (RRF) and pluggable embedding models
with standard ranking metrics, and ships a **CI regression gate** that fails the build when
retrieval quality drops.

The core runs on the Python standard library only: no API keys, no model downloads, results in about a second.

## Why

Retrieval quality caps the quality of any RAG answer, yet it is rarely measured. Changing a
chunking rule, tokenizer or embedding model can silently hurt recall. This repo treats
retrieval like code: numbers in a file, a baseline in git, and a CI check against it.

```mermaid
flowchart LR
  D[BEIR-format dataset] --> R[Retrievers]
  R --> M[Metrics: recall, MRR, nDCG]
  M --> J[results.json + RESULTS.md]
  J --> G{ragbench gate}
  B[baseline.json] --> G
  G -->|drop over tolerance| F[CI fails]
```

## Results

Dataset: `data/northwind_synth`, a synthetic HR-policy corpus (24 documents, 48 queries). Each
document has one **lexical** query that reuses its keywords and one **paraphrase** query that
deliberately avoids them ("holiday allowance" instead of "annual vacation"). Several documents
are hard negatives for each other (vacation vs. sick leave vs. public holidays).

| system | recall@1 | recall@5 | mrr@10 | ndcg@10 | search p50 (ms) |
|---|---|---|---|---|---|
| bm25 | 0.750 | 0.833 | 0.780 | 0.793 | 0.006 |
| bm25-stem | 0.729 | 0.833 | 0.779 | 0.802 | 0.009 |
| tfidf | 0.729 | 0.833 | 0.766 | 0.783 | 0.007 |
| tfidf-char | **0.792** | **0.938** | **0.860** | **0.893** | 0.058 |
| hybrid-rrf | 0.771 | **0.938** | 0.842 | 0.879 | 0.077 |

nDCG@10 by query type:

| system | lexical | paraphrase |
|---|---|---|
| bm25 | 0.943 | 0.644 |
| bm25-stem | 0.985 | 0.619 |
| tfidf | 0.943 | 0.623 |
| tfidf-char | 0.985 | 0.802 |
| hybrid-rrf | 0.985 | 0.774 |

**What this shows:** all lexical systems do well when the query reuses the document's words and
drop sharply on paraphrases. Character n-grams recover part of that gap because they match
related word forms. Hybrid fusion did not beat the best single system here.

**Caveats, stated plainly:** the dataset is small and synthetic, so differences of a few
points are within noise and should not be read as general rankings. The point of the repo is
the harness. To evaluate on real data, point `--data` at any BEIR-format dataset (for example
SciFact), and to add semantic retrieval, use the embedding option below (not exercised in CI).

## Quickstart

```bash
pip install -e ".[dev]"
ragbench run                       # writes results/results.json and results/RESULTS.md
ragbench gate                      # exit code 1 if metrics dropped vs results/baseline.json
pytest -q
```

Add a dense model (downloads weights on first use):

```bash
pip install -e ".[embeddings]"
ragbench run --systems bm25-stem,embedding:all-MiniLM-L6-v2,hybrid-embedding:all-MiniLM-L6-v2
```

Your own data: provide `corpus.jsonl` (`_id`, `title`, `text`), `queries.jsonl` (`_id`, `text`,
optional `type`) and `qrels.tsv` (`query-id`, `corpus-id`, `score`), then `ragbench run --data path/to/dir`.

## The CI gate

`.github/workflows/ci.yml` runs lint, tests, the benchmark, and then
`ragbench gate --tolerance 0.02`. It compares recall@5, MRR@10 and nDCG@10 per system against the committed
`results/baseline.json`. After an *intentional* improvement, refresh the baseline:
`ragbench run && cp results/results.json results/baseline.json`.

## Project layout

```
src/ragbench/
  retrievers/    bm25.py, tfidf.py (word and char), hybrid.py (RRF), embedding.py (pluggable)
  metrics.py     recall@k, precision@k, MRR@k, graded nDCG@k
  data.py        BEIR-format loader with validation
  runner.py      evaluation, per-query-type breakdown, latency, failure examples
  report.py      Markdown report and regression gate
  cli.py         ragbench run | gate
data/northwind_synth/   bundled demo dataset
tests/                  metrics with known values, retrievers, loader, gate, CLI
```

## Design notes

- **From-scratch retrievers** (BM25, TF-IDF, RRF) keep the project dependency-free and the maths inspectable. The tests check metric values by hand.
- **RRF is rank-based**, so fusing scores from different systems needs no normalisation or weight tuning.
- **Failure examples** are saved with every run, so you can read what went wrong instead of staring at averages.
- **Query types** make weaknesses visible (here: paraphrase robustness) rather than hiding them in one mean.

## Limitations and next steps

- Tiny synthetic dataset; add a real BEIR subset and bootstrap confidence intervals.
- Embedding models are supported but not part of the CI run.
- Retrieval only. Next: end-to-end answer evaluation (faithfulness, answer relevance) and per-call cost tracking with [llmtrace](https://github.com/antonico99/llmtrace).

## License

MIT
