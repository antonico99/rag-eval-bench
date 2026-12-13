# Results on `northwind_synth`

24 documents, 48 queries. Higher is better; best per column in bold.

| system | recall@1 | recall@5 | mrr@10 | ndcg@10 | search p50 (ms) |
|---|---|---|---|---|---|
| bm25 | 0.750 | 0.833 | 0.780 | 0.793 | 0.006 |
| bm25-stem | 0.729 | 0.833 | 0.779 | 0.802 | 0.008 |
| tfidf | 0.729 | 0.833 | 0.766 | 0.783 | 0.007 |
| tfidf-char | **0.792** | **0.938** | **0.860** | **0.893** | 0.047 |
| hybrid-rrf | 0.771 | **0.938** | 0.842 | 0.879 | 0.063 |

## nDCG@10 by query type

| system | lexical | paraphrase |
|---|---|---|
| bm25 | 0.943 | 0.644 |
| bm25-stem | 0.985 | 0.619 |
| tfidf | 0.943 | 0.623 |
| tfidf-char | 0.985 | 0.802 |
| hybrid-rrf | 0.985 | 0.774 |

## Example failures (first system with any)

`bm25`:
- [lexical] "How often is my laptop replaced?" expected ['d06'], got ['d19']
- [paraphrase] "What do I need to move up to a more senior position?" expected ['d08'], got ['d14', 'd20', 'd23']
- [paraphrase] "When do pay raises get decided each year?" expected ['d09'], got ['d11', 'd02', 'd01']
- [paraphrase] "Retirement savings: when am I signed up automatically?" expected ['d10'], got ['d20', 'd23', 'd04']
- [paraphrase] "Will the company pay for me to attend a conference, and what if I quit soon afterwards?" expected ['d11'], got ['d02', 'd09', 'd10']
