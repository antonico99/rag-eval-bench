import json
import math
from pathlib import Path

import pytest

from ragbench.cli import main
from ragbench.data import load_beir
from ragbench.metrics import mrr_at_k, ndcg_at_k, precision_at_k, recall_at_k
from ragbench.report import gate, to_markdown
from ragbench.retrievers import (
    BM25Retriever,
    EmbeddingRetriever,
    HybridRetriever,
    TfidfRetriever,
    reciprocal_rank_fusion,
)
from ragbench.runner import run_benchmark
from ragbench.tokenize import char_ngrams, stem, tokenize

CORPUS = {
    "a": "paid vacation days per year",
    "b": "doctor certificate for sick leave",
    "c": "laptop replacement every four years",
}
DATA_DIR = str(Path(__file__).resolve().parents[1] / "data" / "northwind_synth")


# --- tokenisation ---------------------------------------------------------
def test_tokenize_and_stem():
    assert tokenize("The Laptops, are REPLACED!") == ["laptops", "replaced"]
    assert tokenize("Laptops replaced", use_stem=True) == ["laptop", "replac"]
    assert stem("access") == "access" and stem("policies") == "policy"
    assert {" va", "vac", "acat"} <= set(char_ngrams("vacation"))


# --- metrics --------------------------------------------------------------
def test_metrics_known_values():
    ranked, rel = ["x", "b", "a", "y"], {"a": 1, "b": 1}
    assert recall_at_k(ranked, rel, 2) == 0.5
    assert precision_at_k(ranked, rel, 2) == 0.5
    assert mrr_at_k(ranked, rel, 4) == 0.5
    expected = (1 / math.log2(3) + 1 / math.log2(4)) / (1 + 1 / math.log2(3))
    assert ndcg_at_k(ranked, rel, 4) == pytest.approx(expected)


def test_metrics_edge_cases():
    assert recall_at_k([], {"a": 1}, 5) == 0.0
    assert recall_at_k(["a"], {}, 5) == 0.0
    assert ndcg_at_k(["a"], {"a": 1}, 1) == 1.0
    assert mrr_at_k(["z"], {"a": 1}, 10) == 0.0


def test_graded_ndcg_prefers_better_ordering():
    rel = {"hi": 3, "lo": 1}
    assert ndcg_at_k(["hi", "lo"], rel, 2) > ndcg_at_k(["lo", "hi"], rel, 2)


# --- retrievers -----------------------------------------------------------
@pytest.mark.parametrize("r", [BM25Retriever(), BM25Retriever(use_stem=True),
                               TfidfRetriever("word"), TfidfRetriever("char")])
def test_lexical_retrievers_rank_obvious_match_first(r):
    r.index(CORPUS)
    assert r.search("sick leave doctor", 3)[0][0] == "b"
    assert r.search("zzzz qqqq", 3) == []


def test_stemming_bridges_word_forms():
    plain, stemmed = BM25Retriever(), BM25Retriever(use_stem=True)
    for r in (plain, stemmed):
        r.index(CORPUS)
    assert plain.search("replace laptops", 1) == []
    assert stemmed.search("replace laptops", 1)[0][0] == "c"


def test_tfidf_char_handles_typos():
    r = TfidfRetriever("char")
    r.index(CORPUS)
    assert r.search("vacaton", 1)[0][0] == "a"


def test_rrf_fuses_and_is_deterministic():
    fused = reciprocal_rank_fusion([[("a", 1), ("b", 0.5)], [("b", 1), ("c", 0.5)]])
    assert fused[0][0] == "b"
    assert fused == reciprocal_rank_fusion([[("a", 1), ("b", 0.5)], [("b", 1), ("c", 0.5)]])


def test_hybrid_combines_retrievers():
    h = HybridRetriever([BM25Retriever(), TfidfRetriever("char")])
    h.index(CORPUS)
    assert h.search("sick leave doctor", 2)[0][0] == "b"
    with pytest.raises(ValueError):
        HybridRetriever([])


def test_embedding_retriever_with_fake_encoder():
    np = pytest.importorskip("numpy")
    vocab = sorted({w for t in CORPUS.values() for w in t.split()})

    def encode(texts):
        return np.array([[t.split().count(w) for w in vocab] for t in texts], dtype=float)

    r = EmbeddingRetriever(encode)
    r.index(CORPUS)
    assert r.search("laptop replacement", 1)[0][0] == "c"


# --- data, runner, report -------------------------------------------------
def test_load_bundled_dataset():
    d = load_beir(DATA_DIR)
    assert len(d.corpus) == 24 and len(d.queries) == 48
    assert set(d.query_types.values()) == {"lexical", "paraphrase"}


def test_loader_rejects_unknown_doc_in_qrels(tmp_path):
    (tmp_path / "corpus.jsonl").write_text(json.dumps({"_id": "a", "text": "x"}) + "\n")
    (tmp_path / "queries.jsonl").write_text(json.dumps({"_id": "q", "text": "x"}) + "\n")
    (tmp_path / "qrels.tsv").write_text("query-id\tcorpus-id\tscore\nq\tmissing\t1\n")
    with pytest.raises(ValueError, match="unknown documents"):
        load_beir(tmp_path)


def test_bundled_benchmark_sanity_floor():
    results = run_benchmark([BM25Retriever(use_stem=True), TfidfRetriever("char")],
                            load_beir(DATA_DIR))
    for system in results["systems"].values():
        assert system["metrics"]["ndcg@10"] > 0.6
        assert 0 <= system["metrics"]["recall@5"] <= 1
    assert "nDCG@10 by query type" in to_markdown(results)


def test_gate_detects_regression():
    base = {"systems": {"s": {"metrics": {"recall@5": 0.9, "mrr@10": 0.8, "ndcg@10": 0.85}}}}
    ok = {"systems": {"s": {"metrics": {"recall@5": 0.89, "mrr@10": 0.8, "ndcg@10": 0.85}}}}
    bad = {"systems": {"s": {"metrics": {"recall@5": 0.7, "mrr@10": 0.8, "ndcg@10": 0.85}}}}
    assert gate(ok, base, 0.02) == []
    assert len(gate(bad, base, 0.02)) == 1
    assert gate({"systems": {}}, base)[0].endswith("missing from results")


def test_cli_run_then_gate(tmp_path, capsys):
    out = tmp_path / "out"
    assert main(["run", "--data", DATA_DIR, "--systems", "bm25,tfidf-char",
                 "--out", str(out)]) == 0
    assert (out / "results.json").exists() and (out / "RESULTS.md").exists()
    capsys.readouterr()
    args = ["gate", "--results", str(out / "results.json"), "--baseline", str(out / "results.json")]
    assert main(args) == 0
    # Degrade the results and make sure the gate fails.
    data = json.loads((out / "results.json").read_text())
    data["systems"]["bm25"]["metrics"]["ndcg@10"] -= 0.5
    (out / "worse.json").write_text(json.dumps(data))
    assert main(["gate", "--results", str(out / "worse.json"),
                 "--baseline", str(out / "results.json")]) == 1
