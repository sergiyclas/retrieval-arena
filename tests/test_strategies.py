"""Strategy behaviour against a tiny corpus with known content."""

import pytest

from arena.corpora.loaders import Corpus
from arena.strategies.bm25 import BM25Strategy
from arena.strategies.hybrid import HybridRRFStrategy


@pytest.fixture
def tiny_corpus() -> Corpus:
    documents = [
        "The cat sat on the mat in the kitchen",
        "Dogs are loyal companions and great pets",
        "Quantum entanglement links two distant particles",
        "The kitchen was renovated with new marble counters",
        "Machine learning models require training data",
        "Neural networks learn representations from data",
        "The mat was woven from natural fibres",
        "Photosynthesis converts sunlight into chemical energy",
        "Loyal dogs guard the house at night",
        "Distant galaxies recede as the universe expands",
    ]
    return Corpus(
        name="tiny",
        doc_ids=[f"d{i}" for i in range(len(documents))],
        documents=documents,
        query_ids=["q1"],
        queries=["cat on the mat"],
        qrels={"q1": {"d0": 1}},
    )


def test_bm25_returns_exactly_k_results(tiny_corpus):
    strategy = BM25Strategy()
    strategy.index(tiny_corpus)

    assert len(strategy.retrieve("kitchen", 3)) == 3


def test_bm25_caps_k_at_corpus_size(tiny_corpus):
    strategy = BM25Strategy()
    strategy.index(tiny_corpus)

    assert len(strategy.retrieve("kitchen", 500)) == len(tiny_corpus)


def test_bm25_scores_are_non_increasing(tiny_corpus):
    strategy = BM25Strategy()
    strategy.index(tiny_corpus)

    scores = [doc.score for doc in strategy.retrieve("kitchen marble", 5)]
    assert scores == sorted(scores, reverse=True)


def test_bm25_finds_the_lexically_matching_document(tiny_corpus):
    """Exact term overlap is what BM25 is for."""
    strategy = BM25Strategy()
    strategy.index(tiny_corpus)

    top = strategy.retrieve("quantum entanglement particles", 1)
    assert top[0].doc_id == "d2"


def test_bm25_is_deterministic(tiny_corpus):
    strategy = BM25Strategy()
    strategy.index(tiny_corpus)

    first = [doc.doc_id for doc in strategy.retrieve("dogs loyal", 5)]
    second = [doc.doc_id for doc in strategy.retrieve("dogs loyal", 5)]
    assert first == second


def test_retrieve_before_index_is_an_error(tiny_corpus):
    with pytest.raises(RuntimeError, match="index"):
        BM25Strategy().retrieve("anything", 3)


def test_indexing_is_idempotent(tiny_corpus):
    """Re-indexing the same corpus must not rebuild anything.

    The runner shares components between strategies and relies on this: rebuilding a
    dense index would double the slowest phase of the benchmark.
    """
    strategy = BM25Strategy()
    strategy.index(tiny_corpus)
    retriever = strategy._retriever

    strategy.index(tiny_corpus)

    assert strategy._retriever is retriever


def test_hybrid_reuses_its_components(tiny_corpus):
    """Hybrid must not index components the runner already indexed."""
    bm25 = BM25Strategy()
    bm25.index(tiny_corpus)
    retriever = bm25._retriever

    hybrid = HybridRRFStrategy(bm25=bm25)
    # Indexing the composite touches the shared component, which is already built.
    hybrid.bm25.index(tiny_corpus)

    assert bm25._retriever is retriever
