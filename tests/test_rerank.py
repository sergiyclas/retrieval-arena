"""Two-stage reranking, with the cross-encoder replaced by a stub.

The point of these tests is the ordering contract, not the model: the head must be
reordered by the reranker, and the tail must keep its first-stage order below it.
"""

import pytest

from arena.corpora.loaders import Corpus
from arena.strategies.base import BaseStrategy, ScoredDoc
from arena.strategies.rerank import DenseRerankStrategy


class StubDense(BaseStrategy):
    """First stage that returns documents in a fixed order."""

    name = "stub-dense"

    def __init__(self, doc_ids: list[str]) -> None:
        super().__init__()
        self.doc_ids = doc_ids

    def retrieve(self, query: str, k: int) -> list[ScoredDoc]:
        return [
            ScoredDoc(doc_id, 1.0 - i * 0.01) for i, doc_id in enumerate(self.doc_ids[:k])
        ]


class StubReranker:
    """Scores a pair by the trailing number in the document text, so order is known."""

    def predict(self, pairs, show_progress_bar=False):
        return [float(text.split("-")[-1]) for _, text in pairs]


@pytest.fixture
def strategy():
    doc_ids = [f"d{i}" for i in range(10)]
    corpus = Corpus(
        name="tiny",
        doc_ids=doc_ids,
        # Reversed scores: the stub reranker prefers the documents the stub dense
        # strategy ranked last, so a change in order is unmistakable.
        documents=[f"doc-{9 - i}" for i in range(10)],
        query_ids=["q1"],
        queries=["query"],
        qrels={"q1": {"d9": 1}},
    )
    strategy = DenseRerankStrategy(dense=StubDense(doc_ids), rerank_depth=3)
    strategy.index(corpus)
    strategy._reranker = StubReranker()
    return strategy


def test_head_is_reordered_by_the_reranker(strategy):
    """The first three documents come back in the reranker's preferred order."""
    results = strategy.retrieve("query", 3)

    assert [doc.doc_id for doc in results] == ["d0", "d1", "d2"]


def test_tail_keeps_the_first_stage_order(strategy):
    """Documents below the rerank depth are not reordered, only appended."""
    results = strategy.retrieve("query", 10)

    assert [doc.doc_id for doc in results[3:]] == [f"d{i}" for i in range(3, 10)]


def test_tail_scores_stay_below_the_head(strategy):
    """Scores must remain monotonically non-increasing across the whole list."""
    scores = [doc.score for doc in strategy.retrieve("query", 10)]

    assert scores == sorted(scores, reverse=True)


def test_result_length_respects_k(strategy):
    assert len(strategy.retrieve("query", 5)) == 5


def test_empty_first_stage_returns_nothing():
    corpus = Corpus(
        name="empty", doc_ids=[], documents=[], query_ids=[], queries=[], qrels={}
    )
    strategy = DenseRerankStrategy(dense=StubDense([]))
    strategy.index(corpus)

    assert strategy.retrieve("query", 5) == []
