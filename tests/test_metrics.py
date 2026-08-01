"""Metrics verified against values computed by hand.

This is the most important test file in the project: every number in the published
table is only trustworthy if the measurement code is trustworthy. The expected values
below are derived on paper from the metric definitions, not copied from the output.
"""

import math

import pytest

from arena.metrics.retrieval import aggregate, per_query_scores
from arena.strategies.base import ScoredDoc


def docs(*doc_ids: str) -> list[ScoredDoc]:
    """Ranked list with descending scores, so rank order equals argument order."""
    return [ScoredDoc(doc_id, 1.0 - i * 0.01) for i, doc_id in enumerate(doc_ids)]


def test_perfect_ranking_scores_one():
    """One relevant document at rank 1: every metric is at its maximum."""
    qrels = {"q1": {"d1": 1}}
    results = {"q1": docs("d1", "d2", "d3")}

    scores = aggregate(per_query_scores(qrels, results))

    assert scores["nDCG@10"] == pytest.approx(1.0)
    assert scores["MRR@10"] == pytest.approx(1.0)
    assert scores["Recall@50"] == pytest.approx(1.0)
    # One relevant document out of the five positions P@5 looks at.
    assert scores["P@5"] == pytest.approx(0.2)


def test_reciprocal_rank_is_one_over_rank():
    """The single relevant document sits at rank 3, so MRR is 1/3."""
    qrels = {"q1": {"d3": 1}}
    results = {"q1": docs("d1", "d2", "d3", "d4")}

    scores = aggregate(per_query_scores(qrels, results))

    assert scores["MRR@10"] == pytest.approx(1 / 3)


def test_ndcg_with_one_relevant_document_at_rank_two():
    """nDCG@10 = DCG / IDCG.

    DCG  = 1 / log2(2 + 1) = 1 / log2(3), because the relevant document is at rank 2.
    IDCG = 1 / log2(1 + 1) = 1, the same document ranked first.
    """
    qrels = {"q1": {"d2": 1}}
    results = {"q1": docs("d1", "d2", "d3")}

    scores = aggregate(per_query_scores(qrels, results))

    expected = (1 / math.log2(3)) / 1.0
    assert scores["nDCG@10"] == pytest.approx(expected, abs=1e-6)


def test_ndcg_with_graded_relevance_uses_linear_gain():
    """Graded judgements use gain = grade, the trec_eval convention.

    This is worth pinning down: the other common definition uses an exponential gain
    (2^grade - 1) and gives a different number on the same data. `ir_measures` follows
    trec_eval, so a graded run must be read with the linear formula.

    Ranking: d1 (grade 1), d2 (grade 2).
      DCG  = 1/log2(1 + 1) + 2/log2(2 + 1) = 1 + 2/log2(3)
    The ideal ranking puts the grade-2 document first:
      IDCG = 2/log2(2) + 1/log2(3) = 2 + 1/log2(3)
    """
    qrels = {"q1": {"d1": 1, "d2": 2}}
    results = {"q1": docs("d1", "d2")}

    scores = aggregate(per_query_scores(qrels, results))

    dcg = 1.0 + 2.0 / math.log2(3)
    idcg = 2.0 + 1.0 / math.log2(3)
    assert scores["nDCG@10"] == pytest.approx(dcg / idcg, abs=1e-6)

    # Guard against a silent switch to the exponential convention.
    exponential_dcg = 1.0 + 3.0 / math.log2(3)
    exponential_idcg = 3.0 + 1.0 / math.log2(3)
    assert scores["nDCG@10"] != pytest.approx(
        exponential_dcg / exponential_idcg, abs=1e-6
    )


def test_recall_counts_relevant_documents_found():
    """Two of the three relevant documents are retrieved: recall is 2/3."""
    qrels = {"q1": {"d1": 1, "d2": 1, "d9": 1}}
    results = {"q1": docs("d1", "d2", "d3")}

    scores = aggregate(per_query_scores(qrels, results))

    assert scores["Recall@50"] == pytest.approx(2 / 3)


def test_zero_grade_judgements_are_not_relevant():
    """A judged-but-irrelevant document (grade 0) must not count as a hit."""
    qrels = {"q1": {"d1": 0, "d2": 1}}
    results = {"q1": docs("d1", "d3", "d4")}

    scores = aggregate(per_query_scores(qrels, results))

    assert scores["Recall@50"] == pytest.approx(0.0)
    assert scores["MRR@10"] == pytest.approx(0.0)


def test_scores_average_across_queries():
    """The reported number is the mean over queries, not over hits."""
    qrels = {"q1": {"d1": 1}, "q2": {"d2": 1}}
    results = {
        "q1": docs("d1", "d9"),  # relevant at rank 1, MRR 1.0
        "q2": docs("d9", "d2"),  # relevant at rank 2, MRR 0.5
    }

    per_query = per_query_scores(qrels, results)
    scores = aggregate(per_query)

    assert per_query["MRR@10"]["q1"] == pytest.approx(1.0)
    assert per_query["MRR@10"]["q2"] == pytest.approx(0.5)
    assert scores["MRR@10"] == pytest.approx(0.75)
