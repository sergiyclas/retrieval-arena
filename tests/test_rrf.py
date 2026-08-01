"""Reciprocal rank fusion, checked against values computed by hand."""

import pytest

from arena.strategies.base import ScoredDoc
from arena.strategies.hybrid import reciprocal_rank_fusion


def ranked(*doc_ids: str) -> list[ScoredDoc]:
    return [ScoredDoc(doc_id, 1.0 - i * 0.1) for i, doc_id in enumerate(doc_ids)]


def test_agreement_between_lists_wins():
    """A document ranked second by both systems beats one ranked first by only one.

    With k = 60:
      d_both  = 1/62 + 1/62 = 0.032258
      d_first = 1/61        = 0.016393
    """
    fused = reciprocal_rank_fusion(
        [ranked("a", "shared"), ranked("b", "shared")], k=60
    )

    assert fused[0].doc_id == "shared"
    assert fused[0].score == pytest.approx(2 / 62)


def test_score_matches_the_formula():
    """A document at rank 1 in one list scores exactly 1/(k + 1)."""
    fused = reciprocal_rank_fusion([ranked("a", "b")], k=60)

    assert fused[0].score == pytest.approx(1 / 61)
    assert fused[1].score == pytest.approx(1 / 62)


def test_document_in_a_single_list_is_kept():
    """Fusion is a union, not an intersection."""
    fused = reciprocal_rank_fusion([ranked("a"), ranked("b")], k=60)

    assert {doc.doc_id for doc in fused} == {"a", "b"}


def test_empty_lists_are_handled():
    assert reciprocal_rank_fusion([]) == []
    assert reciprocal_rank_fusion([[], []]) == []
    assert len(reciprocal_rank_fusion([ranked("a"), []])) == 1


def test_results_are_sorted_by_descending_score():
    fused = reciprocal_rank_fusion(
        [ranked("a", "b", "c"), ranked("c", "b", "a")], k=60
    )

    scores = [doc.score for doc in fused]
    assert scores == sorted(scores, reverse=True)


def test_ties_break_deterministically():
    """Equal scores must produce a stable order, otherwise runs are not reproducible.

    Here every document sits at rank 1 of its own list, so all scores are identical.
    """
    first = reciprocal_rank_fusion([ranked("b"), ranked("a"), ranked("c")], k=60)
    second = reciprocal_rank_fusion([ranked("c"), ranked("b"), ranked("a")], k=60)

    assert [doc.doc_id for doc in first] == [doc.doc_id for doc in second] == ["a", "b", "c"]


def test_top_k_truncates_the_result():
    fused = reciprocal_rank_fusion([ranked("a", "b", "c", "d")], k=60, top_k=2)

    assert len(fused) == 2


def test_smaller_k_amplifies_rank_differences():
    """k controls how much the top of a list dominates: a smaller k weights it more."""
    small_k = reciprocal_rank_fusion([ranked("a", "b")], k=1)
    large_k = reciprocal_rank_fusion([ranked("a", "b")], k=1000)

    small_gap = small_k[0].score - small_k[1].score
    large_gap = large_k[0].score - large_k[1].score
    assert small_gap > large_gap
