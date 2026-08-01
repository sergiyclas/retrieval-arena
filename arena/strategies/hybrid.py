"""Hybrid retrieval through reciprocal rank fusion.

RRF combines ranked lists by position rather than by score:

    score(d) = sum over lists of 1 / (k + rank(d))

Ranks are comparable across systems while raw scores are not: a BM25 score of 18.4 and a
cosine similarity of 0.83 live on different scales, and normalising them requires
assumptions that RRF simply avoids. k = 60 is the constant from Cormack et al. (2009).

Written out here on purpose. LangChain's EnsembleRetriever performs a weighted
round-robin rather than true RRF, and it now lives in `langchain-classic`, whose support
window is short. The formula below is the whole algorithm.
"""

from __future__ import annotations

import logging

import config
from arena.corpora.loaders import Corpus
from arena.strategies.base import BaseStrategy, ScoredDoc
from arena.strategies.bm25 import BM25Strategy
from arena.strategies.dense import DenseStrategy

logger = logging.getLogger(__name__)


def reciprocal_rank_fusion(
    ranked_lists: list[list[ScoredDoc]],
    k: int = config.RRF_K,
    top_k: int | None = None,
) -> list[ScoredDoc]:
    """Fuse ranked lists by reciprocal rank.

    A document present in several lists accumulates the contribution of each, so
    agreement between systems is what pushes it up.
    """
    fused: dict[str, float] = {}
    for ranked in ranked_lists:
        for rank, doc in enumerate(ranked, start=1):
            fused[doc.doc_id] = fused.get(doc.doc_id, 0.0) + 1.0 / (k + rank)

    ordered = sorted(fused.items(), key=lambda item: (-item[1], item[0]))
    if top_k is not None:
        ordered = ordered[:top_k]
    return [ScoredDoc(doc_id, score) for doc_id, score in ordered]


class HybridRRFStrategy(BaseStrategy):
    """Dense and BM25 fused by reciprocal rank."""

    name = "hybrid-rrf"
    requires_api_key = False

    def __init__(
        self,
        dense: DenseStrategy | None = None,
        bm25: BM25Strategy | None = None,
        candidate_k: int | None = None,
    ) -> None:
        super().__init__()
        self.dense = dense or DenseStrategy()
        self.bm25 = bm25 or BM25Strategy()
        self.candidate_k = candidate_k or config.CANDIDATE_K

    def _build_index(self, corpus: Corpus) -> None:
        # Both calls are no-ops when the runner already indexed the shared components.
        self.dense.index(corpus)
        self.bm25.index(corpus)

    def retrieve(self, query: str, k: int) -> list[ScoredDoc]:
        depth = max(k, self.candidate_k)
        return reciprocal_rank_fusion(
            [self.dense.retrieve(query, depth), self.bm25.retrieve(query, depth)],
            top_k=k,
        )
