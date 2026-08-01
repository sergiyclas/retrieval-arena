"""Two-stage retrieval: dense recall followed by cross-encoder precision.

The bi-encoder embeds query and document separately, so it can index a corpus once but
never sees the pair together. A cross-encoder reads both at once and scores the pair
directly, which is far more accurate and far too slow to run over a whole corpus. Using
the first to shortlist and the second to reorder gets most of the accuracy at a fraction
of the cost.
"""

from __future__ import annotations

import logging

import config
from arena.corpora.loaders import Corpus
from arena.strategies.base import BaseStrategy, ScoredDoc
from arena.strategies.dense import DenseStrategy

logger = logging.getLogger(__name__)


class DenseRerankStrategy(BaseStrategy):
    """Dense top-N candidates reordered by a cross-encoder."""

    name = "dense+rerank"
    requires_api_key = False

    def __init__(
        self,
        dense: DenseStrategy | None = None,
        model_name: str | None = None,
        candidate_k: int | None = None,
        rerank_depth: int | None = None,
    ) -> None:
        super().__init__()
        self.dense = dense or DenseStrategy()
        self.model_name = model_name or config.RERANKER_MODEL
        self.candidate_k = candidate_k or config.CANDIDATE_K
        self.rerank_depth = rerank_depth or config.RERANK_DEPTH
        self._reranker = None
        self._doc_text: dict[str, str] = {}

    def _load_reranker(self):
        if self._reranker is None:
            from sentence_transformers import CrossEncoder

            logger.info("Loading reranker %s", self.model_name)
            self._reranker = CrossEncoder(self.model_name)
        return self._reranker

    def _build_index(self, corpus: Corpus) -> None:
        # A no-op when the runner already indexed the shared dense strategy.
        self.dense.index(corpus)
        self._doc_text = dict(zip(corpus.doc_ids, corpus.documents, strict=True))

    def retrieve(self, query: str, k: int) -> list[ScoredDoc]:
        candidates = self.dense.retrieve(query, max(k, self.candidate_k))
        if not candidates:
            return []

        # Only the head is reranked. The cross-encoder is roughly three orders of
        # magnitude slower per document than the bi-encoder, and the metrics that
        # reranking can move (nDCG@10, MRR@10, P@5) only look at the top of the list.
        head, tail = candidates[: self.rerank_depth], candidates[self.rerank_depth :]

        reranker = self._load_reranker()
        # Truncation keeps long abstracts inside the cross-encoder's window.
        pairs = [(query, self._doc_text.get(doc.doc_id, "")[:2000]) for doc in head]
        scores = reranker.predict(pairs, show_progress_bar=False)

        reordered = sorted(
            zip(head, scores, strict=True), key=lambda pair: -float(pair[1])
        )
        ranked = [ScoredDoc(doc.doc_id, float(score)) for doc, score in reordered]

        # The tail keeps its dense order below the reranked head, so recall at deeper
        # cutoffs stays comparable with the dense baseline instead of being truncated.
        if tail:
            floor = ranked[-1].score if ranked else 0.0
            ranked.extend(
                ScoredDoc(doc.doc_id, floor - 1.0 - i) for i, doc in enumerate(tail)
            )

        return ranked[:k]
