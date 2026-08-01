"""Lexical retrieval with BM25.

Uses `bm25s`, which keeps the scoring in sparse Numpy/Scipy operations and is orders of
magnitude faster than the pure-Python `rank_bm25` on corpora this size.
"""

from __future__ import annotations

import logging

import bm25s

from arena.corpora.loaders import Corpus
from arena.strategies.base import BaseStrategy, ScoredDoc

logger = logging.getLogger(__name__)


class BM25Strategy(BaseStrategy):
    """Classic sparse baseline: exact term matches with saturation and length norm."""

    name = "bm25"
    requires_api_key = False

    def __init__(self) -> None:
        super().__init__()
        self._retriever: bm25s.BM25 | None = None
        self._stemmer = None

    def _tokenize(self, texts: list[str]):
        return bm25s.tokenize(
            texts, stopwords="en", stemmer=self._stemmer, show_progress=False
        )

    def _build_index(self, corpus: Corpus) -> None:
        try:
            import Stemmer

            self._stemmer = Stemmer.Stemmer("english")
        except ImportError:
            # Without PyStemmer BM25 still works, just without morphological folding.
            logger.warning("PyStemmer is unavailable, indexing without stemming")
            self._stemmer = None

        logger.info("Building BM25 index over %d documents", len(corpus))
        tokens = self._tokenize(corpus.documents)
        self._retriever = bm25s.BM25()
        self._retriever.index(tokens, show_progress=False)

    def retrieve(self, query: str, k: int) -> list[ScoredDoc]:
        if self._retriever is None:
            raise RuntimeError(f"{self.name}: index() must be called before retrieve()")

        query_tokens = self._tokenize([query])
        k = min(k, len(self.corpus))
        indices, scores = self._retriever.retrieve(query_tokens, k=k, show_progress=False)
        return [
            ScoredDoc(self.corpus.doc_ids[int(doc_index)], float(score))
            for doc_index, score in zip(indices[0], scores[0], strict=True)
        ]
