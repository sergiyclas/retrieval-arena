"""Dense retrieval: bi-encoder embeddings compared by cosine similarity."""

from __future__ import annotations

import hashlib
import logging

import numpy as np

import config
from arena.corpora.loaders import Corpus
from arena.strategies.base import BaseStrategy, ScoredDoc

logger = logging.getLogger(__name__)


class DenseStrategy(BaseStrategy):
    """Embed the corpus once, then rank by cosine similarity against the query vector."""

    name = "dense"
    requires_api_key = False

    def __init__(self, model_name: str | None = None) -> None:
        super().__init__()
        self.model_name = model_name or config.EMBEDDING_MODEL
        self._model = None
        self._embeddings: np.ndarray | None = None

    def _load_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            logger.info("Loading embedding model %s", self.model_name)
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def _cache_path(self, corpus: Corpus):
        """Cache key covers the model and the exact document set.

        Deliberately not the corpus name: the smoke profile keeps the same documents
        and only trims the queries, so it must reuse the full corpus embeddings instead
        of paying for them twice.
        """
        digest = hashlib.sha256(
            "\n".join(corpus.doc_ids).encode("utf-8")
            + self.model_name.encode("utf-8")
        ).hexdigest()[:16]
        config.ensure_dirs()
        return config.CACHE_DIR / f"embeddings-{digest}.npy"

    def _build_index(self, corpus: Corpus) -> None:
        cache_path = self._cache_path(corpus)

        if cache_path.exists():
            logger.info("Reusing cached embeddings from %s", cache_path.name)
            self._embeddings = np.load(cache_path)
            return

        model = self._load_model()
        logger.info("Embedding %d documents with %s", len(corpus), self.model_name)
        embeddings = model.encode(
            corpus.documents,
            batch_size=64,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=True,
        )
        self._embeddings = embeddings.astype(np.float32)
        np.save(cache_path, self._embeddings)

    def embed_query(self, query: str) -> np.ndarray:
        model = self._load_model()
        return model.encode(
            [query], convert_to_numpy=True, normalize_embeddings=True
        )[0].astype(np.float32)

    def retrieve_with_vector(self, vector: np.ndarray, k: int) -> list[ScoredDoc]:
        """Rank against a caller-supplied vector, which is what HyDE needs."""
        if self._embeddings is None:
            raise RuntimeError(f"{self.name}: index() must be called before retrieve()")

        # Vectors are normalised, so the dot product is the cosine similarity.
        scores = self._embeddings @ vector
        top_k = min(k, len(scores))
        # argpartition finds the top-k without sorting the whole corpus.
        candidates = np.argpartition(-scores, top_k - 1)[:top_k]
        ordered = candidates[np.argsort(-scores[candidates])]
        return [
            ScoredDoc(self.corpus.doc_ids[i], float(scores[i])) for i in ordered
        ]

    def retrieve(self, query: str, k: int) -> list[ScoredDoc]:
        return self.retrieve_with_vector(self.embed_query(query), k)
