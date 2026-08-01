"""The contract every retrieval strategy implements.

One abstraction, several plug-ins. A strategy owns its index and answers queries; it
knows nothing about metrics, run files or reports.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from arena.corpora.loaders import Corpus


@dataclass(frozen=True)
class ScoredDoc:
    doc_id: str
    score: float


@runtime_checkable
class RetrievalStrategy(Protocol):
    """A retrieval method that can be indexed once and queried many times."""

    name: str
    requires_api_key: bool

    def index(self, corpus: Corpus) -> None:
        """Build whatever internal structure the strategy needs."""

    def retrieve(self, query: str, k: int) -> list[ScoredDoc]:
        """Return the top-k documents for a query, highest score first."""


class BaseStrategy:
    """Shared plumbing for strategies.

    Indexing is idempotent: composite strategies share their components with the
    standalone ones, and the runner indexes whatever it holds without having to track
    which structure was already built. Building a dense index twice would double the
    slowest part of the benchmark.
    """

    name: str = "base"
    requires_api_key: bool = False

    def __init__(self) -> None:
        self._corpus: Corpus | None = None

    @property
    def corpus(self) -> Corpus:
        if self._corpus is None:
            raise RuntimeError(f"{self.name}: index() must be called before retrieve()")
        return self._corpus

    def is_indexed_for(self, corpus: Corpus) -> bool:
        return self._corpus is not None and self._corpus.name == corpus.name

    def index(self, corpus: Corpus) -> None:
        """Index the corpus unless this exact corpus is already indexed."""
        if self.is_indexed_for(corpus):
            return
        self._corpus = corpus
        self._build_index(corpus)

    def _build_index(self, corpus: Corpus) -> None:
        """Strategy-specific work. The default strategy needs no structure."""

    def retrieve(self, query: str, k: int) -> list[ScoredDoc]:
        raise NotImplementedError
