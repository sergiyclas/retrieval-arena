"""Group queries by the property that decides which retriever should win.

The headline table reports one average per strategy, and an average can hide a complete
disagreement: two systems with the same mean can win on entirely different queries.

The split used here is inverse document frequency. A query containing a term that occurs
in very few documents gives BM25 a precise signal to match on; a query built only from
common words gives it nothing to discriminate with, and the embedding has to carry the
meaning. That is the mechanism behind "BM25 is better on rare terms", so it is what the
buckets are built from, rather than a proxy like query length.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from arena.corpora.loaders import Corpus

TOKEN_PATTERN = re.compile(r"[a-z0-9]+")

# Buckets are defined by the rarest term in the query, measured in IDF.
#
# The thresholds are fractions of the maximum IDF a term can reach in this corpus,
# log(N + 1), rather than absolute values: rarity only means something relative to the
# collection. A term in 1 of 100 documents and a term in 1 of 100000 have very different
# absolute IDF, but both are as distinctive as a term can get in their own corpus.
RARE_TERM_FRACTION = 0.7
COMMON_TERM_FRACTION = 0.4

BUCKETS = ("rare-term", "mixed", "common-words")


@dataclass(frozen=True)
class QueryTypes:
    """Which bucket each query falls into, and how large each bucket is."""

    by_query: dict[str, str]

    def counts(self) -> dict[str, int]:
        return dict(Counter(self.by_query.values()))

    def query_ids(self, bucket: str) -> list[str]:
        return [qid for qid, name in self.by_query.items() if name == bucket]


def tokenize(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text.lower())


def document_frequencies(documents: list[str]) -> Counter:
    """How many documents contain each term."""
    frequencies: Counter = Counter()
    for document in documents:
        frequencies.update(set(tokenize(document)))
    return frequencies


def inverse_document_frequency(term: str, frequencies: Counter, total: int) -> float:
    """Standard IDF. Unseen terms are treated as maximally rare."""
    count = frequencies.get(term, 0)
    return math.log((total + 1) / (count + 1))


def classify(corpus: Corpus) -> QueryTypes:
    """Bucket every judged query by the rarity of its most distinctive term."""
    frequencies = document_frequencies(corpus.documents)
    total = len(corpus.documents)
    index = {qid: i for i, qid in enumerate(corpus.query_ids)}

    max_idf = math.log(total + 1)
    rare_threshold = RARE_TERM_FRACTION * max_idf
    common_threshold = COMMON_TERM_FRACTION * max_idf

    by_query: dict[str, str] = {}
    for qid in corpus.judged_query_ids:
        terms = tokenize(corpus.queries[index[qid]])
        if not terms:
            by_query[qid] = "common-words"
            continue

        rarest = max(
            inverse_document_frequency(term, frequencies, total) for term in terms
        )
        if rarest >= rare_threshold:
            by_query[qid] = "rare-term"
        elif rarest >= common_threshold:
            by_query[qid] = "mixed"
        else:
            by_query[qid] = "common-words"

    return QueryTypes(by_query=by_query)


def scores_by_bucket(
    per_query: dict[str, float],
    types: QueryTypes,
) -> dict[str, float]:
    """Average a strategy's per-query scores within each bucket."""
    totals: dict[str, list[float]] = {bucket: [] for bucket in BUCKETS}
    for qid, score in per_query.items():
        bucket = types.by_query.get(qid)
        if bucket is not None:
            totals[bucket].append(score)

    return {
        bucket: (sum(values) / len(values) if values else 0.0)
        for bucket, values in totals.items()
    }
