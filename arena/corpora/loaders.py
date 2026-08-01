"""Corpus loading for BEIR datasets.

BEIR ships each dataset as three parts: a corpus, a set of queries and the relevance
judgements (qrels) that tie them together. Everything downstream depends on this shape,
so it is normalised here once.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from datasets import load_dataset

import config

logger = logging.getLogger(__name__)


@dataclass
class Corpus:
    """A retrieval benchmark: documents, queries and their relevance judgements."""

    name: str
    doc_ids: list[str]
    documents: list[str]
    query_ids: list[str]
    queries: list[str]
    # qrels[query_id][doc_id] = relevance grade (0 means judged irrelevant)
    qrels: dict[str, dict[str, int]] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.documents)

    @property
    def judged_query_ids(self) -> list[str]:
        """Queries with at least one relevant document.

        Queries whose judgements are all zero cannot contribute to any metric, and
        keeping them would silently drag every average down.
        """
        return [
            qid
            for qid in self.query_ids
            if any(grade > 0 for grade in self.qrels.get(qid, {}).values())
        ]

    def subset(self, max_queries: int) -> Corpus:
        """Take the first N judged queries, keeping the corpus intact.

        Used by the smoke profile: the documents stay the same so the index is still
        realistic, only the query set shrinks.
        """
        keep = self.judged_query_ids[:max_queries]
        keep_set = set(keep)
        index = {qid: i for i, qid in enumerate(self.query_ids)}
        return Corpus(
            name=f"{self.name}-smoke",
            doc_ids=self.doc_ids,
            documents=self.documents,
            query_ids=keep,
            queries=[self.queries[index[qid]] for qid in keep],
            qrels={qid: self.qrels[qid] for qid in keep_set},
        )


def _join_title_and_text(title: str | None, text: str | None) -> str:
    parts = [part.strip() for part in (title, text) if part and part.strip()]
    return " ".join(parts)


def load_beir(dataset: str, split: str = "test") -> Corpus:
    """Load a BEIR dataset from the Hugging Face hub.

    BEIR publishes the corpus and the queries as separate configs of the same
    repository, and the qrels in a companion `-qrels` repository.
    """
    spec = config.DATASETS[dataset]
    hf_name = spec["hf_name"]

    logger.info("Loading %s corpus", dataset)
    corpus_rows = load_dataset(hf_name, "corpus", split="corpus")
    query_rows = load_dataset(hf_name, "queries", split="queries")
    qrel_rows = load_dataset(f"{hf_name}-qrels", split=split)

    qrels: dict[str, dict[str, int]] = {}
    for row in qrel_rows:
        qid = str(row["query-id"])
        qrels.setdefault(qid, {})[str(row["corpus-id"])] = int(row["score"])

    doc_ids = [str(row_id) for row_id in corpus_rows["_id"]]
    documents = [
        _join_title_and_text(title, text)
        for title, text in zip(corpus_rows["title"], corpus_rows["text"], strict=True)
    ]

    # Only queries that appear in the qrels of this split are part of the benchmark.
    query_ids: list[str] = []
    queries: list[str] = []
    for row_id, text in zip(query_rows["_id"], query_rows["text"], strict=True):
        qid = str(row_id)
        if qid in qrels:
            query_ids.append(qid)
            queries.append(text)

    corpus = Corpus(
        name=dataset,
        doc_ids=doc_ids,
        documents=documents,
        query_ids=query_ids,
        queries=queries,
        qrels=qrels,
    )
    logger.info(
        "Loaded %s: %d documents, %d queries (%d judged)",
        dataset,
        len(corpus),
        len(query_ids),
        len(corpus.judged_query_ids),
    )
    return corpus
