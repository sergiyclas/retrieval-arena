"""Retrieval metrics computed against qrels, with no LLM involved.

Everything here is deterministic: the same run file always produces the same numbers,
which is what makes the benchmark runnable in CI on every pull request.

Run files use the standard TREC format, so any external IR tool can verify these numbers:

    qid Q0 docid rank score tag
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from pathlib import Path

import ir_measures
from ir_measures import MRR, R, nDCG
from ir_measures import P as Precision

from arena.strategies.base import ScoredDoc

logger = logging.getLogger(__name__)

# The reported metric set. nDCG@10 is the headline number, the rest give it context.
MEASURES = [nDCG @ 10, R @ 50, MRR @ 10, Precision @ 5]

MEASURE_LABELS = {
    str(nDCG @ 10): "nDCG@10",
    str(R @ 50): "Recall@50",
    str(MRR @ 10): "MRR@10",
    str(Precision @ 5): "P@5",
}


def write_trec_run(
    path: Path,
    results: dict[str, list[ScoredDoc]],
    tag: str,
) -> None:
    """Write results in TREC run format so external tools can re-verify them."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for qid, docs in results.items():
            for rank, doc in enumerate(docs, start=1):
                handle.write(f"{qid} Q0 {doc.doc_id} {rank} {doc.score:.6f} {tag}\n")
    logger.info("Wrote run file %s (%d queries)", path.name, len(results))


def write_trec_qrels(path: Path, qrels: dict[str, dict[str, int]]) -> None:
    """Write judgements in TREC qrels format: qid 0 docid grade."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for qid, judgements in qrels.items():
            for doc_id, grade in judgements.items():
                handle.write(f"{qid} 0 {doc_id} {grade}\n")


def _to_ir_measures_run(results: dict[str, list[ScoredDoc]]) -> dict[str, dict[str, float]]:
    return {
        qid: {doc.doc_id: doc.score for doc in docs} for qid, docs in results.items()
    }


def per_query_scores(
    qrels: dict[str, dict[str, int]],
    results: dict[str, list[ScoredDoc]],
    measures: Iterable = MEASURES,
) -> dict[str, dict[str, float]]:
    """Score every query separately.

    Per-query numbers are what the bootstrap and the significance tests resample, and
    what the breakdown chart needs. An average alone cannot support either.
    """
    measures = list(measures)
    run = _to_ir_measures_run(results)

    scores: dict[str, dict[str, float]] = {}
    for metric in ir_measures.iter_calc(measures, qrels, run):
        label = MEASURE_LABELS.get(str(metric.measure), str(metric.measure))
        scores.setdefault(label, {})[metric.query_id] = float(metric.value)
    return scores


def aggregate(per_query: dict[str, dict[str, float]]) -> dict[str, float]:
    """Mean of the per-query scores, which is how IR reports these measures."""
    return {
        label: (sum(values.values()) / len(values) if values else 0.0)
        for label, values in per_query.items()
    }
