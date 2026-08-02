"""Benchmark runner: index every strategy once, query it, score the run.

Indexing dominates the wall clock, so the dense index and the BM25 index are built once
and shared by the strategies that need them.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import config
from arena.corpora.loaders import Corpus, load_beir
from arena.metrics.bootstrap import bootstrap_ci
from arena.metrics.query_types import classify, scores_by_bucket
from arena.metrics.retrieval import (
    aggregate,
    per_query_scores,
    write_trec_qrels,
    write_trec_run,
)
from arena.strategies.base import RetrievalStrategy
from arena.strategies.bm25 import BM25Strategy
from arena.strategies.dense import DenseStrategy
from arena.strategies.hybrid import HybridRRFStrategy
from arena.strategies.rerank import DenseRerankStrategy

logger = logging.getLogger(__name__)

# Strategies that need no API key. These form the CI run.
FREE_STRATEGIES = ["bm25", "dense", "hybrid-rrf", "dense+rerank"]


def build_strategies(names: list[str]) -> list[RetrievalStrategy]:
    """Construct the requested strategies, sharing the expensive components."""
    dense = DenseStrategy()
    bm25 = BM25Strategy()

    available: dict[str, RetrievalStrategy] = {
        "dense": dense,
        "bm25": bm25,
        "hybrid-rrf": HybridRRFStrategy(dense=dense, bm25=bm25),
        "dense+rerank": DenseRerankStrategy(dense=dense),
    }

    unknown = set(names) - set(available)
    if unknown:
        raise SystemExit(f"Unknown strategies: {', '.join(sorted(unknown))}")

    return [available[name] for name in names]


def run_strategy(
    strategy: RetrievalStrategy,
    corpus: Corpus,
    top_k: int,
) -> tuple[dict, float]:
    """Retrieve for every judged query and time the retrieval phase."""
    query_ids = corpus.judged_query_ids
    index = {qid: i for i, qid in enumerate(corpus.query_ids)}

    started = time.perf_counter()
    results = {
        qid: strategy.retrieve(corpus.queries[index[qid]], top_k) for qid in query_ids
    }
    elapsed = time.perf_counter() - started
    return results, elapsed


def evaluate(
    dataset: str,
    strategy_names: list[str],
    top_k: int = config.TOP_K,
    smoke: bool = False,
) -> dict:
    """Run every strategy over one dataset and return the scored report."""
    config.ensure_dirs()

    corpus = load_beir(dataset)
    if smoke:
        corpus = corpus.subset(config.SMOKE_QUERIES)
        logger.info("Smoke profile: %d queries", len(corpus.judged_query_ids))

    qrels_path = config.RUNS_DIR / f"{corpus.name}-qrels.txt"
    write_trec_qrels(qrels_path, corpus.qrels)

    query_types = classify(corpus)
    strategies = build_strategies(strategy_names)

    logger.info("Indexing %d strategies over %s", len(strategies), corpus.name)
    indexing_started = time.perf_counter()
    # Strategies share their dense and BM25 components, and indexing is idempotent,
    # so each underlying structure is built exactly once.
    for strategy in strategies:
        strategy.index(corpus)
    indexing_seconds = time.perf_counter() - indexing_started

    report = {
        "dataset": corpus.name,
        "documents": len(corpus),
        "queries": len(corpus.judged_query_ids),
        "top_k": top_k,
        "seed": config.SEED,
        "embedding_model": config.EMBEDDING_MODEL,
        "reranker_model": config.RERANKER_MODEL,
        "indexing_seconds": round(indexing_seconds, 2),
        "query_types": query_types.counts(),
        "strategies": {},
    }

    for strategy in strategies:
        logger.info("Running %s on %s", strategy.name, corpus.name)
        results, elapsed = run_strategy(strategy, corpus, top_k)

        run_path = config.RUNS_DIR / f"{corpus.name}-{strategy.name}.trec"
        write_trec_run(run_path, results, tag=strategy.name)

        per_query = per_query_scores(corpus.qrels, results)
        means = aggregate(per_query)
        intervals = {
            label: bootstrap_ci(scores) for label, scores in per_query.items()
        }

        report["strategies"][strategy.name] = {
            "requires_api_key": strategy.requires_api_key,
            "retrieval_seconds": round(elapsed, 2),
            "seconds_per_query": round(elapsed / max(len(results), 1), 4),
            "metrics": {
                label: {
                    "mean": round(means[label], 4),
                    "ci_low": round(intervals[label].low, 4),
                    "ci_high": round(intervals[label].high, 4),
                }
                for label in sorted(means)
            },
            "per_query": {
                label: {qid: round(value, 4) for qid, value in scores.items()}
                for label, scores in per_query.items()
            },
            "by_query_type": {
                label: {
                    bucket: round(value, 4)
                    for bucket, value in scores_by_bucket(scores, query_types).items()
                }
                for label, scores in per_query.items()
            },
        }
        logger.info(
            "%s: nDCG@10 %s", strategy.name, intervals.get("nDCG@10", "n/a")
        )

    return report


def save_report(report: dict, path: Path | None = None) -> Path:
    path = path or config.RESULTS_DIR / f"{report['dataset']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Wrote %s", path)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the retrieval benchmark")
    parser.add_argument(
        "--datasets", nargs="+", default=list(config.DATASETS), help="datasets to run"
    )
    parser.add_argument(
        "--strategies", nargs="+", default=FREE_STRATEGIES, help="strategies to run"
    )
    parser.add_argument("--top-k", type=int, default=config.TOP_K)
    parser.add_argument(
        "--smoke", action="store_true", help="run a small query subset, for CI"
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    for dataset in args.datasets:
        report = evaluate(dataset, args.strategies, args.top_k, args.smoke)
        save_report(report)


if __name__ == "__main__":
    main()
