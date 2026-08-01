"""Run files must be readable by external IR tooling.

If the results only live in our own JSON, nobody can check them. Writing the standard
TREC format means `ir_measures` reading the file from disk has to produce exactly the
numbers our in-memory path produces.
"""

import ir_measures
import pytest
from ir_measures import nDCG

from arena.metrics.retrieval import (
    aggregate,
    per_query_scores,
    write_trec_qrels,
    write_trec_run,
)
from arena.strategies.base import ScoredDoc


@pytest.fixture
def sample_run():
    qrels = {
        "q1": {"d1": 1, "d5": 1},
        "q2": {"d3": 2, "d7": 1},
        "q3": {"d2": 1},
    }
    results = {
        "q1": [ScoredDoc("d1", 0.9), ScoredDoc("d2", 0.8), ScoredDoc("d5", 0.7)],
        "q2": [ScoredDoc("d9", 0.95), ScoredDoc("d3", 0.6), ScoredDoc("d7", 0.5)],
        "q3": [ScoredDoc("d4", 0.7), ScoredDoc("d2", 0.4)],
    }
    return qrels, results


def test_run_file_has_the_trec_columns(tmp_path, sample_run):
    _, results = sample_run
    path = tmp_path / "run.trec"

    write_trec_run(path, results, tag="test")

    lines = path.read_text(encoding="utf-8").strip().split("\n")
    assert len(lines) == sum(len(docs) for docs in results.values())
    for line in lines:
        qid, q0, doc_id, rank, score, tag = line.split()
        assert q0 == "Q0"
        assert tag == "test"
        assert int(rank) >= 1
        float(score)


def test_ranks_start_at_one_and_increase(tmp_path, sample_run):
    _, results = sample_run
    path = tmp_path / "run.trec"

    write_trec_run(path, results, tag="test")

    ranks_by_query: dict[str, list[int]] = {}
    for line in path.read_text(encoding="utf-8").strip().split("\n"):
        qid, _, _, rank, _, _ = line.split()
        ranks_by_query.setdefault(qid, []).append(int(rank))

    for ranks in ranks_by_query.values():
        assert ranks == list(range(1, len(ranks) + 1))


def test_external_reader_reproduces_our_numbers(tmp_path, sample_run):
    """The whole point: an independent tool reading our files agrees with us."""
    qrels, results = sample_run
    run_path = tmp_path / "run.trec"
    qrels_path = tmp_path / "qrels.txt"

    write_trec_run(run_path, results, tag="test")
    write_trec_qrels(qrels_path, qrels)

    ours = aggregate(per_query_scores(qrels, results))["nDCG@10"]

    external_qrels = list(ir_measures.read_trec_qrels(str(qrels_path)))
    external_run = list(ir_measures.read_trec_run(str(run_path)))
    theirs = ir_measures.calc_aggregate([nDCG @ 10], external_qrels, external_run)[
        nDCG @ 10
    ]

    assert ours == pytest.approx(theirs, abs=1e-6)


def test_qrels_file_keeps_the_grades(tmp_path, sample_run):
    qrels, _ = sample_run
    path = tmp_path / "qrels.txt"

    write_trec_qrels(path, qrels)

    parsed = {}
    for line in path.read_text(encoding="utf-8").strip().split("\n"):
        qid, zero, doc_id, grade = line.split()
        assert zero == "0"
        parsed.setdefault(qid, {})[doc_id] = int(grade)

    assert parsed == qrels
