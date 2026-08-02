"""Query bucketing by term rarity."""

import math

import pytest

from arena.corpora.loaders import Corpus
from arena.metrics.query_types import (
    QueryTypes,
    classify,
    document_frequencies,
    inverse_document_frequency,
    scores_by_bucket,
    tokenize,
)


@pytest.fixture
def corpus() -> Corpus:
    """A corpus where "the" is everywhere and "photosynthesis" appears once."""
    documents = [f"the study of results number {i}" for i in range(99)]
    documents.append("the study of photosynthesis in arabidopsis")
    return Corpus(
        name="tiny",
        doc_ids=[f"d{i}" for i in range(len(documents))],
        documents=documents,
        query_ids=["q-rare", "q-common"],
        queries=["photosynthesis arabidopsis", "the study of results"],
        qrels={"q-rare": {"d99": 1}, "q-common": {"d0": 1}},
    )


def test_tokenize_lowercases_and_drops_punctuation():
    assert tokenize("The COVID-19 Study!") == ["the", "covid", "19", "study"]


def test_document_frequency_counts_documents_not_occurrences():
    """A term repeated inside one document still counts once."""
    frequencies = document_frequencies(["cat cat cat", "dog"])

    assert frequencies["cat"] == 1
    assert frequencies["dog"] == 1


def test_idf_is_higher_for_rarer_terms(corpus):
    frequencies = document_frequencies(corpus.documents)
    total = len(corpus.documents)

    rare = inverse_document_frequency("photosynthesis", frequencies, total)
    common = inverse_document_frequency("the", frequencies, total)

    assert rare > common


def test_idf_matches_the_formula(corpus):
    """log((N + 1) / (df + 1)), checked by hand: 100 documents, "the" in all of them."""
    frequencies = document_frequencies(corpus.documents)

    value = inverse_document_frequency("the", frequencies, 100)

    assert value == pytest.approx(math.log(101 / 101))


def test_unseen_term_is_treated_as_maximally_rare(corpus):
    frequencies = document_frequencies(corpus.documents)
    total = len(corpus.documents)

    unseen = inverse_document_frequency("quasar", frequencies, total)
    seen_once = inverse_document_frequency("photosynthesis", frequencies, total)

    assert unseen > seen_once


def test_query_with_a_rare_term_lands_in_the_rare_bucket(corpus):
    types = classify(corpus)

    assert types.by_query["q-rare"] == "rare-term"


def test_query_of_common_words_lands_in_the_common_bucket(corpus):
    types = classify(corpus)

    assert types.by_query["q-common"] == "common-words"


def test_every_judged_query_is_assigned(corpus):
    types = classify(corpus)

    assert set(types.by_query) == set(corpus.judged_query_ids)


def test_counts_sum_to_the_query_total(corpus):
    types = classify(corpus)

    assert sum(types.counts().values()) == len(corpus.judged_query_ids)


def test_empty_query_does_not_crash():
    corpus = Corpus(
        name="tiny",
        doc_ids=["d0"],
        documents=["some text"],
        query_ids=["q1"],
        queries=["   "],
        qrels={"q1": {"d0": 1}},
    )

    assert classify(corpus).by_query["q1"] == "common-words"


def test_scores_average_within_each_bucket():
    types = QueryTypes(
        by_query={"q1": "rare-term", "q2": "rare-term", "q3": "common-words"}
    )

    averages = scores_by_bucket({"q1": 0.8, "q2": 0.6, "q3": 0.2}, types)

    assert averages["rare-term"] == pytest.approx(0.7)
    assert averages["common-words"] == pytest.approx(0.2)
    assert averages["mixed"] == pytest.approx(0.0)


def test_scores_ignore_queries_outside_the_type_map():
    types = QueryTypes(by_query={"q1": "rare-term"})

    averages = scores_by_bucket({"q1": 1.0, "q-unknown": 0.0}, types)

    assert averages["rare-term"] == pytest.approx(1.0)
