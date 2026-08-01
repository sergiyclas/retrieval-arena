"""Bootstrap intervals and the paired permutation test."""

import numpy as np
import pytest

from arena.metrics.bootstrap import bootstrap_ci, paired_permutation_test


def test_constant_scores_give_a_zero_width_interval():
    """With no variance between queries there is nothing to resample."""
    interval = bootstrap_ci({f"q{i}": 0.5 for i in range(50)})

    assert interval.mean == pytest.approx(0.5)
    assert interval.low == pytest.approx(0.5)
    assert interval.high == pytest.approx(0.5)


def test_interval_brackets_the_mean():
    rng = np.random.default_rng(7)
    scores = {f"q{i}": float(value) for i, value in enumerate(rng.random(200))}

    interval = bootstrap_ci(scores)

    assert interval.low <= interval.mean <= interval.high


def test_interval_is_reproducible_with_a_fixed_seed():
    """A published interval has to be the same on a rerun, or it cannot be cited."""
    scores = {f"q{i}": float(i % 7) / 7 for i in range(120)}

    first = bootstrap_ci(scores, seed=123)
    second = bootstrap_ci(scores, seed=123)

    assert (first.low, first.high) == (second.low, second.high)


def test_more_queries_narrow_the_interval():
    """The point of the interval: 30 queries cannot support the same claim as 600."""
    rng = np.random.default_rng(11)
    small = {f"q{i}": float(value) for i, value in enumerate(rng.random(30))}
    large = {f"q{i}": float(value) for i, value in enumerate(rng.random(600))}

    small_width = bootstrap_ci(small).high - bootstrap_ci(small).low
    large_width = bootstrap_ci(large).high - bootstrap_ci(large).low

    assert large_width < small_width


def test_single_query_degenerates_gracefully():
    interval = bootstrap_ci({"q1": 0.42})

    assert interval.mean == interval.low == interval.high == pytest.approx(0.42)


def test_empty_scores_return_zeros():
    interval = bootstrap_ci({})

    assert (interval.mean, interval.low, interval.high) == (0.0, 0.0, 0.0)


def test_identical_systems_are_not_significant():
    """Comparing a system with itself must never look like an improvement."""
    scores = {f"q{i}": float(i % 5) / 5 for i in range(100)}

    assert paired_permutation_test(scores, scores) == 1.0


def test_a_consistent_improvement_is_significant():
    """Every query improves by the same amount: the difference cannot be noise."""
    baseline = {f"q{i}": 0.5 for i in range(100)}
    candidate = {f"q{i}": 0.7 for i in range(100)}

    assert paired_permutation_test(baseline, candidate) < 0.01


def test_random_noise_is_not_significant():
    """Two systems drawn from the same distribution should not separate."""
    rng = np.random.default_rng(3)
    baseline = {f"q{i}": float(value) for i, value in enumerate(rng.random(200))}
    candidate = {f"q{i}": float(value) for i, value in enumerate(rng.random(200))}

    assert paired_permutation_test(baseline, candidate) > 0.05


def test_p_value_stays_within_bounds():
    rng = np.random.default_rng(5)
    baseline = {f"q{i}": float(value) for i, value in enumerate(rng.random(80))}
    candidate = {f"q{i}": float(value) + 0.05 for i, value in enumerate(rng.random(80))}

    p_value = paired_permutation_test(baseline, candidate)

    assert 0.0 < p_value <= 1.0


def test_disjoint_query_sets_cannot_be_compared():
    p_value = paired_permutation_test({"q1": 0.5}, {"q2": 0.9})

    assert p_value == 1.0
