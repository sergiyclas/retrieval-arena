"""Confidence intervals and significance tests over per-query scores.

A single mean tells you almost nothing on 300 queries. "0.71 against 0.69" can be a real
improvement or noise, and the only way to tell them apart is to quantify the spread and
test the difference on the same queries.

Both procedures here resample queries, not documents: the query set is the sample, and
each query is one observation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import config


@dataclass(frozen=True)
class Interval:
    mean: float
    low: float
    high: float

    def __str__(self) -> str:
        return f"{self.mean:.4f} [{self.low:.4f}, {self.high:.4f}]"


def bootstrap_ci(
    scores: dict[str, float],
    samples: int | None = None,
    confidence: float = 0.95,
    seed: int | None = None,
) -> Interval:
    """Percentile bootstrap confidence interval for the mean of per-query scores.

    Resamples the queries with replacement `samples` times and takes the empirical
    percentiles of the resampled means. The seed is fixed so a rerun reproduces the
    exact same interval.
    """
    values = np.asarray(list(scores.values()), dtype=np.float64)
    if values.size == 0:
        return Interval(0.0, 0.0, 0.0)
    if values.size == 1:
        single = float(values[0])
        return Interval(single, single, single)

    samples = samples or config.BOOTSTRAP_SAMPLES
    rng = np.random.default_rng(config.SEED if seed is None else seed)

    indices = rng.integers(0, values.size, size=(samples, values.size))
    means = values[indices].mean(axis=1)

    tail = (1.0 - confidence) / 2.0
    low, high = np.percentile(means, [tail * 100, (1.0 - tail) * 100])
    return Interval(float(values.mean()), float(low), float(high))


def paired_permutation_test(
    baseline: dict[str, float],
    candidate: dict[str, float],
    samples: int = 10000,
    seed: int | None = None,
) -> float:
    """Two-sided paired permutation test on the queries both systems answered.

    Under the null hypothesis the two systems are interchangeable, so flipping the sign
    of a per-query difference must leave the distribution unchanged. The p-value is the
    share of random sign flips that produce a difference at least as large as observed.

    A paired test is the right one here because both systems run on the same queries,
    and the query-to-query variance is far larger than the difference between systems.
    """
    shared = sorted(set(baseline) & set(candidate))
    if not shared:
        return 1.0

    differences = np.array(
        [candidate[qid] - baseline[qid] for qid in shared], dtype=np.float64
    )
    observed = abs(differences.mean())
    if observed == 0.0:
        return 1.0

    rng = np.random.default_rng(config.SEED if seed is None else seed)
    signs = rng.choice([-1.0, 1.0], size=(samples, differences.size))
    permuted = np.abs((signs * differences).mean(axis=1))

    # Add-one correction keeps the p-value strictly positive, as it should be for a
    # finite number of permutations.
    return float((np.sum(permuted >= observed) + 1) / (samples + 1))
