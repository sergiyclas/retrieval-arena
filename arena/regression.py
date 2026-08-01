"""Regression gate: fail the build when retrieval quality drops.

A benchmark repository that only reports numbers goes stale the moment it is published.
This turns the committed results into a contract: if a change makes any strategy worse
than its recorded baseline, CI goes red.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import config

logger = logging.getLogger(__name__)

BASELINE_PATH = config.RESULTS_DIR / "baseline.json"

# How far a metric may drift before the build fails. Retrieval here is deterministic,
# so the only expected movement comes from library upgrades.
TOLERANCE = 0.01

GATED_METRIC = "nDCG@10"


def build_baseline(results_dir: Path | None = None) -> dict:
    """Collapse the current results into the numbers worth protecting."""
    results_dir = results_dir or config.RESULTS_DIR
    baseline: dict[str, dict[str, float]] = {}

    for path in sorted(results_dir.glob("*.json")):
        if path.name == "baseline.json":
            continue
        report = json.loads(path.read_text(encoding="utf-8"))
        if report["dataset"].endswith("-smoke"):
            continue
        baseline[report["dataset"]] = {
            name: data["metrics"][GATED_METRIC]["mean"]
            for name, data in report["strategies"].items()
            if GATED_METRIC in data["metrics"]
        }
    return baseline


def check(results_dir: Path | None = None, tolerance: float = TOLERANCE) -> list[str]:
    """Compare current results against the baseline. Returns a list of failures."""
    if not BASELINE_PATH.exists():
        logger.warning("No baseline at %s, nothing to check", BASELINE_PATH)
        return []

    baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    current = build_baseline(results_dir)

    failures: list[str] = []
    for dataset, strategies in baseline.items():
        if dataset not in current:
            failures.append(f"{dataset}: missing from the current results")
            continue
        for name, expected in strategies.items():
            actual = current[dataset].get(name)
            if actual is None:
                failures.append(f"{dataset}/{name}: missing from the current results")
                continue
            if actual < expected - tolerance:
                failures.append(
                    f"{dataset}/{name}: {GATED_METRIC} dropped "
                    f"{expected:.4f} -> {actual:.4f} (tolerance {tolerance})"
                )
    return failures


def main() -> None:
    parser = argparse.ArgumentParser(description="Retrieval quality regression gate")
    parser.add_argument(
        "--update", action="store_true", help="record the current results as the baseline"
    )
    parser.add_argument("--tolerance", type=float, default=TOLERANCE)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    config.ensure_dirs()

    if args.update:
        baseline = build_baseline()
        BASELINE_PATH.write_text(json.dumps(baseline, indent=2), encoding="utf-8")
        logger.info("Baseline written to %s", BASELINE_PATH)
        return

    failures = check(tolerance=args.tolerance)
    if failures:
        for failure in failures:
            print(f"REGRESSION: {failure}", file=sys.stderr)
        raise SystemExit(1)
    print("No regressions against the baseline.")


if __name__ == "__main__":
    main()
