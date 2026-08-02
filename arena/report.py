"""Turn result files into the tables and charts that go into the README.

Every number published by this project is produced here from `results/*.json`. Nothing
is typed by hand, so the README cannot drift away from the last run.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import config  # noqa: E402
from arena.metrics.bootstrap import paired_permutation_test  # noqa: E402
from arena.metrics.query_types import BUCKETS  # noqa: E402

logger = logging.getLogger(__name__)

HEADLINE_METRIC = "nDCG@10"
METRIC_ORDER = ["nDCG@10", "Recall@50", "MRR@10", "P@5"]

# Colour per strategy, kept stable across every chart so they can be read together.
COLOURS = {
    "bm25": "#4C78A8",
    "dense": "#F58518",
    "hybrid-rrf": "#54A24B",
    "dense+rerank": "#E45756",
    "colbert": "#B279A2",
    "hyde": "#9D755D",
}

START_MARKER = "<!-- BENCHMARK:START -->"
END_MARKER = "<!-- BENCHMARK:END -->"


def load_reports(results_dir: Path | None = None) -> dict[str, dict]:
    """Load every dataset report.

    The directory also holds the regression baseline and, after a smoke run, a partial
    report; neither belongs in the published tables.
    """
    results_dir = results_dir or config.RESULTS_DIR
    reports = {}
    for path in sorted(results_dir.glob("*.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        dataset = report.get("dataset")
        if dataset is None or dataset.endswith("-smoke"):
            continue
        reports[dataset] = report
    return reports


def format_results_table(report: dict) -> str:
    """Markdown table of every metric with its bootstrap interval."""
    strategies = report["strategies"]
    header = f"| Strategy | {' | '.join(METRIC_ORDER)} | s/query | API key |"
    separator = "|:---" * (len(METRIC_ORDER) + 3) + "|"

    ranked = sorted(
        strategies.items(),
        key=lambda item: -item[1]["metrics"].get(HEADLINE_METRIC, {}).get("mean", 0.0),
    )

    rows = []
    for name, data in ranked:
        cells = []
        for metric in METRIC_ORDER:
            values = data["metrics"].get(metric)
            if values is None:
                cells.append("-")
                continue
            cells.append(
                f"{values['mean']:.4f} <sub>[{values['ci_low']:.3f}, {values['ci_high']:.3f}]</sub>"
            )
        key = "yes" if data["requires_api_key"] else "no"
        rows.append(
            f"| `{name}` | {' | '.join(cells)} | {data['seconds_per_query']:.3f} | {key} |"
        )

    return "\n".join([header, separator, *rows])


def format_significance_table(report: dict, metric: str = HEADLINE_METRIC) -> str:
    """Pairwise p-values, so a difference can be called real or called noise."""
    names = sorted(report["strategies"])
    header = f"| | {' | '.join(f'`{n}`' for n in names)} |"
    separator = "|:---" * (len(names) + 1) + "|"

    rows = []
    for row_name in names:
        cells = []
        row_scores = report["strategies"][row_name]["per_query"].get(metric, {})
        for column_name in names:
            if row_name == column_name:
                cells.append("-")
                continue
            column_scores = report["strategies"][column_name]["per_query"].get(metric, {})
            p_value = paired_permutation_test(column_scores, row_scores)
            marker = "**" if p_value < 0.05 else ""
            cells.append(f"{marker}{p_value:.3f}{marker}")
        rows.append(f"| `{row_name}` | {' | '.join(cells)} |")

    return "\n".join([header, separator, *rows])


def format_query_type_table(report: dict, metric: str = HEADLINE_METRIC) -> str:
    """Per-bucket scores, so the reader can see where each strategy earns its average."""
    counts = report.get("query_types", {})
    buckets = [b for b in BUCKETS if counts.get(b)]
    if not buckets:
        return ""

    header = "| Strategy | " + " | ".join(
        f"{bucket} (n={counts[bucket]})" for bucket in buckets
    ) + " |"
    separator = "|:---" * (len(buckets) + 1) + "|"

    rows = []
    for name in sorted(report["strategies"]):
        values = report["strategies"][name].get("by_query_type", {}).get(metric, {})
        cells = [f"{values.get(bucket, 0.0):.4f}" for bucket in buckets]
        rows.append(f"| `{name}` | {' | '.join(cells)} |")

    return "\n".join([header, separator, *rows])


def chart_headline(reports: dict[str, dict], path: Path) -> None:
    """Headline metric per strategy and dataset, with the interval as an error bar."""
    datasets = list(reports)
    strategies = sorted(
        {name for report in reports.values() for name in report["strategies"]}
    )

    fig, ax = plt.subplots(figsize=(9, 5))
    width = 0.8 / max(len(strategies), 1)
    positions = np.arange(len(datasets))

    for offset, strategy in enumerate(strategies):
        means, lows, highs = [], [], []
        for dataset in datasets:
            values = (
                reports[dataset]["strategies"]
                .get(strategy, {})
                .get("metrics", {})
                .get(HEADLINE_METRIC, {})
            )
            mean = values.get("mean", 0.0)
            means.append(mean)
            lows.append(mean - values.get("ci_low", mean))
            highs.append(values.get("ci_high", mean) - mean)

        ax.bar(
            positions + offset * width,
            means,
            width,
            yerr=[lows, highs],
            capsize=4,
            label=strategy,
            color=COLOURS.get(strategy),
        )

    ax.set_xticks(positions + width * (len(strategies) - 1) / 2)
    ax.set_xticklabels(datasets)
    ax.set_ylabel(HEADLINE_METRIC)
    ax.set_title(f"{HEADLINE_METRIC} by strategy, with 95% bootstrap intervals")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    logger.info("Wrote %s", path.name)


def chart_per_query(report: dict, path: Path, metric: str = HEADLINE_METRIC) -> None:
    """Where BM25 beats dense and where it loses, query by query.

    An average hides this completely: two strategies with the same mean can disagree on
    almost every individual query.
    """
    strategies = report["strategies"]
    if "bm25" not in strategies or "dense" not in strategies:
        return

    bm25_scores = strategies["bm25"]["per_query"].get(metric, {})
    dense_scores = strategies["dense"]["per_query"].get(metric, {})
    shared = sorted(set(bm25_scores) & set(dense_scores))
    if not shared:
        return

    differences = np.array([dense_scores[qid] - bm25_scores[qid] for qid in shared])
    order = np.argsort(differences)
    sorted_differences = differences[order]

    fig, ax = plt.subplots(figsize=(10, 4.5))
    colours = ["#4C78A8" if d < 0 else "#F58518" for d in sorted_differences]
    ax.bar(range(len(sorted_differences)), sorted_differences, color=colours, width=1.0)
    ax.axhline(0, color="black", linewidth=0.8)

    bm25_wins = int((differences < 0).sum())
    dense_wins = int((differences > 0).sum())
    ties = int((differences == 0).sum())

    ax.set_xlabel(
        f"queries sorted by difference  "
        f"(BM25 better: {bm25_wins}, dense better: {dense_wins}, tied: {ties})"
    )
    ax.set_ylabel(f"dense minus BM25 ({metric})")
    ax.set_title(f"Per-query difference on {report['dataset']}: the average hides this")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    logger.info("Wrote %s", path.name)


def chart_query_types(report: dict, path: Path, metric: str = HEADLINE_METRIC) -> None:
    """Score per query bucket, which is where the strategies actually differ.

    BM25 has a precise signal when a query contains a rare term and nothing to
    discriminate with when it does not. The overall average averages that away.
    """
    strategies = report["strategies"]
    buckets = [b for b in BUCKETS if report.get("query_types", {}).get(b)]
    if not buckets:
        return

    names = sorted(strategies)
    fig, ax = plt.subplots(figsize=(9, 5))
    width = 0.8 / max(len(names), 1)
    positions = np.arange(len(buckets))

    for offset, name in enumerate(names):
        values = strategies[name].get("by_query_type", {}).get(metric, {})
        heights = [values.get(bucket, 0.0) for bucket in buckets]
        ax.bar(
            positions + offset * width,
            heights,
            width,
            label=name,
            color=COLOURS.get(name),
        )

    counts = report.get("query_types", {})
    labels = [f"{bucket}\n(n={counts.get(bucket, 0)})" for bucket in buckets]
    ax.set_xticks(positions + width * (len(names) - 1) / 2)
    ax.set_xticklabels(labels)
    ax.set_ylabel(metric)
    ax.set_title(f"{metric} by query type on {report['dataset']}")
    ax.legend(loc="best", fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    logger.info("Wrote %s", path.name)


def chart_significance(report: dict, path: Path, metric: str = HEADLINE_METRIC) -> None:
    """Matrix of pairwise p-values, coloured by significance."""
    names = sorted(report["strategies"])
    size = len(names)
    matrix = np.ones((size, size))

    for i, row_name in enumerate(names):
        row_scores = report["strategies"][row_name]["per_query"].get(metric, {})
        for j, column_name in enumerate(names):
            if i == j:
                continue
            column_scores = report["strategies"][column_name]["per_query"].get(metric, {})
            matrix[i, j] = paired_permutation_test(column_scores, row_scores)

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    image = ax.imshow(matrix, cmap="RdYlGn_r", vmin=0.0, vmax=0.2)

    ax.set_xticks(range(size), names, rotation=30, ha="right")
    ax.set_yticks(range(size), names)

    for i in range(size):
        for j in range(size):
            if i == j:
                ax.text(j, i, "-", ha="center", va="center", color="black")
                continue
            weight = "bold" if matrix[i, j] < 0.05 else "normal"
            ax.text(
                j,
                i,
                f"{matrix[i, j]:.3f}",
                ha="center",
                va="center",
                color="black",
                fontsize=9,
                fontweight=weight,
            )

    ax.set_title(f"Paired permutation p-values, {metric}\n(bold: p < 0.05)")
    fig.colorbar(image, ax=ax, label="p-value")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    logger.info("Wrote %s", path.name)


def build_markdown(reports: dict[str, dict]) -> str:
    """The whole benchmark section, ready to be spliced into the README."""
    lines: list[str] = []

    for dataset, report in reports.items():
        description = config.DATASETS.get(dataset, {}).get("description", "")
        lines.append(f"### {dataset}")
        lines.append("")
        lines.append(
            f"{description}. {report['documents']} documents, "
            f"{report['queries']} judged queries."
        )
        lines.append("")
        lines.append(format_results_table(report))
        lines.append("")
        lines.append("<details>")
        lines.append(
            f"<summary>Pairwise significance ({HEADLINE_METRIC}, "
            "paired permutation test)</summary>"
        )
        lines.append("")
        lines.append(format_significance_table(report))
        lines.append("")
        lines.append("</details>")
        lines.append("")

        by_type = format_query_type_table(report)
        if by_type:
            lines.append("<details>")
            lines.append(
                f"<summary>{HEADLINE_METRIC} by query type "
                "(bucketed by the rarest term in the query)</summary>"
            )
            lines.append("")
            lines.append(by_type)
            lines.append("")
            lines.append("</details>")
            lines.append("")

    any_report = next(iter(reports.values()))
    lines.append(
        f"Embeddings: `{any_report['embedding_model']}`, "
        f"reranker: `{any_report['reranker_model']}`, "
        f"top-k: {any_report['top_k']}, seed: {any_report['seed']}. "
        "Intervals are 95% percentile bootstrap over "
        f"{config.BOOTSTRAP_SAMPLES} resamples of the query set."
    )

    return "\n".join(lines)


def update_readme(markdown: str, readme: Path | None = None) -> bool:
    """Replace the block between the benchmark markers. Returns True if it changed."""
    readme = readme or config.BASE_DIR / "README.md"
    if not readme.exists():
        logger.warning("No README at %s", readme)
        return False

    content = readme.read_text(encoding="utf-8")
    if START_MARKER not in content or END_MARKER not in content:
        logger.warning("README has no benchmark markers, skipping")
        return False

    head, rest = content.split(START_MARKER, 1)
    _, tail = rest.split(END_MARKER, 1)
    updated = f"{head}{START_MARKER}\n\n{markdown}\n\n{END_MARKER}{tail}"

    if updated == content:
        return False
    readme.write_text(updated, encoding="utf-8")
    logger.info("Updated README benchmark section")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the benchmark report")
    parser.add_argument("--no-readme", action="store_true", help="only write charts")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    config.ensure_dirs()

    reports = load_reports()
    if not reports:
        raise SystemExit("No results found. Run the benchmark first.")

    chart_headline(reports, config.CHARTS_DIR / "headline.png")
    for dataset, report in reports.items():
        chart_per_query(report, config.CHARTS_DIR / f"per-query-{dataset}.png")
        chart_significance(report, config.CHARTS_DIR / f"significance-{dataset}.png")
        chart_query_types(report, config.CHARTS_DIR / f"query-types-{dataset}.png")

    markdown = build_markdown(reports)
    (config.RESULTS_DIR / "summary.md").write_text(markdown, encoding="utf-8")

    if not args.no_readme:
        update_readme(markdown)

    print(markdown)


if __name__ == "__main__":
    main()
