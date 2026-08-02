"""Report loading and table generation."""

import json

from arena.report import format_query_type_table, load_reports


def write(path, payload):
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_baseline_file_is_not_treated_as_a_report(tmp_path):
    """`results/` holds the baseline next to the reports, and it has no dataset field."""
    write(tmp_path / "scifact.json", {"dataset": "scifact", "strategies": {}})
    write(tmp_path / "baseline.json", {"scifact": {"bm25": 0.5}})

    reports = load_reports(tmp_path)

    assert set(reports) == {"scifact"}


def test_smoke_reports_are_skipped(tmp_path):
    write(tmp_path / "scifact.json", {"dataset": "scifact", "strategies": {}})
    write(tmp_path / "scifact-smoke.json", {"dataset": "scifact-smoke", "strategies": {}})

    reports = load_reports(tmp_path)

    assert set(reports) == {"scifact"}


def test_query_type_table_lists_only_populated_buckets():
    report = {
        "query_types": {"rare-term": 251, "mixed": 49, "common-words": 0},
        "strategies": {
            "bm25": {"by_query_type": {"nDCG@10": {"rare-term": 0.7, "mixed": 0.4}}},
        },
    }

    table = format_query_type_table(report)

    assert "rare-term (n=251)" in table
    assert "mixed (n=49)" in table
    assert "common-words" not in table


def test_query_type_table_is_empty_without_buckets():
    assert format_query_type_table({"query_types": {}, "strategies": {}}) == ""
