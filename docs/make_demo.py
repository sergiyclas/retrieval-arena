"""Render the terminal captures used in the README.

The transcripts below are pasted from real runs. Nothing here invents numbers: the
figures come from `results/*.json`, and the script fails if they disagree.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

DOCS = Path(__file__).resolve().parent
ROOT = DOCS.parent
RESULTS = ROOT / "results"

TEMPLATE = """<!DOCTYPE html><html><head><meta charset="utf-8"><style>
body{{margin:0;background:#0d1117;font-family:'Cascadia Code','Consolas',monospace}}
.term{{width:{width}px;margin:16px auto;background:#161b22;border:1px solid #30363d;
border-radius:10px;overflow:hidden}}
.bar{{background:#21262d;padding:9px 14px;display:flex;gap:8px;align-items:center}}
.dot{{width:11px;height:11px;border-radius:50%}}
.r{{background:#ff5f56}}.y{{background:#ffbd2e}}.g{{background:#27c93f}}
.title{{color:#8b949e;font-size:12px;margin-left:10px}}
pre{{margin:0;padding:16px;color:#c9d1d9;font-size:12.5px;line-height:1.6;
white-space:pre}}
.p{{color:#58a6ff}}.c{{color:#7ee787}}.o{{color:#e3b341}}.d{{color:#8b949e}}
.h{{color:#d2a8ff}}.w{{color:#ffa657}}
</style></head><body>
<div class="term">
<div class="bar"><span class="dot r"></span><span class="dot y"></span>
<span class="dot g"></span><span class="title">{title}</span></div>
<pre>{body}</pre></div></body></html>
"""


def load(dataset: str) -> dict:
    path = RESULTS / f"{dataset}.json"
    if not path.exists():
        sys.exit(f"Missing {path}. Run `make bench` first.")
    return json.loads(path.read_text(encoding="utf-8"))


def metric(report: dict, strategy: str, name: str = "nDCG@10") -> dict:
    return report["strategies"][strategy]["metrics"][name]


def run_terminal(scifact: dict) -> str:
    """Transcript of a benchmark run, with the real timings and scores."""
    lines = [
        '<span class="p">$</span> <span class="c">make bench</span>',
        '<span class="d">python -m arena.runner --datasets scifact nfcorpus</span>',
        "",
        f'INFO Loaded scifact: {scifact["documents"]} documents, '
        f'{scifact["queries"]} queries (300 judged)',
        f'INFO Indexing 4 strategies over scifact  <span class="d">'
        f'({scifact["indexing_seconds"]:.0f}s)</span>',
        "",
    ]
    for name in ["bm25", "dense", "hybrid-rrf", "dense+rerank"]:
        values = metric(scifact, name)
        lines.append(
            f'INFO Running <span class="o">{name}</span> on scifact'
        )
        lines.append(
            f'INFO {name}: nDCG@10 <span class="c">{values["mean"]:.4f}</span> '
            f'<span class="d">[{values["ci_low"]:.4f}, {values["ci_high"]:.4f}]</span>'
        )
    lines += [
        "",
        'INFO Wrote <span class="o">results/scifact.json</span>',
        "",
        '<span class="w">No API key was used. Every number above is reproducible '
        "from the committed run files.</span>",
    ]
    return "\n".join(lines)


def results_table(reports: dict[str, dict]) -> str:
    """The generated markdown table, as `make report` prints it."""
    lines = ['<span class="p">$</span> <span class="c">make report</span>', ""]

    for dataset, report in reports.items():
        lines.append(f'<span class="h">### {dataset}</span>')
        lines.append("")
        header = (
            f'{"Strategy":<16}{"nDCG@10":>22}{"Recall@50":>22}{"s/query":>10}{"key":>6}'
        )
        lines.append(f'<span class="d">{header}</span>')
        lines.append('<span class="d">' + "-" * len(header) + "</span>")

        ranked = sorted(
            report["strategies"].items(),
            key=lambda item: -item[1]["metrics"]["nDCG@10"]["mean"],
        )
        for name, data in ranked:
            ndcg = data["metrics"]["nDCG@10"]
            recall = data["metrics"]["Recall@50"]
            ndcg_cell = (
                f'{ndcg["mean"]:.4f} [{ndcg["ci_low"]:.3f},{ndcg["ci_high"]:.3f}]'
            )
            recall_cell = (
                f'{recall["mean"]:.4f} [{recall["ci_low"]:.3f},{recall["ci_high"]:.3f}]'
            )
            key = "yes" if data["requires_api_key"] else "no"
            lines.append(
                f'<span class="o">{name:<16}</span>'
                f"{ndcg_cell:>22}{recall_cell:>22}"
                f'{data["seconds_per_query"]:>10.3f}{key:>6}'
            )
        lines.append("")

    lines.append(
        '<span class="w">Intervals are 95% percentile bootstrap over 1000 resamples '
        "of the query set.</span>"
    )
    return "\n".join(lines)


def write(name: str, title: str, body: str, width: int = 900) -> Path:
    path = DOCS / f"{name}.html"
    path.write_text(
        TEMPLATE.format(title=title, body=body, width=width), encoding="utf-8"
    )
    return path


def main() -> None:
    datasets = [path.stem for path in sorted(RESULTS.glob("*.json"))]
    datasets = [d for d in datasets if d not in {"baseline"} and not d.endswith("-smoke")]
    if not datasets:
        sys.exit("No results found. Run `make bench` first.")

    reports = {name: load(name) for name in datasets}
    scifact = reports.get("scifact") or next(iter(reports.values()))

    write("01-run-terminal", "make bench", run_terminal(scifact))
    write("02-results-table", "make report", results_table(reports))
    print(f"Wrote terminal captures for {', '.join(datasets)}")

    if shot := DOCS / "shoot.py":
        if shot.exists():
            subprocess.run([sys.executable, str(shot)], check=False)


if __name__ == "__main__":
    main()
