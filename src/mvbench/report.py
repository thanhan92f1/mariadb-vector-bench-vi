"""Write results as CSV, Markdown and a recall/latency plot."""

from __future__ import annotations

import csv
from collections.abc import Sequence
from dataclasses import asdict, fields
from pathlib import Path

from .runner import Result

COLUMNS = [f.name for f in fields(Result)]


def write_csv(results: Sequence[Result], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(asdict(r) for r in results)


def markdown(results: Sequence[Result]) -> str:
    header = "| " + " | ".join(COLUMNS) + " |"
    rule = "|" + "---|" * len(COLUMNS)
    rows = ["| " + " | ".join(str(v) for v in asdict(r).values()) + " |" for r in results]
    return "\n".join([header, rule, *rows]) + "\n"


def plot(results: Sequence[Result], path: Path) -> None:
    """Recall@k against p50 latency, one line per (distance, M)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.5))
    series: dict[str, list[Result]] = {}
    for r in results:
        series.setdefault(f"{r.distance}, M={r.m}", []).append(r)
    for label, rows in sorted(series.items()):
        ax.plot([r.p50_ms for r in rows], [r.recall for r in rows], marker="o", label=label)
        for r in rows:
            if r.ef_search != "-":
                ax.annotate(
                    r.ef_search,
                    (r.p50_ms, r.recall),
                    fontsize=7,
                    textcoords="offset points",
                    xytext=(3, 3),
                )
    first = results[0]
    ax.set_xlabel("p50 query latency (ms)")
    ax.set_ylabel(f"recall@{first.k}")
    ax.set_title(
        f"MariaDB {first.server_version}: n={first.n}, dim={first.dim} (labels: ef_search)"
    )
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def write_all(results: Sequence[Result], out: Path) -> None:
    if not results:
        raise ValueError("no results to write")
    out.mkdir(parents=True, exist_ok=True)
    write_csv(results, out / "results.csv")
    (out / "results.md").write_text(markdown(results), encoding="utf-8")
    plot(results, out / "recall_vs_latency.png")
