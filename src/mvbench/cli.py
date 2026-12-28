"""``mvbench`` command line."""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

from . import __version__
from .data import clustered, load_npy, split
from .exact import Distance
from .report import markdown, write_all
from .runner import Config, benchmark


def _ints(value: str) -> list[int]:
    return [int(x) for x in value.split(",") if x]


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="mvbench", description="Benchmark MariaDB Vector.")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="run a benchmark")
    run.add_argument("--n", type=int, default=10_000, help="vectors (synthetic data)")
    run.add_argument("--dim", type=int, default=64)
    run.add_argument("--clusters", type=int, default=32)
    run.add_argument("--npy", type=Path, help="use embeddings from a .npy file instead")
    run.add_argument("--queries", type=int, default=200)
    run.add_argument("--k", type=int, default=10)
    run.add_argument("--m", type=_ints, default=[8, 16], help="comma list of M values")
    run.add_argument("--distances", default="euclidean,cosine")
    run.add_argument("--ef", type=_ints, default=[10, 20, 40, 80, 160])
    run.add_argument("--no-baseline", action="store_true", help="skip the no-index run")
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--out", type=Path, default=Path("results"))
    run.add_argument("--database", default=os.environ.get("MARIADB_DATABASE", "vector_bench"))
    return p


def _connect(database: str) -> Any:
    import pymysql

    return pymysql.connect(
        host=os.environ.get("MARIADB_HOST", "127.0.0.1"),
        port=int(os.environ.get("MARIADB_PORT", "3306")),
        user=os.environ.get("MARIADB_USER", "root"),
        password=os.environ.get("MARIADB_PASSWORD", ""),
        database=database,
        charset="utf8mb4",
    )


def configs(distances: Sequence[Distance], ms: Sequence[int], baseline: bool) -> list[Config]:
    result = [Config(d, None) for d in distances] if baseline else []
    result += [Config(d, m) for d in distances for m in ms]
    return result


def run(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    names = [d.strip() for d in args.distances.split(",") if d.strip()]
    if not names or any(d not in ("euclidean", "cosine") for d in names):
        raise ValueError("--distances must be a comma list of euclidean,cosine")
    distances = [cast(Distance, d) for d in names]
    vectors = (
        load_npy(args.npy)
        if args.npy
        else clustered(args.n + args.queries, args.dim, args.clusters, seed=args.seed)
    )
    base, queries = split(vectors, args.queries, seed=args.seed + 1)
    conn = _connect(args.database)
    try:
        results = benchmark(
            conn, base, queries, configs(distances, args.m, not args.no_baseline), args.ef, args.k
        )
    finally:
        conn.close()
    write_all(results, args.out)
    sys.stdout.write(markdown(results))
    return 0


def main() -> None:
    try:
        raise SystemExit(run())
    except ValueError as exc:
        sys.stderr.write(f"error: {exc}\n")
        raise SystemExit(2) from exc
