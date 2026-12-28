"""Run one benchmark: load, index, query, compare with exact search."""

from __future__ import annotations

import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import sql
from .data import Matrix
from .exact import Distance, exact_topk, recall_at_k


@dataclass(frozen=True)
class Config:
    distance: Distance
    m: int | None  # None = no index (exact full scan in the server)


@dataclass(frozen=True)
class Result:
    server_version: str
    distance: str
    m: str
    ef_search: str
    n: int
    dim: int
    queries: int
    k: int
    insert_rows_per_s: float
    p50_ms: float
    p95_ms: float
    recall: float


def percentile_ms(samples: Sequence[float], q: float) -> float:
    if not samples:
        raise ValueError("no samples")
    return float(np.percentile(np.asarray(samples) * 1000.0, q))


def _batches(rows: list[tuple[int, str]], size: int) -> Iterable[list[tuple[int, str]]]:
    for start in range(0, len(rows), size):
        yield rows[start : start + size]


def load(conn: Any, table: str, base: Matrix, cfg: Config, batch: int = 500) -> float:
    """(Re)create the table, insert all rows, return rows per second."""
    rows = [(i, sql.vec_text(v)) for i, v in enumerate(base)]
    with conn.cursor() as cur:
        cur.execute(f"DROP TABLE IF EXISTS {sql.ident(table)}")
        cur.execute(sql.create_table(table, base.shape[1], cfg.distance, cfg.m))
        started = time.perf_counter()
        for chunk in _batches(rows, batch):
            cur.executemany(sql.insert(table), chunk)
            conn.commit()
        elapsed = time.perf_counter() - started
    return len(rows) / elapsed


def run_queries(
    conn: Any, table: str, queries: Matrix, distance: Distance, k: int, ef: int | None
) -> tuple[list[list[int]], list[float]]:
    found: list[list[int]] = []
    latencies: list[float] = []
    statement = sql.knn(table, distance, k)
    with conn.cursor() as cur:
        if ef is not None:
            cur.execute("SET SESSION mhnsw_ef_search = %s", (ef,))
        for q in queries:
            text = sql.vec_text(q)
            started = time.perf_counter()
            cur.execute(statement, (text,))
            ids = [int(row[0]) for row in cur.fetchall()]
            latencies.append(time.perf_counter() - started)
            found.append(ids)
    return found, latencies


def server_version(conn: Any) -> str:
    with conn.cursor() as cur:
        cur.execute("SELECT VERSION()")
        return str(cur.fetchone()[0])


def benchmark(
    conn: Any,
    base: Matrix,
    queries: Matrix,
    configs: Sequence[Config],
    ef_values: Sequence[int],
    k: int,
    table: str = "bench_vectors",
) -> list[Result]:
    """Run every config; indexed configs are swept over ``ef_values``."""
    version = server_version(conn)
    truth = {d: exact_topk(base, queries, k, d) for d in {c.distance for c in configs}}
    results: list[Result] = []
    for cfg in configs:
        throughput = load(conn, table, base, cfg)
        sweep: Sequence[int | None] = list(ef_values) if cfg.m is not None else [None]
        for ef in sweep:
            run_queries(conn, table, queries[: min(10, len(queries))], cfg.distance, k, ef)
            found, latencies = run_queries(conn, table, queries, cfg.distance, k, ef)
            results.append(
                Result(
                    server_version=version,
                    distance=cfg.distance,
                    m="none" if cfg.m is None else str(cfg.m),
                    ef_search="-" if ef is None else str(ef),
                    n=len(base),
                    dim=base.shape[1],
                    queries=len(queries),
                    k=k,
                    insert_rows_per_s=round(throughput, 1),
                    p50_ms=round(percentile_ms(latencies, 50), 3),
                    p95_ms=round(percentile_ms(latencies, 95), 3),
                    recall=round(recall_at_k(found, truth[cfg.distance]), 4),
                )
            )
    with conn.cursor() as cur:
        cur.execute(f"DROP TABLE IF EXISTS {sql.ident(table)}")
    return results
