"""Small end-to-end run against MariaDB 11.8 (set MARIADB_HOST)."""

import os

import pytest

from mvbench.cli import _connect
from mvbench.data import clustered, split
from mvbench.runner import Config, benchmark

pytestmark = pytest.mark.integration


@pytest.fixture()
def conn():  # type: ignore[no-untyped-def]
    if not os.environ.get("MARIADB_HOST"):
        pytest.skip("MARIADB_HOST not set")
    connection = _connect(os.environ.get("MARIADB_DATABASE", "vector_bench"))
    yield connection
    connection.close()


def test_small_benchmark(conn) -> None:  # type: ignore[no-untyped-def]
    base, queries = split(clustered(1020, 16, clusters=8, seed=5), 20)
    configs = [Config("euclidean", None), Config("euclidean", 8), Config("cosine", 8)]
    results = benchmark(conn, base, queries, configs, ef_values=[10, 200], k=5, table="it_vec")
    by_key = {(r.distance, r.m, r.ef_search): r for r in results}
    assert by_key[("euclidean", "none", "-")].recall >= 0.99  # full scan is exact
    assert by_key[("euclidean", "8", "200")].recall >= 0.9
    assert by_key[("cosine", "8", "200")].recall >= 0.9
    assert all(r.p95_ms >= r.p50_ms > 0 for r in results)
    assert all(r.insert_rows_per_s > 0 for r in results)
