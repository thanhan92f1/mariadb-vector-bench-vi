> **English** | [Tiếng Việt](README.vi.md)

# mariadb-vector-bench-vi

A small, reproducible benchmark harness for **MariaDB Vector** (the `VECTOR`
type and HNSW `VECTOR INDEX`, available since MariaDB 11.7 and GA in 11.8 LTS).
It loads vectors, builds indexes with different `M` and `DISTANCE`, and
measures:

* insert throughput (rows/s, index maintained during inserts);
* query latency p50 / p95 for `ORDER BY VEC_DISTANCE_*(…) LIMIT k`;
* **recall@k** against exact nearest neighbours computed in numpy;
* the effect of the session variable `mhnsw_ef_search` (sweep);
* a no-index baseline (exact full scan inside the server).

Results are written to `results.csv`, `results.md` and
`recall_vs_latency.png`.

> An independent personal project. Not an official product of, and not
> endorsed by, the MariaDB Foundation or MariaDB plc. MariaDB is a trademark
> of MariaDB plc / MariaDB Foundation.

## Quick start

```bash
docker run -d --name mdb11 -p 127.0.0.1:3306:3306 \
  -e MARIADB_ROOT_PASSWORD=change-me -e MARIADB_DATABASE=vector_bench mariadb:11.8

pip install git+https://github.com/thanhan92f1/mariadb-vector-bench-vi
export MARIADB_HOST=127.0.0.1 MARIADB_PASSWORD=change-me
mvbench run --n 20000 --dim 128 --queries 300 --k 10 --m 8,16,32 \
  --distances cosine --ef 10,20,40,80,160,320 --out results
```

Use your own embeddings (any open model) by saving them as a 2-D `.npy`
array: `mvbench run --npy embeddings.npy --queries 300 …` (the last
`--queries` rows of a random permutation become the query set).

Options: `--n --dim --clusters --seed` (synthetic data), `--npy`,
`--queries --k`, `--m 8,16` (comma list, 3–200), `--distances
euclidean,cosine`, `--ef 10,20,…`, `--no-baseline`, `--out DIR`,
`--database` (or `MARIADB_DATABASE`). Connection: `MARIADB_HOST`,
`MARIADB_PORT`, `MARIADB_USER`, `MARIADB_PASSWORD`.

## What CI measures

Every push runs a **CI-size** configuration on a `mariadb:11.8` service
container on a GitHub-hosted runner (n = 5,000, dim = 64, 200 queries, k = 10,
M ∈ {8, 16}, euclidean and cosine, ef ∈ {10…160}). The table is in the job
summary and the full report is uploaded as the `benchmark-report` artifact.

These numbers describe that small run on shared CI hardware only. They are
not a statement about MariaDB performance in general or at larger scale; run
the harness on your own hardware and data before drawing conclusions.

## Methodology

See [docs/methodology.md](docs/methodology.md) (data generation, how recall
is computed, warm-up, what latency includes, known limitations).

## Development

```bash
pip install -e '.[dev]'
ruff check . && mypy && pytest -m "not integration"
MARIADB_HOST=127.0.0.1 MARIADB_PASSWORD=change-me pytest -m integration
```

## License

MIT — see [LICENSE](LICENSE).
