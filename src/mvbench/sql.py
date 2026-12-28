"""SQL text for MariaDB Vector (11.7+, GA in 11.8)."""

from __future__ import annotations

import re

import numpy as np

from .exact import Distance

DISTANCE_FUNCTIONS: dict[Distance, str] = {
    "euclidean": "VEC_DISTANCE_EUCLIDEAN",
    "cosine": "VEC_DISTANCE_COSINE",
}
_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
M_RANGE = (3, 200)


def ident(name: str) -> str:
    if not _IDENT_RE.match(name):
        raise ValueError(f"invalid SQL identifier: {name!r}")
    return f"`{name}`"


def create_table(table: str, dim: int, distance: Distance, m: int | None) -> str:
    """``CREATE TABLE`` with an HNSW index, or without one when ``m is None``."""
    if dim < 1:
        raise ValueError("dim must be positive")
    index = ""
    if m is not None:
        if not M_RANGE[0] <= m <= M_RANGE[1]:
            raise ValueError(f"M must be in {M_RANGE}")
        index = f",\n  VECTOR INDEX (v) M={m} DISTANCE={distance}"
    return (
        f"CREATE TABLE {ident(table)} (\n"
        "  id INT UNSIGNED NOT NULL PRIMARY KEY,\n"
        f"  v VECTOR({dim}) NOT NULL{index}\n"
        ") ENGINE=InnoDB"
    )


def insert(table: str) -> str:
    return f"INSERT INTO {ident(table)} (id, v) VALUES (%s, VEC_FromText(%s))"


def knn(table: str, distance: Distance, k: int) -> str:
    """Top-k query in the form the optimizer can answer from the index."""
    if k < 1:
        raise ValueError("k must be positive")
    fn = DISTANCE_FUNCTIONS[distance]
    return f"SELECT id FROM {ident(table)} ORDER BY {fn}(v, VEC_FromText(%s)) LIMIT {int(k)}"


def vec_text(vector: np.ndarray) -> str:
    """``[x1,x2,...]`` with float32 round-trip precision, for ``VEC_FromText``."""
    return "[" + ",".join(f"{float(x):.9g}" for x in vector) + "]"
