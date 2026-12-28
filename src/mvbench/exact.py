"""Exact (brute-force) nearest neighbours in numpy: the recall ground truth."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from .data import Matrix

Distance = Literal["euclidean", "cosine"]


def distances(base: Matrix, queries: Matrix, distance: Distance) -> NDArray[np.float64]:
    """Matrix of distances, shape ``(len(queries), len(base))``."""
    b = base.astype(np.float64)
    q = queries.astype(np.float64)
    if distance == "euclidean":
        squared = (q**2).sum(1)[:, None] + (b**2).sum(1)[None, :] - 2 * q @ b.T
        euclid: NDArray[np.float64] = np.sqrt(np.maximum(squared, 0.0))
        return euclid
    norms = np.linalg.norm(q, axis=1)[:, None] * np.linalg.norm(b, axis=1)[None, :]
    cosine: NDArray[np.float64] = 1.0 - (q @ b.T) / np.maximum(norms, 1e-12)
    return cosine


def exact_topk(base: Matrix, queries: Matrix, k: int, distance: Distance) -> NDArray[np.int64]:
    """Row indexes of the ``k`` nearest base vectors for each query."""
    if not 0 < k <= len(base):
        raise ValueError("k must be between 1 and len(base)")
    d = distances(base, queries, distance)
    part = np.argpartition(d, k - 1, axis=1)[:, :k]
    order = np.take_along_axis(d, part, axis=1).argsort(axis=1, kind="stable")
    return np.take_along_axis(part, order, axis=1).astype(np.int64)


def recall_at_k(found: Sequence[Sequence[int]], truth: NDArray[np.int64]) -> float:
    """Mean fraction of the true top-k present in the returned top-k."""
    if len(found) != len(truth):
        raise ValueError("found and truth must have the same number of queries")
    k = int(truth.shape[1])
    hits: int = sum(len(set(f[:k]) & set(t.tolist())) for f, t in zip(found, truth, strict=True))
    return hits / (k * len(truth))
