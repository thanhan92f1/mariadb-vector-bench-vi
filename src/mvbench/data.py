"""Benchmark datasets: synthetic clustered vectors or a user-supplied ``.npy``."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

Matrix = NDArray[np.float32]


def clustered(n: int, dim: int, clusters: int = 32, spread: float = 0.15, seed: int = 0) -> Matrix:
    """Gaussian blobs around ``clusters`` random unit-vector centres.

    Clustered data is harder for approximate search than uniform noise and
    closer to what sentence embeddings look like. Deterministic for a seed.
    """
    if n < 1 or dim < 1 or clusters < 1:
        raise ValueError("n, dim and clusters must be positive")
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(clusters, dim))
    centres /= np.linalg.norm(centres, axis=1, keepdims=True)
    labels = rng.integers(0, clusters, size=n)
    points = centres[labels] + rng.normal(scale=spread, size=(n, dim))
    return points.astype(np.float32)


def load_npy(path: Path) -> Matrix:
    """Load a 2-D float array (e.g. embeddings produced by any open model)."""
    array = np.load(path, allow_pickle=False)
    if array.ndim != 2:
        raise ValueError(f"{path}: expected a 2-D array, got shape {array.shape}")
    return np.ascontiguousarray(array, dtype=np.float32)


def split(vectors: Matrix, queries: int, seed: int = 1) -> tuple[Matrix, Matrix]:
    """Hold out ``queries`` rows as queries; the rest is the indexed base set."""
    if not 0 < queries < len(vectors):
        raise ValueError("queries must be between 1 and len(vectors) - 1")
    order = np.random.default_rng(seed).permutation(len(vectors))
    return vectors[order[queries:]], vectors[order[:queries]]
