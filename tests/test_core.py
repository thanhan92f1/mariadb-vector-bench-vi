import numpy as np
import pytest

from mvbench import sql
from mvbench.data import clustered, load_npy, split
from mvbench.exact import distances, exact_topk, recall_at_k
from mvbench.report import markdown, write_all
from mvbench.runner import Result, percentile_ms


def test_clustered_is_deterministic() -> None:
    a = clustered(100, 8, seed=3)
    assert a.shape == (100, 8) and a.dtype == np.float32
    assert np.array_equal(a, clustered(100, 8, seed=3))
    assert not np.array_equal(a, clustered(100, 8, seed=4))
    with pytest.raises(ValueError):
        clustered(0, 8)


def test_split_and_npy(tmp_path) -> None:  # type: ignore[no-untyped-def]
    data = clustered(50, 4)
    base, queries = split(data, 10)
    assert base.shape == (40, 4) and queries.shape == (10, 4)
    path = tmp_path / "e.npy"
    np.save(path, data.astype(np.float64))
    assert load_npy(path).dtype == np.float32
    np.save(path, np.zeros(3))
    with pytest.raises(ValueError):
        load_npy(path)
    with pytest.raises(ValueError):
        split(data, 50)


@pytest.mark.parametrize("metric", ["euclidean", "cosine"])
def test_exact_topk_matches_naive(metric: str) -> None:
    base = clustered(200, 6, seed=1)
    queries = clustered(5, 6, seed=2)
    top = exact_topk(base, queries, 5, metric)  # type: ignore[arg-type]
    for qi, q in enumerate(queries):
        if metric == "euclidean":
            naive = [float(np.linalg.norm(q - b)) for b in base]
        else:
            naive = [1 - float(q @ b / np.linalg.norm(q) / np.linalg.norm(b)) for b in base]
        assert list(top[qi]) == list(np.argsort(naive, kind="stable")[:5])


def test_distances_shape_and_identity() -> None:
    v = clustered(4, 3)
    d = distances(v, v, "euclidean")
    assert d.shape == (4, 4)
    assert np.allclose(np.diag(d), 0, atol=1e-6)
    assert np.allclose(np.diag(distances(v, v, "cosine")), 0, atol=1e-6)


def test_recall() -> None:
    truth = np.array([[1, 2], [3, 4]])
    assert recall_at_k([[1, 2], [3, 4]], truth) == 1.0
    assert recall_at_k([[2, 9], [9, 9]], truth) == 0.25
    with pytest.raises(ValueError):
        recall_at_k([[1, 2]], truth)


def test_sql_builders() -> None:
    ddl = sql.create_table("t", 32, "cosine", 16)
    assert "v VECTOR(32) NOT NULL" in ddl
    assert "VECTOR INDEX (v) M=16 DISTANCE=cosine" in ddl
    assert "VECTOR INDEX" not in sql.create_table("t", 32, "cosine", None)
    assert sql.knn("t", "euclidean", 10) == (
        "SELECT id FROM `t` ORDER BY VEC_DISTANCE_EUCLIDEAN(v, VEC_FromText(%s)) LIMIT 10"
    )
    assert sql.vec_text(np.array([0.5, -1.0], dtype=np.float32)) == "[0.5,-1]"
    for bad in [
        lambda: sql.create_table("t", 8, "cosine", 2),
        lambda: sql.ident("a;b"),
        lambda: sql.knn("t", "cosine", 0),
    ]:
        with pytest.raises(ValueError):
            bad()


def test_percentile() -> None:
    assert percentile_ms([0.001, 0.002, 0.003], 50) == pytest.approx(2.0)
    with pytest.raises(ValueError):
        percentile_ms([], 50)


def _result(ef: str, recall: float) -> Result:
    return Result("11.8.5-MariaDB", "cosine", "8", ef, 100, 8, 10, 5, 1000.0, 0.5, 0.9, recall)


def test_reports(tmp_path) -> None:  # type: ignore[no-untyped-def]
    results = [_result("10", 0.8), _result("40", 0.97)]
    md = markdown(results)
    assert md.splitlines()[0].startswith("| server_version | distance")
    assert len(md.splitlines()) == 4
    write_all(results, tmp_path)
    assert (tmp_path / "results.csv").read_text().count("\n") == 3
    assert (tmp_path / "recall_vs_latency.png").stat().st_size > 1000
    with pytest.raises(ValueError):
        write_all([], tmp_path)
