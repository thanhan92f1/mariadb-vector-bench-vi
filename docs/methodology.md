# Methodology

## Data

* **Synthetic (default):** `n + queries` points drawn as Gaussian blobs
  (σ = 0.15) around `--clusters` random unit-vector centres, seeded
  (`--seed`). Clustered data is harder for approximate search than uniform
  noise. Queries are held out from the same distribution (never in the base
  set).
* **Your embeddings:** `--npy file.npy` (2-D float array). A seeded random
  permutation splits it into base and query rows.

## Loading

For each configuration the table is recreated:

```sql
CREATE TABLE bench_vectors (
  id INT UNSIGNED NOT NULL PRIMARY KEY,
  v VECTOR(64) NOT NULL,
  VECTOR INDEX (v) M=16 DISTANCE=cosine   -- omitted for the baseline
) ENGINE=InnoDB;
```

Rows are inserted with `VEC_FromText('[…]')` through `executemany` in
batches of 500, committing after each batch. **Insert throughput** = rows /
wall-clock time of all batches, measured from the client, so it includes
network round trips, text parsing and index maintenance.

## Queries

```sql
SET SESSION mhnsw_ef_search = 40;
SELECT id FROM bench_vectors
ORDER BY VEC_DISTANCE_COSINE(v, VEC_FromText('[…]')) LIMIT 10;
```

The distance function matches the index `DISTANCE`, which the optimizer
needs to use the index. Ten queries are run first as a warm-up and discarded.
Each query's **latency** is client wall-clock time for execute + fetch,
single connection, sequential; p50/p95 use numpy percentiles.

## Recall

Ground truth is the exact top-k from numpy (float64) using the same metric
(euclidean, or cosine distance = 1 − cos). `recall@k` = mean over queries of
|returned ∩ true| / k. Distance ties can make the no-index baseline slightly
below 1.0.

## Limitations

* One client thread; no concurrency, no mixed read/write load.
* The CI run is small (5,000 × 64) on shared runners: numbers fluctuate and
  say nothing about larger datasets or production hardware.
* Server settings are container defaults; no tuning of buffer pool or
  `mhnsw_max_cache_size`.

---

**Tóm tắt (VI):** dữ liệu tổng hợp dạng cụm có seed (hoặc `.npy` của bạn);
mỗi cấu hình tạo lại bảng, ghi theo lô 500 dòng bằng `VEC_FromText`; độ trễ
đo phía client cho từng truy vấn tuần tự sau 10 truy vấn khởi động; recall@k
so với top-k chính xác tính bằng numpy cùng thước đo khoảng cách. Kết quả CI
chỉ phản ánh lần chạy nhỏ trên runner dùng chung.
