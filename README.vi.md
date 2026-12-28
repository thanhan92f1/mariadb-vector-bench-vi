> [English](README.md) | **Tiếng Việt**

# mariadb-vector-bench-vi

Bộ công cụ đo hiệu năng nhỏ gọn, chạy lại được, cho **MariaDB Vector** (kiểu
dữ liệu `VECTOR` và chỉ mục HNSW `VECTOR INDEX`, có từ MariaDB 11.7 và chính
thức ổn định (GA) ở bản 11.8 LTS). Công cụ nạp vector, dựng chỉ mục với các
giá trị `M` và `DISTANCE` khác nhau, rồi đo:

* tốc độ ghi (dòng/giây, chỉ mục được cập nhật trong lúc ghi);
* độ trễ truy vấn p50 / p95 cho `ORDER BY VEC_DISTANCE_*(…) LIMIT k`;
* **recall@k** so với láng giềng gần nhất chính xác tính bằng numpy;
* ảnh hưởng của biến phiên `mhnsw_ef_search` (quét nhiều giá trị);
* mốc so sánh không có chỉ mục (quét toàn bảng chính xác trong máy chủ).

Kết quả ghi ra `results.csv`, `results.md` và `recall_vs_latency.png`.

> Dự án cá nhân độc lập. Không phải sản phẩm chính thức của, và không được
> MariaDB Foundation hay MariaDB plc bảo trợ. MariaDB là nhãn hiệu của
> MariaDB plc / MariaDB Foundation.

## Bắt đầu nhanh

```bash
docker run -d --name mdb11 -p 127.0.0.1:3306:3306 \
  -e MARIADB_ROOT_PASSWORD=change-me -e MARIADB_DATABASE=vector_bench mariadb:11.8

pip install git+https://github.com/thanhan92f1/mariadb-vector-bench-vi
export MARIADB_HOST=127.0.0.1 MARIADB_PASSWORD=change-me
mvbench run --n 20000 --dim 128 --queries 300 --k 10 --m 8,16,32 \
  --distances cosine --ef 10,20,40,80,160,320 --out results
```

Muốn dùng embedding của riêng bạn (từ bất kỳ mô hình mở nào), hãy lưu thành
mảng `.npy` hai chiều: `mvbench run --npy embeddings.npy --queries 300 …`
(sau khi hoán vị ngẫu nhiên, `--queries` dòng được tách ra làm tập truy vấn).

Tuỳ chọn: `--n --dim --clusters --seed` (dữ liệu tổng hợp), `--npy`,
`--queries --k`, `--m 8,16` (danh sách, 3–200), `--distances
euclidean,cosine`, `--ef 10,20,…`, `--no-baseline`, `--out DIR`,
`--database` (hoặc `MARIADB_DATABASE`). Kết nối: `MARIADB_HOST`,
`MARIADB_PORT`, `MARIADB_USER`, `MARIADB_PASSWORD`.

## CI đo những gì

Mỗi lần push, CI chạy một cấu hình **cỡ nhỏ** trên container dịch vụ
`mariadb:11.8` của runner GitHub (n = 5.000, dim = 64, 200 truy vấn,
k = 10, M ∈ {8, 16}, euclidean và cosine, ef ∈ {10…160}). Bảng kết quả nằm
trong phần tóm tắt của job, báo cáo đầy đủ được tải lên thành artifact
`benchmark-report`.

Các con số này chỉ mô tả lần chạy nhỏ đó trên phần cứng CI dùng chung. Chúng
không phải là nhận định về hiệu năng MariaDB nói chung hay ở quy mô lớn hơn;
hãy chạy công cụ trên phần cứng và dữ liệu của bạn trước khi kết luận.

## Phương pháp

Xem [docs/methodology.md](docs/methodology.md) (cách sinh dữ liệu, cách tính
recall, khởi động nóng, độ trễ gồm những gì, các giới hạn đã biết). Tài liệu
phương pháp viết bằng tiếng Anh kèm tóm tắt tiếng Việt.

## Phát triển

```bash
pip install -e '.[dev]'
ruff check . && mypy && pytest -m "not integration"
MARIADB_HOST=127.0.0.1 MARIADB_PASSWORD=change-me pytest -m integration
```

## Giấy phép

MIT — xem [LICENSE](LICENSE).
