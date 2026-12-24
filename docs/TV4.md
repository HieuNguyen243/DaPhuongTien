# Phần TV4 — Lập chỉ mục vector MFCC bằng cây k-d

Module TV4 tự cài đặt hoàn toàn cây k-d (`KDTree`), chuẩn hóa z-score (`VectorScaler`), quét tuyến tính Euclid đối chiếu (phương án B — `brute_force_search`) và vòng đời quản lý phiên bản/xây lại chỉ mục (`AudioVectorIndex`). Chạy trên Python 3.12 chỉ với thư viện chuẩn và `numpy`; không dùng `scipy.spatial.KDTree`, `sklearn.neighbors`, `FAISS`, `pickle` và không import `tv2` (tránh phụ thuộc `python_speech_features` khi chỉ thao tác trên vector `.npy`).

## Cấu trúc module

- `tv4/config.py`: cấu hình cố định `IndexConfig` (`dim=13`, `feature_version="mfcc_psf_v1"`, `scaler_eps=1e-8`, `index_format_version=1`).
- `tv4/vector.py`: kiểm tra `audio_id`, rút gọn ma trận MFCC `(T, 13)` sang vector trung bình `(13,)` khớp bit-for-bit với `tv2.mfcc.mean_vector`, và lớp `VectorScaler` chuẩn hóa z-score lưu/đọc JSON.
- `tv4/kdtree.py`: `squared_euclidean`, `euclidean_distance`, `_MaxHeapItem` (phá hòa cố định theo `(dist_sq, audio_id)`), `brute_force_search` (phương án B), `KDTree` (chia trung vị theo chu kỳ trục `depth % dim`, cắt nhánh chính xác bằng `<=`, tuần tự hóa JSON phẳng không dùng `pickle`).
- `tv4/index.py`: `AudioVectorIndex` quản lý `gallery_revision`, `index_version`, `built_revision`, `status` (`empty`/`stale`/`ready`), thêm/xóa/thay thế nguyên tử, tách `update_metadata` không kích hoạt rebuild, lazy rebuild khi truy vấn, snapshot `index_snapshot.json` + `vectors.npz` (`allow_pickle=False`), ghi bảng `index_meta` vào SQLite, và nạp trực tiếp từ `results/mfcc_manifest.csv`.
- `tv4/__main__.py`: CLI gồm `demo-2d`, `query`, `build`.
- `tv4/evaluation.py`: đánh giá thực nghiệm trên 450 clip thật (tách gallery/query theo fold và recording ID chống rò rỉ), đối chiếu 100% B vs C và kiểm chứng cập nhật động.
- `tests/test_tv4_kdtree.py`: 11 bài kiểm thử `unittest` (chạy được bằng cả `python -m unittest` và `pytest`).

## Cách chạy

```powershell
# Chạy 11 kiểm thử đơn vị và tích hợp
python -m unittest tests/test_tv4_kdtree.py -v

# Minh họa cây k-d 2D tính tay (cắt nhánh qua mặt phẳng x = 5)
python -m tv4 demo-2d

# Xây chỉ mục từ manifest TV2 (thêm --output <dir> nếu muốn lưu snapshot)
python -m tv4 build

# Truy vấn Top-10 cho một clip có sẵn (loại chính nó, đối chiếu B vs C)
python -m tv4 query dog_bark/102547-3-0-2 --top-l 10 --exclude-self --compare-brute
python -m tv4 query sea_waves/5-208810-A-11 --top-l 10 --exclude-self --compare-brute

# Chạy benchmark đầy đủ trên 450 clip (ghi results/kdtree_benchmark.csv & kdtree_sample_query.csv)
python -m tv4.evaluation
```

## Dùng trong Python (bàn giao cho TV5 & Streamlit)

```python
from pathlib import Path
from tv4 import AudioVectorIndex

# 1. Nạp vector .npy từ manifest TV2 và xây cây k-d
index = AudioVectorIndex.from_mfcc_manifest("results/mfcc_manifest.csv", build=True)

# 2. Truy vấn Top-L (tự chuẩn hóa query bằng scaler đã fit trên gallery)
q_vec = index.get_record("sea_waves/5-208810-A-11").raw_vector
res_c = index.query(q_vec, top_l=20, method="kdtree")       # Phương án C
res_b = index.query(q_vec, top_l=20, method="brute_force")  # Phương án B
assert [c.audio_id for c in res_c.candidates] == [c.audio_id for c in res_b.candidates]

# 3. Cập nhật kho an toàn
index.update_metadata("sea_waves/5-208810-A-11", note="da kiem tra")  # KHÔNG rebuild
index.remove("sea_waves/5-208810-A-11")   # gallery_revision += 1, status = "stale"
res_next = index.query(q_vec, top_l=20)   # Tự động lazy rebuild (res_next.rebuilt == True)

# 4. Lưu/tải snapshot an toàn (không dùng pickle) và ghi metadata SQLite
index.save_snapshot(Path("storage/index_v1"))
restored = AudioVectorIndex.load_snapshot(Path("storage/index_v1"))
restored.write_sqlite_meta("storage/app.db", scaler_path="storage/index_v1/index_snapshot.json")
```

## Công thức cốt lõi

- Vector tóm tắt 13 chiều: `v[r] = (1/T) * sum_{t=0}^{T-1} F[t, r]`, tính trung bình bằng `float64` rồi ép `float32`.
- Chuẩn hóa z-score (chỉ fit trên gallery): `z[r] = (v[r] - mu[r]) / max(sigma[r], eps)` với `eps = 1e-8`, `ddof = 0`.
- Bình phương khoảng cách Euclid (`float64`, dùng chung cho B và C): `d^2(q, x) = sum_{r=0}^{D-1} (q[r] - x[r])^2`.
- Trục chia tại độ sâu `depth`: `axis = depth % D`, chọn trung vị `mid = len(subset) // 2` sau khi sắp tăng theo `(point[axis], audio_id)`.
- Điều kiện xét nhánh xa (cắt nhánh chính xác): chỉ đi vào nhánh xa khi `len(heap) < L` hoặc `(q[axis] - p[axis])^2 <= heap[0].dist_sq`. Dấu `<=` bảo đảm giữ đúng cả điểm hòa trên biên.

## Kết quả thực nghiệm thật (`results/kdtree_benchmark.csv`)

Tách dữ liệu chống rò rỉ từ `dataset/metadata.csv`: UrbanSound8K fold 1–8 vào gallery, fold 9–10 vào query; ESC-50 fold 1–4 vào gallery, fold 5 vào query. Phát hiện và chuyển 1 clip trùng recording ID (`drilling/180937-4-0-11`, `US8K:180937`) sang gallery → **gallery = 372, query = 78**, đủ 15 lớp, không trùng nguồn.

| N | L | Depth | Exact% | Avg Visited | Visit% | Avg Pruned | Brute median (ms) | K-d median (ms) | Speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | 20 | 7 | 100.00 | 99.97 | 99.97 | 0.01 | 0.1757 | 0.2040 | 0.861 |
| 100 | 50 | 7 | 100.00 | 100.00 | 100.00 | 0.00 | 0.1599 | 0.1870 | 0.855 |
| 200 | 20 | 8 | 100.00 | 199.35 | 99.67 | 0.46 | 0.2375 | 0.2612 | 0.909 |
| 200 | 50 | 8 | 100.00 | 199.90 | 99.95 | 0.08 | 0.2994 | 0.3286 | 0.911 |
| 300 | 20 | 9 | 100.00 | 297.72 | 99.24 | 1.18 | 0.3636 | 0.4678 | 0.777 |
| 300 | 50 | 9 | 100.00 | 299.49 | 99.83 | 0.23 | 0.4237 | 0.4926 | 0.860 |
| 372 | 5 | 9 | 100.00 | 344.23 | 92.54 | 5.31 | 0.5351 | 0.5588 | 0.958 |
| 372 | 10 | 9 | 100.00 | 360.26 | 96.84 | 3.28 | 0.3579 | 0.4259 | 0.840 |
| 372 | 20 | 9 | 100.00 | 368.10 | 98.95 | 1.67 | 0.4012 | 0.4818 | 0.833 |
| 372 | 50 | 9 | 100.00 | 371.10 | 99.76 | 0.46 | 0.4598 | 0.5298 | 0.868 |
| 372 | 100 | 9 | 100.00 | 371.87 | 99.97 | 0.05 | 0.5356 | 0.6120 | 0.875 |
| 372 | 200 | 9 | 100.00 | 372.00 | 100.00 | 0.00 | 0.6200 | 0.7280 | 0.852 |

Nhận xét trung thực:

- Toàn bộ **936/936** truy vấn (12 cấu hình × 78 query) khớp **100.00%** giữa phương án C (`kdtree`) và phương án B (`brute_force`) với `max_dist_diff = 0.00e+00`.
- Trên 2D (`demo-2d`, `L=2`), cây cắt nhánh rõ rệt (duyệt 4/7 nút, 57.1%).
- Trên 13D với `N = 372`, do lời nguyền số chiều và kích thước kho nhỏ, tỷ lệ cắt nhánh giảm khi `L` tăng (từ 92.54% nút duyệt ở `L=5` lên 100.00% ở `L=200`), và tốc độ k-d chậm hơn nhẹ so với quét tuyến tính (`0.777×–0.958×`) do chi phí đệ quy và quản lý cây. Điều này phù hợp với cảnh báo ở mục 3.3, 5.5 và 9.2 của tài liệu thiết kế.
- Trên `results/kdtree_sample_query.csv` (`N=372, L=20`), 49/78 query có cắt được ít nhất 1 nhánh (nhiều nhất 9 nhánh ở `engine_idling/23218-5-0-0`, ít nút duyệt nhất 350/372 ở `chirping_birds/5-243448-A-14`); xét ngoại tuyến theo nhãn, 27/78 query có Top-1 cùng nhãn, trung bình 1.308/5 ở Top-5 và 3.821/20 ở Top-20. Nhãn tuyệt đối không được dùng trong cây hay lúc truy vấn.
