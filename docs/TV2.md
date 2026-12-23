# Phần TV2 — Trích xuất đặc trưng MFCC

Module TV2 sử dụng thư viện **`python_speech_features`** (thay vì tự cài đặt từng bước FFT/Mel/DCT) để đảm bảo code ngắn gọn, dễ hiểu, dễ tái lập. Chạy trên Python 3.12 với `numpy` và `python_speech_features` (đã có sẵn).

## Cấu hình mặc định (`mfcc_psf_v1`)

| Tham số | Giá trị | Ý nghĩa |
|---|---|---|
| `sample_rate` | `16000` Hz | Khớp đầu ra chuẩn của `tv1.audio_io.read_wav` |
| `win_len` | `0.025` s (400 mẫu) | Độ dài khung |
| `win_step` | `0.020` s (320 mẫu) | Bước nhảy giữa hai khung |
| `n_filt` | `26` | Số bộ lọc tam giác Mel |
| `n_fft` | `512` | Kích thước FFT |
| `low_freq` / `high_freq` | `0` / `8000` Hz | Dải tần đến Nyquist |
| `winfunc` | `np.hamming` | Cửa sổ Hamming |
| `pre_emph` / `cep_lifter` | `0.0` / `0` | Tắt để bám sát tài liệu thiết kế |
| `num_cep` / `drop_c0` | `14` / `True` | Bỏ `c0`, giữ 13 hệ số `c1…c13` |

Ghi chú: clip ngắn hơn 1 khung (`< 400` mẫu) được pad `0` ở cuối để luôn trả về ít nhất 1 khung (`T >= 1`).

## Cách chạy

```powershell
# Xem thông tin MFCC của 1 tệp .wav hoặc .dph
python -m tv2 dataset/dog_bark/102547-3-0-2.wav
python -m tv2 compressed/dog_bark/102547-3-0-2.dph

# Lưu ma trận MFCC của 1 tệp ra .npy
python -m tv2 dataset/dog_bark/102547-3-0-2.wav --save features/sample.npy

# Chạy batch toàn bộ dataset/, lưu .npy và tạo results/mfcc_manifest.csv
python -m tv2.evaluation

# Chạy kiểm thử đơn vị
python -m pytest tests/test_tv2_mfcc.py
```

## Dùng trong Python (bàn giao cho TV3, TV4, TV5)

```python
import numpy as np
from tv1.audio_io import read_wav
from tv2 import extract_mfcc, fit_scaler, mean_vector, transform_scaler

# 1. Lấy đặc trưng cho 1 clip từ TV1
q, info = read_wav("dataset/dog_bark/102547-3-0-2.wav")
F = extract_mfcc(q)      # float32, shape (T, 13) -> dùng cho TV3 (DTW)
v = mean_vector(F)       # float32, shape (13,)   -> dùng cho TV4 (k-d tree)

# 2. Chuẩn hóa z-score (chỉ fit trên tập gallery, dùng chung cho query)
mean, std = fit_scaler(gallery_matrices)
F_norm = transform_scaler(F, mean, std)

# 3. Đọc trực tiếp file đã trích xuất sẵn
F_saved = np.load("features/mfcc/dog_bark/102547-3-0-2.npy")
v_saved = np.load("features/vectors/dog_bark/102547-3-0-2.npy")
```

## Đầu ra sau khi chạy `python -m tv2.evaluation`

- `features/mfcc/<class>/<name>.npy`: ma trận MFCC `float32` kích thước `(T, 13)`.
- `features/vectors/<class>/<name>.npy`: vector trung bình `float32` kích thước `(13,)`.
- `results/mfcc_manifest.csv`: bảng thông tin `path`, `label`, `sample_count`, `frame_count`, `feature_dim`, `feature_version`, `mfcc_path`, `vector_path`, `extract_ms`, `has_nan`, `mean_norm`, `codec_exact_match`.
