import math

import numpy as np
from python_speech_features import mfcc as psf_mfcc

from .config import DEFAULT_CONFIG, FEATURE_VERSION, MFCCConfig


def to_float_signal(samples) -> np.ndarray:
    """Chuyển mảng PCM16 (từ tv1) sang float32 trong khoảng [-1, 1)."""
    arr = np.asarray(samples)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("Tín hiệu đầu vào phải là mảng 1 chiều và không rỗng")
    if not np.isfinite(arr).all():
        raise ValueError("Tín hiệu đầu vào chứa NaN hoặc Inf")

    if np.issubdtype(arr.dtype, np.integer):
        return arr.astype(np.float32) / np.float32(32768.0)
    return arr.astype(np.float32, copy=False)


def extract_mfcc(samples, config: MFCCConfig = DEFAULT_CONFIG) -> np.ndarray:
    """Trích xuất chuỗi đặc trưng MFCC dạng (T, 13) kiểu float32."""
    signal = to_float_signal(samples)

    # Đảm bảo clip rất ngắn vẫn có đủ ít nhất 1 khung (400 mẫu).
    frame_len = math.ceil(config.win_len * config.sample_rate)
    if signal.size < frame_len:
        signal = np.pad(signal, (0, frame_len - signal.size), mode="constant")

    features = psf_mfcc(
        signal,
        samplerate=config.sample_rate,
        winlen=config.win_len,
        winstep=config.win_step,
        numcep=config.num_cep,
        nfilt=config.n_filt,
        nfft=config.n_fft,
        lowfreq=config.low_freq,
        highfreq=config.high_freq,
        preemph=config.pre_emph,
        ceplifter=config.cep_lifter,
        appendEnergy=config.append_energy,
        winfunc=np.hamming,
    )

    if config.drop_c0:
        features = features[:, 1:]

    result = np.asarray(features, dtype=np.float32)
    expected_dim = config.num_cep - (1 if config.drop_c0 else 0)
    if result.ndim != 2 or result.shape[0] < 1 or result.shape[1] != expected_dim:
        raise ValueError(f"Kích thước MFCC không hợp lệ: {result.shape}")
    if not np.isfinite(result).all():
        raise ValueError("Kết quả MFCC chứa NaN hoặc Inf")
    return result


def mean_vector(mfcc_matrix: np.ndarray) -> np.ndarray:
    """Tính vector trung bình 13 chiều dùng cho lập chỉ mục cây k-d (TV4)."""
    arr = np.asarray(mfcc_matrix, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] < 1:
        raise ValueError("Ma trận MFCC phải có dạng (T, D) với T >= 1")
    return arr.mean(axis=0, dtype=np.float64).astype(np.float32)


def fit_scaler(matrices) -> tuple[np.ndarray, np.ndarray]:
    """Tính mean và std theo từng cột trên toàn bộ tập gallery (TV3/TV4)."""
    items = [np.asarray(m, dtype=np.float32) for m in matrices]
    if not items:
        raise ValueError("Danh sách đặc trưng rỗng")
    stacked = np.vstack([m if m.ndim == 2 else m[None, :] for m in items])
    mean = stacked.mean(axis=0, dtype=np.float64).astype(np.float32)
    std = stacked.std(axis=0, dtype=np.float64).astype(np.float32)
    std = np.maximum(std, np.float32(1e-8))
    return mean, std


def transform_scaler(data: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Chuẩn hóa z-score bằng tham số đã fit trên gallery."""
    arr = np.asarray(data, dtype=np.float32)
    safe_std = np.maximum(np.asarray(std, dtype=np.float32), np.float32(1e-8))
    return ((arr - np.asarray(mean, dtype=np.float32)) / safe_std).astype(np.float32)
