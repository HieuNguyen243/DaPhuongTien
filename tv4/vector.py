"""Xử lý vector MFCC cố định, kiểm tra hợp lệ và chuẩn hóa z-score (TV4)."""

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .config import SCALER_EPS, VECTOR_DIM


def _ensure_numeric_array(data: Any, name: str) -> np.ndarray:
    """Chuyển đầu vào sang ndarray số thực và từ chối kiểu bool/complex/object."""
    arr = np.asarray(data)
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.number):
        raise ValueError(f"{name} phải chứa dữ liệu số thực, nhận dtype={arr.dtype}")
    if np.issubdtype(arr.dtype, np.complexfloating):
        raise ValueError(f"{name} không được chứa số phức")
    return arr


def validate_audio_id(audio_id: Any) -> str:
    """Kiểm tra định danh audio_id phải là chuỗi không rỗng."""
    if not isinstance(audio_id, str) or not audio_id.strip():
        raise ValueError(f"audio_id phải là chuỗi không rỗng, nhận {audio_id!r}")
    return audio_id


def mfcc_to_mean_vector(
    mfcc_matrix: Any,
    expected_dim: int | None = VECTOR_DIM,
) -> np.ndarray:
    """Rút gọn chuỗi MFCC (T, D) thành vector trung bình (D,) kiểu float32.

    Tính trung bình theo trục thời gian bằng float64 rồi ép về float32 để khớp
    chính xác bit-for-bit với ``tv2.mfcc.mean_vector``.
    """
    raw = _ensure_numeric_array(mfcc_matrix, "mfcc_matrix")
    if raw.ndim != 2 or raw.shape[0] < 1 or raw.shape[1] < 1:
        raise ValueError(f"mfcc_matrix phải có dạng (T, D) với T, D >= 1, nhận {raw.shape}")
    if expected_dim is not None and raw.shape[1] != expected_dim:
        raise ValueError(f"Chiều MFCC không khớp: cần {expected_dim}, nhận {raw.shape[1]}")

    arr = raw.astype(np.float32, copy=False)
    if not np.isfinite(arr).all():
        raise ValueError("mfcc_matrix chứa giá trị NaN hoặc Inf")

    vec = arr.mean(axis=0, dtype=np.float64).astype(np.float32)
    if not np.isfinite(vec).all():
        raise ValueError("Vector trung bình chứa giá trị NaN hoặc Inf")
    return vec


def validate_vector(
    vector: Any,
    expected_dim: int | None = None,
    name: str = "vector",
) -> np.ndarray:
    """Kiểm tra vector 1 chiều hữu hạn và trả về mảng float32."""
    raw = _ensure_numeric_array(vector, name)
    if raw.ndim != 1 or raw.size < 1:
        raise ValueError(f"{name} phải là mảng 1 chiều không rỗng, nhận shape={raw.shape}")
    if expected_dim is not None and raw.shape[0] != expected_dim:
        raise ValueError(f"Số chiều {name} không khớp: cần {expected_dim}, nhận {raw.shape[0]}")

    arr = raw.astype(np.float32, copy=True)
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} chứa giá trị NaN hoặc Inf")
    return arr


def validate_vectors_matrix(
    vectors: Any,
    expected_dim: int | None = None,
) -> np.ndarray:
    """Kiểm tra ma trận vector (N, D) hữu hạn (hỗ trợ cả tập rỗng N = 0)."""
    raw = _ensure_numeric_array(vectors, "vectors")
    if raw.ndim == 1 and raw.size == 0:
        if expected_dim is None:
            raise ValueError("Cần chỉ rõ expected_dim khi vectors rỗng")
        return np.empty((0, expected_dim), dtype=np.float32)
    if raw.ndim != 2:
        raise ValueError(f"vectors phải là ma trận 2 chiều (N, D), nhận shape={raw.shape}")
    if expected_dim is not None and raw.shape[1] != expected_dim:
        raise ValueError(f"Số chiều vector không khớp: cần {expected_dim}, nhận {raw.shape[1]}")
    if raw.shape[1] < 1:
        raise ValueError("Số chiều vector D phải >= 1")

    arr = raw.astype(np.float32, copy=True)
    if not np.isfinite(arr).all():
        raise ValueError("Ma trận vectors chứa giá trị NaN hoặc Inf")
    return arr


class VectorScaler:
    """Chuẩn hóa z-score theo từng chiều, chỉ fit trên tập gallery."""

    def __init__(
        self,
        mean: np.ndarray,
        std: np.ndarray,
        eps: float = SCALER_EPS,
        fitted_count: int = 1,
    ) -> None:
        if isinstance(eps, bool) or not isinstance(eps, (int, float)) or not math.isfinite(eps) or eps <= 0:
            raise ValueError(f"eps phải là số thực hữu hạn > 0, nhận {eps!r}")
        if isinstance(fitted_count, bool) or not isinstance(fitted_count, int) or fitted_count < 1:
            raise ValueError(f"fitted_count phải là số nguyên >= 1, nhận {fitted_count!r}")

        mean_arr = validate_vector(mean, name="mean")
        std_arr = validate_vector(std, expected_dim=mean_arr.shape[0], name="std")
        if np.any(std_arr < 0):
            raise ValueError("Độ lệch chuẩn std không được âm")

        self.eps: float = float(eps)
        self.fitted_count: int = fitted_count
        self.mean: np.ndarray = mean_arr
        self.std: np.ndarray = std_arr
        self.safe_std: np.ndarray = np.maximum(std_arr, np.float32(self.eps))

    @property
    def dim(self) -> int:
        """Số chiều của vector mà scaler xử lý."""
        return int(self.mean.shape[0])

    @classmethod
    def fit(
        cls,
        vectors: Any,
        eps: float = SCALER_EPS,
        expected_dim: int | None = None,
    ) -> "VectorScaler":
        """Tính mean và std tổng thể (ddof=0) theo từng cột trên gallery."""
        matrix = validate_vectors_matrix(vectors, expected_dim=expected_dim)
        if matrix.shape[0] < 1:
            raise ValueError("Không thể fit VectorScaler trên danh sách vector rỗng")

        mean = matrix.mean(axis=0, dtype=np.float64).astype(np.float32)
        std = matrix.std(axis=0, dtype=np.float64).astype(np.float32)
        return cls(mean=mean, std=std, eps=eps, fitted_count=int(matrix.shape[0]))

    def transform(self, data: Any) -> np.ndarray:
        """Chuẩn hóa vector 1 chiều (D,) hoặc ma trận (N, D) bằng tham số đã fit."""
        raw = _ensure_numeric_array(data, "data")
        if raw.ndim == 1:
            arr = validate_vector(raw, expected_dim=self.dim, name="data")
        elif raw.ndim == 2:
            arr = validate_vectors_matrix(raw, expected_dim=self.dim)
            if arr.shape[0] == 0:
                return np.empty((0, self.dim), dtype=np.float32)
        else:
            raise ValueError(f"data phải có 1 hoặc 2 chiều, nhận shape={raw.shape}")

        scaled = (
            (arr.astype(np.float64) - self.mean.astype(np.float64))
            / self.safe_std.astype(np.float64)
        ).astype(np.float32)
        if not np.isfinite(scaled).all():
            raise ValueError("Kết quả chuẩn hóa z-score chứa NaN hoặc Inf")
        return scaled

    def inverse_transform(self, scaled_data: Any) -> np.ndarray:
        """Khôi phục gần đúng vector gốc từ vector đã chuẩn hóa."""
        raw = _ensure_numeric_array(scaled_data, "scaled_data")
        if raw.ndim == 1:
            arr = validate_vector(raw, expected_dim=self.dim, name="scaled_data")
        elif raw.ndim == 2:
            arr = validate_vectors_matrix(raw, expected_dim=self.dim)
            if arr.shape[0] == 0:
                return np.empty((0, self.dim), dtype=np.float32)
        else:
            raise ValueError(f"scaled_data phải có 1 hoặc 2 chiều, nhận shape={raw.shape}")

        restored = (
            arr.astype(np.float64) * self.safe_std.astype(np.float64)
            + self.mean.astype(np.float64)
        ).astype(np.float32)
        if not np.isfinite(restored).all():
            raise ValueError("Kết quả inverse_transform chứa NaN hoặc Inf")
        return restored

    def to_dict(self) -> dict[str, Any]:
        """Xuất tham số scaler thành dict thuần JSON (không dùng pickle)."""
        return {
            "dim": self.dim,
            "eps": self.eps,
            "fitted_count": self.fitted_count,
            "mean": [float(x) for x in self.mean],
            "std": [float(x) for x in self.std],
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "VectorScaler":
        """Khôi phục VectorScaler từ dict JSON và kiểm tra tính hợp lệ."""
        if not isinstance(payload, dict):
            raise ValueError("Dữ liệu scaler phải là dict")
        required = {"mean", "std", "eps", "fitted_count"}
        missing = required - payload.keys()
        if missing:
            raise ValueError(f"Thiếu trường scaler: {sorted(missing)}")

        scaler = cls(
            mean=payload["mean"],
            std=payload["std"],
            eps=payload["eps"],
            fitted_count=payload["fitted_count"],
        )
        if "dim" in payload and payload["dim"] != scaler.dim:
            raise ValueError(
                f"Trường dim ({payload['dim']}) không khớp độ dài mean ({scaler.dim})"
            )
        return scaler

    def save(self, path: str | Path) -> None:
        """Lưu tham số scaler dưới dạng JSON UTF-8."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "VectorScaler":
        """Đọc tham số scaler từ tệp JSON UTF-8."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(payload)
