"""Cấu hình mặc định cho module lập chỉ mục cây k-d (TV4)."""

from dataclasses import dataclass

VECTOR_DIM: int = 13
FEATURE_VERSION: str = "mfcc_psf_v1"
INDEX_FORMAT_VERSION: int = 1
SCALER_EPS: float = 1e-8
DEFAULT_L_VALUES: tuple[int, ...] = (5, 10, 20, 50, 100, 200)


@dataclass(frozen=True)
class IndexConfig:
    """Tham số cấu hình cố định cho chỉ mục vector và scaler."""

    dim: int = VECTOR_DIM
    feature_version: str = FEATURE_VERSION
    scaler_eps: float = SCALER_EPS
    index_format_version: int = INDEX_FORMAT_VERSION

    def __post_init__(self) -> None:
        if isinstance(self.dim, bool) or not isinstance(self.dim, int) or self.dim < 1:
            raise ValueError(f"dim phải là số nguyên >= 1, nhận {self.dim!r}")
        if not isinstance(self.feature_version, str) or not self.feature_version.strip():
            raise ValueError("feature_version phải là chuỗi không rỗng")
        if (
            isinstance(self.scaler_eps, bool)
            or not isinstance(self.scaler_eps, (int, float))
            or self.scaler_eps <= 0
            or self.scaler_eps != self.scaler_eps
            or self.scaler_eps == float("inf")
        ):
            raise ValueError(f"scaler_eps phải là số thực hữu hạn > 0, nhận {self.scaler_eps!r}")
        if (
            isinstance(self.index_format_version, bool)
            or not isinstance(self.index_format_version, int)
            or self.index_format_version < 1
        ):
            raise ValueError(
                f"index_format_version phải là số nguyên >= 1, nhận {self.index_format_version!r}"
            )


DEFAULT_INDEX_CONFIG = IndexConfig()
