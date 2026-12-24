"""Dynamic Time Warping cho hai ma trận đặc trưng có dạng (T, D)."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DTWResult:
    """Kết quả DTW; path gồm các cặp chỉ số (i, j), tính từ 0."""

    distance: float
    total_cost: float
    path: tuple[tuple[int, int], ...]
    cost_matrix: np.ndarray


def _validate_sequence(value, name: str) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"{name} phải là ma trận (T, D), T và D > 0")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} chứa NaN hoặc Inf")
    return arr


def frame_distance_matrix(x, y) -> np.ndarray:
    """Khoảng cách Euclid cục bộ giữa mọi frame của x và y, shape (N, M)."""
    a = _validate_sequence(x, "x")
    b = _validate_sequence(y, "y")
    if a.shape[1] != b.shape[1]:
        raise ValueError("Hai chuỗi phải có cùng số chiều đặc trưng")
    delta = a[:, None, :] - b[None, :, :]
    return np.sqrt(np.sum(delta * delta, axis=2))


def dtw(x, y) -> DTWResult:
    """Tính Full-DTW, chuẩn hóa tổng chi phí theo số bước của đường đi.

    Quy hoạch động dùng ba bước tiền nhiệm: chéo, lên và sang trái.
    Khi hòa, ưu tiên chéo rồi lên rồi sang trái để kết quả tái lập được.
    Bộ nhớ O(NM); lưu cost matrix để tiện minh họa và kiểm tra.
    """
    local = frame_distance_matrix(x, y)
    n, m = local.shape
    acc = np.full((n + 1, m + 1), np.inf, dtype=np.float64)
    acc[0, 0] = 0.0
    # 0=diagonal, 1=up, 2=left; dùng để truy vết.
    parent = np.full((n, m), -1, dtype=np.int8)
    for i in range(n):
        for j in range(m):
            prev = (acc[i, j], acc[i, j + 1], acc[i + 1, j])
            step = int(np.argmin(prev))
            parent[i, j] = step
            acc[i + 1, j + 1] = local[i, j] + prev[step]

    i, j = n - 1, m - 1
    reverse_path = []
    while True:
        reverse_path.append((i, j))
        if i == 0 and j == 0:
            break
        step = int(parent[i, j])
        if step == 0:
            i, j = i - 1, j - 1
        elif step == 1:
            i -= 1
        else:
            j -= 1
    path = tuple(reversed(reverse_path))
    total = float(acc[n, m])
    return DTWResult(total / len(path), total, path, acc[1:, 1:].copy())


def dtw_distance(x, y) -> float:
    """Trả khoảng cách DTW chuẩn hóa, tiện dùng để xếp hạng."""
    return dtw(x, y).distance
