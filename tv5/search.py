"""Tìm kiếm và xếp hạng âm thanh tương tự (TV5)."""

from dataclasses import dataclass
from time import perf_counter
from typing import Callable, Iterable, Sequence

import numpy as np

from tv3 import dtw_distance
from tv4 import AudioVectorIndex


@dataclass(frozen=True, slots=True)
class RankedResult:
    audio_id: str
    distance: float
    rank: int


@dataclass(frozen=True, slots=True)
class SearchStats:
    method: str
    gallery_size: int
    candidate_count: int
    dtw_calls: int
    vector_nodes_visited: int
    vector_nodes_pruned: int
    candidate_ms: float
    dtw_ms: float
    total_ms: float


@dataclass(frozen=True)
class SearchResponse:
    candidates: tuple[RankedResult, ...]
    stats: SearchStats
    candidate_ids: tuple[str, ...]


def _validate_top_k(top_k: int) -> int:
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError(f"top_k phải là số nguyên >= 1, nhận {top_k!r}")
    return top_k


def _validate_top_l(top_l: int) -> int:
    if isinstance(top_l, bool) or not isinstance(top_l, int) or top_l < 1:
        raise ValueError(f"top_l phải là số nguyên >= 1, nhận {top_l!r}")
    return top_l


def _validate_mfcc(value, name: str) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError(f"{name} phải là ma trận MFCC (T, D), T và D > 0")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} chứa NaN hoặc Inf")
    return arr


def fit_mfcc_scaler(
    mfcc_matrices: Sequence[object],
    expected_dim: int | None = None,
    eps: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit z-score theo frame trên gallery và trả (mean, safe_std)."""
    if not mfcc_matrices:
        raise ValueError("Gallery MFCC không được rỗng")
    if not np.isfinite(eps) or eps <= 0:
        raise ValueError("eps phải là số hữu hạn dương")
    matrices = [_validate_mfcc(matrix, f"gallery_mfcc[{i}]") for i, matrix in enumerate(mfcc_matrices)]
    dim = matrices[0].shape[1]
    if expected_dim is not None and dim != expected_dim:
        raise ValueError(f"MFCC gallery cần {expected_dim} chiều, nhận {dim}")
    if any(matrix.shape[1] != dim for matrix in matrices):
        raise ValueError("Các ma trận MFCC gallery phải có cùng số chiều")
    frames = np.vstack(matrices).astype(np.float64, copy=False)
    mean = frames.mean(axis=0).astype(np.float32)
    std = frames.std(axis=0).astype(np.float32)
    safe_std = np.maximum(std, np.float32(eps))
    return mean, safe_std


def rank_by_dtw(
    query_mfcc,
    candidate_ids: Iterable[str],
    mfcc_loader: Callable[[str], object],
    top_k: int = 10,
) -> tuple[tuple[RankedResult, ...], int, float]:
    """Xếp hạng ứng viên bằng Full-DTW và tie-break theo audio_id."""
    top_k = _validate_top_k(top_k)
    q = _validate_mfcc(query_mfcc, "query_mfcc")
    scored: list[tuple[str, float]] = []
    start = perf_counter()
    calls = 0
    for audio_id in sorted(set(candidate_ids)):
        mfcc = _validate_mfcc(mfcc_loader(audio_id), f"MFCC[{audio_id}]")
        if mfcc.shape[1] != q.shape[1]:
            raise ValueError(
                f"Số chiều MFCC không khớp: query={q.shape[1]}, gallery[{audio_id}]={mfcc.shape[1]}"
            )
        score = float(dtw_distance(q, mfcc))
        if not np.isfinite(score):
            raise ValueError(f"Khoảng cách DTW không hợp lệ cho {audio_id}")
        scored.append((audio_id, score))
        calls += 1
    scored.sort(key=lambda item: (item[1], item[0]))
    dtw_ms = (perf_counter() - start) * 1000.0
    ranked = tuple(
        RankedResult(audio_id=audio_id, distance=distance, rank=rank)
        for rank, (audio_id, distance) in enumerate(scored[:top_k], start=1)
    )
    return ranked, calls, dtw_ms


class SimilaritySearch:
    """Điều phối Full-DTW, quét vector Euclid và k-d + DTW rerank."""

    def __init__(
        self,
        index: AudioVectorIndex,
        mfcc_loader: Callable[[str], object],
        mfcc_mean: object | None = None,
        mfcc_std: object | None = None,
    ) -> None:
        if not isinstance(index, AudioVectorIndex):
            raise TypeError("index phải là AudioVectorIndex")
        if not callable(mfcc_loader):
            raise TypeError("mfcc_loader phải là callable(audio_id)")
        self.index = index
        self.mfcc_loader = mfcc_loader
        if (mfcc_mean is None) != (mfcc_std is None):
            raise ValueError("mfcc_mean và mfcc_std phải được cung cấp cùng nhau")
        self.mfcc_mean = None
        self.mfcc_std = None
        if mfcc_mean is not None and mfcc_std is not None:
            mean = np.asarray(mfcc_mean, dtype=np.float32)
            std = np.asarray(mfcc_std, dtype=np.float32)
            if mean.ndim != 1 or std.ndim != 1 or mean.shape != std.shape:
                raise ValueError("mfcc_mean và mfcc_std phải là vector 1 chiều cùng kích thước")
            if mean.shape[0] != index.dim:
                raise ValueError(f"Scaler MFCC phải có {index.dim} chiều")
            if not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std <= 0):
                raise ValueError("Tham số scaler MFCC không hợp lệ")
            self.mfcc_mean = mean
            self.mfcc_std = std

    def _normalize_mfcc(self, mfcc: np.ndarray) -> np.ndarray:
        arr = _validate_mfcc(mfcc, "mfcc")
        if self.mfcc_mean is None or self.mfcc_std is None:
            return arr
        if arr.shape[1] != self.mfcc_mean.shape[0]:
            raise ValueError("Số chiều MFCC không khớp scaler")
        return ((arr - self.mfcc_mean) / self.mfcc_std).astype(np.float32)

    def search(
        self,
        query_mfcc,
        query_vector,
        *,
        top_k: int = 10,
        top_l: int = 100,
        method: str = "kdtree",
    ) -> SearchResponse:
        top_k = _validate_top_k(top_k)
        top_l = _validate_top_l(top_l)
        if top_l < top_k:
            raise ValueError(f"top_l phải >= top_k, nhận top_l={top_l}, top_k={top_k}")
        if method not in ("full_dtw", "brute_force", "kdtree"):
            raise ValueError(
                f"method không hợp lệ: {method!r}; "
                "chỉ nhận 'full_dtw', 'brute_force' hoặc 'kdtree'"
            )

        q_mfcc = self._normalize_mfcc(query_mfcc)
        started = perf_counter()

        candidate_ms = 0.0
        vector_nodes_visited = 0
        vector_nodes_pruned = 0

        if method == "full_dtw":
            candidate_ids = tuple(sorted(self.index.audio_ids))
        else:
            vector_result = self.index.query(
                query_vector,
                top_l=min(top_l, self.index.size) if self.index.size else top_l,
                method="brute_force" if method == "brute_force" else "kdtree",
            )
            candidate_ms = vector_result.stats.query_ms
            vector_nodes_visited = vector_result.stats.visited_nodes
            vector_nodes_pruned = vector_result.stats.pruned_branches
            candidate_ids = tuple(c.audio_id for c in vector_result.candidates)

        normalized_loader = lambda audio_id: self._normalize_mfcc(self.mfcc_loader(audio_id))
        ranked, dtw_calls, dtw_ms = rank_by_dtw(
            q_mfcc,
            candidate_ids,
            normalized_loader,
            top_k=top_k,
        )
        total_ms = (perf_counter() - started) * 1000.0
        stats = SearchStats(
            method=method,
            gallery_size=self.index.size,
            candidate_count=len(candidate_ids),
            dtw_calls=dtw_calls,
            vector_nodes_visited=vector_nodes_visited,
            vector_nodes_pruned=vector_nodes_pruned,
            candidate_ms=candidate_ms,
            dtw_ms=dtw_ms,
            total_ms=total_ms,
        )
        return SearchResponse(
            candidates=ranked,
            stats=stats,
            candidate_ids=tuple(candidate_ids),
        )


def full_dtw_search(
    query_mfcc,
    candidate_ids: Iterable[str],
    mfcc_loader: Callable[[str], object],
    top_k: int = 10,
) -> tuple[RankedResult, ...]:
    ranked, _calls, _elapsed = rank_by_dtw(
        query_mfcc,
        candidate_ids,
        mfcc_loader,
        top_k,
    )
    return ranked


def brute_force_dtw_search(
    query_mfcc,
    candidate_ids: Iterable[str],
    mfcc_loader: Callable[[str], object],
    top_k: int = 10,
) -> tuple[RankedResult, ...]:
    """Tên hàm rõ ràng cho phương án quét vector L + DTW rerank."""
    return full_dtw_search(query_mfcc, candidate_ids, mfcc_loader, top_k)


def precision_at_k(ranked_ids: list[str], relevant_ids: set[str], k: int) -> float:
    top = ranked_ids[:k]
    if not top:
        return 0.0
    return sum(audio_id in relevant_ids for audio_id in top) / len(top)


def recall_at_k(ranked_ids: list[str], relevant_ids: set[str], k: int) -> float:
    if not relevant_ids:
        return 0.0
    return sum(audio_id in relevant_ids for audio_id in ranked_ids[:k]) / len(relevant_ids)


def hit_rate_at_k(ranked_ids: list[str], relevant_ids: set[str], k: int) -> float:
    return float(any(audio_id in relevant_ids for audio_id in ranked_ids[:k]))


def candidate_coverage_at_k(full_top_ids: list[str], candidate_ids: set[str], k: int) -> float:
    if k <= 0:
        return 0.0
    top = full_top_ids[:k]
    if not top:
        return 0.0
    return sum(audio_id in candidate_ids for audio_id in top) / len(top)


def top_k_overlap(left_ids: list[str], right_ids: list[str], k: int) -> float:
    if k <= 0:
        return 0.0
    left = set(left_ids[:k])
    if not left:
        return 0.0
    return len(left & set(right_ids[:k])) / len(left)


def original_rank(ranked_ids: list[str], original_id: str) -> int | None:
    try:
        return ranked_ids.index(original_id) + 1
    except ValueError:
        return None

