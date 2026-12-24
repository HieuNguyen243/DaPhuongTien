"""Phần TV5 - Tìm kiếm và xếp hạng âm thanh tương tự."""

from .search import (
    RankedResult,
    SearchResponse,
    SearchStats,
    SimilaritySearch,
    brute_force_dtw_search,
    full_dtw_search,
    fit_mfcc_scaler,
    rank_by_dtw,
    candidate_coverage_at_k,
    hit_rate_at_k,
    original_rank,
    precision_at_k,
    recall_at_k,
    top_k_overlap,
)

__all__ = [
    "RankedResult",
    "SearchResponse",
    "SearchStats",
    "SimilaritySearch",
    "brute_force_dtw_search",
    "full_dtw_search",
    "fit_mfcc_scaler",
    "rank_by_dtw",
    "candidate_coverage_at_k",
    "hit_rate_at_k",
    "original_rank",
    "precision_at_k",
    "recall_at_k",
    "top_k_overlap",
]
