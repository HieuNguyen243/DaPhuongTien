"""Module TV4: Lập chỉ mục vector MFCC bằng cây k-d và quản lý phiên bản chỉ mục."""

from .config import (
    DEFAULT_INDEX_CONFIG,
    DEFAULT_L_VALUES,
    FEATURE_VERSION,
    INDEX_FORMAT_VERSION,
    SCALER_EPS,
    VECTOR_DIM,
    IndexConfig,
)
from .index import AudioVectorIndex, IndexRecord
from .kdtree import (
    KDNode,
    KDTree,
    QueryCandidate,
    QueryStats,
    SearchResult,
    brute_force_search,
    euclidean_distance,
    squared_euclidean,
)
from .vector import (
    VectorScaler,
    mfcc_to_mean_vector,
    validate_audio_id,
    validate_vector,
    validate_vectors_matrix,
)

__all__ = [
    "DEFAULT_INDEX_CONFIG",
    "DEFAULT_L_VALUES",
    "FEATURE_VERSION",
    "INDEX_FORMAT_VERSION",
    "SCALER_EPS",
    "VECTOR_DIM",
    "IndexConfig",
    "IndexRecord",
    "AudioVectorIndex",
    "KDNode",
    "KDTree",
    "QueryCandidate",
    "QueryStats",
    "SearchResult",
    "brute_force_search",
    "euclidean_distance",
    "squared_euclidean",
    "VectorScaler",
    "mfcc_to_mean_vector",
    "validate_audio_id",
    "validate_vector",
    "validate_vectors_matrix",
]
