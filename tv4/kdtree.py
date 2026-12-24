"""Cài đặt cây k-d tự xây dựng và quét tuyến tính Euclid đối chiếu (TV4)."""

import heapq
import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from time import perf_counter
from typing import Any

from .vector import validate_audio_id, validate_vector, validate_vectors_matrix


def squared_euclidean(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    """Tính bình phương khoảng cách Euclid bằng float64 (dùng chung cho B và C)."""
    total = 0.0
    for x, y in zip(a, b, strict=True):
        diff = x - y
        total += diff * diff
    return total


def euclidean_distance(a: Sequence[float], b: Sequence[float]) -> float:
    """Tính khoảng cách Euclid giữa hai vector có cùng số chiều."""
    return math.sqrt(
        squared_euclidean(
            tuple(float(x) for x in a),
            tuple(float(x) for x in b),
        )
    )


def _validate_top_l(top_l: Any) -> int:
    """Kiểm tra số ứng viên yêu cầu L phải là số nguyên dương."""
    if isinstance(top_l, bool) or not isinstance(top_l, int) or top_l < 1:
        raise ValueError(f"top_l phải là số nguyên >= 1, nhận {top_l!r}")
    return top_l


@dataclass(frozen=True, slots=True)
class QueryCandidate:
    """Một ứng viên trả về từ truy vấn láng giềng gần nhất."""

    audio_id: str
    distance: float
    rank: int


@dataclass(frozen=True, slots=True)
class QueryStats:
    """Thống kê thực thi cho một truy vấn tìm ứng viên."""

    method: str
    total_nodes: int
    requested_l: int
    returned_l: int
    visited_nodes: int
    distance_computations: int
    pruned_branches: int
    query_ms: float

    @property
    def visit_ratio(self) -> float:
        """Tỷ lệ nút đã duyệt trên tổng số nút (0.0 đến 1.0)."""
        if self.total_nodes == 0:
            return 0.0
        return self.visited_nodes / self.total_nodes

    @property
    def savings_pct(self) -> float:
        """Phần trăm nút không phải duyệt so với quét toàn bộ."""
        if self.total_nodes == 0:
            return 0.0
        return 100.0 * (1.0 - self.visit_ratio)


@dataclass(frozen=True)
class SearchResult:
    """Kết quả đầy đủ của một lần truy vấn trên chỉ mục TV4."""

    candidates: tuple[QueryCandidate, ...]
    stats: QueryStats
    index_version: int = 0
    gallery_revision: int = 0
    rebuilt: bool = False


@dataclass(slots=True)
class KDNode:
    """Một nút của cây k-d lưu điểm đã chuẩn hóa, trục chia và hai con."""

    audio_id: str
    point: tuple[float, ...]
    axis: int
    left: "KDNode | None" = None
    right: "KDNode | None" = None


class _MaxHeapItem:
    """Phần tử giả lập max-heap trên heapq của Python theo tie-break cố định.

    heap[0] luôn giữ ứng viên TỆ nhất trong tối đa L phần tử đang giữ:
    khoảng cách bình phương lớn hơn đứng đầu; nếu bằng nhau thì audio_id
    lớn hơn theo thứ tự từ điển đứng đầu.
    """

    __slots__ = ("dist_sq", "audio_id")

    def __init__(self, dist_sq: float, audio_id: str) -> None:
        self.dist_sq = dist_sq
        self.audio_id = audio_id

    def __lt__(self, other: "_MaxHeapItem") -> bool:
        if self.dist_sq != other.dist_sq:
            return self.dist_sq > other.dist_sq
        return self.audio_id > other.audio_id


def _is_better(dist_sq: float, audio_id: str, worst: _MaxHeapItem) -> bool:
    """Trả về True nếu (dist_sq, audio_id) tốt hơn phần tử tệ nhất trong heap."""
    if dist_sq != worst.dist_sq:
        return dist_sq < worst.dist_sq
    return audio_id < worst.audio_id


def _finalize_heap(heap: list[_MaxHeapItem]) -> tuple[QueryCandidate, ...]:
    """Chuyển max-heap thành danh sách ứng viên sắp tăng dần theo (distance, audio_id)."""
    ordered = sorted(heap, key=lambda item: (item.dist_sq, item.audio_id))
    return tuple(
        QueryCandidate(
            audio_id=item.audio_id,
            distance=math.sqrt(item.dist_sq),
            rank=idx,
        )
        for idx, item in enumerate(ordered, start=1)
    )


def brute_force_search(
    query_vector: Any,
    points: Sequence[tuple[str, tuple[float, ...]]],
    top_l: int,
    dim: int | None = None,
) -> SearchResult:
    """Phương án B: quét toàn bộ vector theo khoảng cách Euclid để đối chiếu Top-L."""
    requested_l = _validate_top_l(top_l)
    inferred_dim = dim
    if inferred_dim is None and points:
        inferred_dim = len(points[0][1])

    q_arr = validate_vector(query_vector, expected_dim=inferred_dim, name="query_vector")
    q = tuple(float(x) for x in q_arr)

    total = len(points)
    limit = min(requested_l, total)
    heap: list[_MaxHeapItem] = []

    start = perf_counter()
    for audio_id, point in points:
        dist_sq = squared_euclidean(q, point)
        if len(heap) < limit:
            heapq.heappush(heap, _MaxHeapItem(dist_sq, audio_id))
        elif _is_better(dist_sq, audio_id, heap[0]):
            heapq.heapreplace(heap, _MaxHeapItem(dist_sq, audio_id))
    candidates = _finalize_heap(heap)
    elapsed_ms = (perf_counter() - start) * 1000.0

    stats = QueryStats(
        method="brute_force",
        total_nodes=total,
        requested_l=requested_l,
        returned_l=len(candidates),
        visited_nodes=total,
        distance_computations=total,
        pruned_branches=0,
        query_ms=elapsed_ms,
    )
    return SearchResult(candidates=candidates, stats=stats)


class KDTree:
    """Cây k-d tự cài đặt với chia trung vị theo chu kỳ trục và cắt nhánh chính xác."""

    def __init__(
        self,
        root: KDNode | None,
        dim: int,
        size: int,
        depth: int,
        build_ms: float = 0.0,
    ) -> None:
        self.root = root
        self.dim = dim
        self.size = size
        self.depth = depth
        self.build_ms = build_ms

    @classmethod
    def build(
        cls,
        vectors: Any,
        audio_ids: Sequence[str],
        dim: int | None = None,
    ) -> "KDTree":
        """Xây dựng cây k-d cân bằng từ mảng vector và danh sách audio_id duy nhất."""
        ids = [validate_audio_id(audio_id) for audio_id in audio_ids]
        if len(set(ids)) != len(ids):
            raise ValueError("Danh sách audio_id chứa phần tử trùng lặp")

        matrix = validate_vectors_matrix(vectors, expected_dim=dim)
        if matrix.shape[0] != len(ids):
            raise ValueError(
                f"Số lượng vector ({matrix.shape[0]}) không khớp số audio_id ({len(ids)})"
            )

        tree_dim = int(matrix.shape[1])
        if len(ids) == 0:
            return cls(root=None, dim=tree_dim, size=0, depth=0, build_ms=0.0)

        items: list[tuple[str, tuple[float, ...]]] = [
            (audio_id, tuple(float(x) for x in row))
            for audio_id, row in zip(ids, matrix, strict=True)
        ]

        start = perf_counter()
        max_depth = 0

        def _build_recursive(
            subset: list[tuple[str, tuple[float, ...]]],
            level: int,
        ) -> KDNode | None:
            nonlocal max_depth
            if not subset:
                return None
            if level + 1 > max_depth:
                max_depth = level + 1

            axis = level % tree_dim
            # Phá hòa cố định bằng audio_id để cây luôn tất định khi trùng tọa độ.
            subset.sort(key=lambda item: (item[1][axis], item[0]))
            mid = len(subset) // 2
            node_id, node_point = subset[mid]
            return KDNode(
                audio_id=node_id,
                point=node_point,
                axis=axis,
                left=_build_recursive(subset[:mid], level + 1),
                right=_build_recursive(subset[mid + 1 :], level + 1),
            )

        root = _build_recursive(items, 0)
        elapsed_ms = (perf_counter() - start) * 1000.0
        return cls(root=root, dim=tree_dim, size=len(ids), depth=max_depth, build_ms=elapsed_ms)

    def query(self, query_vector: Any, top_l: int) -> SearchResult:
        """Truy vấn Top-L láng giềng gần nhất theo Euclid với max-heap và cắt nhánh."""
        requested_l = _validate_top_l(top_l)
        q_arr = validate_vector(query_vector, expected_dim=self.dim, name="query_vector")
        q = tuple(float(x) for x in q_arr)

        if self.root is None or self.size == 0:
            stats = QueryStats(
                method="kdtree",
                total_nodes=0,
                requested_l=requested_l,
                returned_l=0,
                visited_nodes=0,
                distance_computations=0,
                pruned_branches=0,
                query_ms=0.0,
            )
            return SearchResult(candidates=(), stats=stats)

        limit = min(requested_l, self.size)
        heap: list[_MaxHeapItem] = []
        visited = 0
        dist_calls = 0
        pruned = 0

        start = perf_counter()

        def _search(node: KDNode) -> None:
            nonlocal visited, dist_calls, pruned
            visited += 1
            dist_calls += 1
            dist_sq = squared_euclidean(q, node.point)

            if len(heap) < limit:
                heapq.heappush(heap, _MaxHeapItem(dist_sq, node.audio_id))
            elif _is_better(dist_sq, node.audio_id, heap[0]):
                heapq.heapreplace(heap, _MaxHeapItem(dist_sq, node.audio_id))

            diff = q[node.axis] - node.point[node.axis]
            if diff <= 0.0:
                near, far = node.left, node.right
            else:
                near, far = node.right, node.left

            if near is not None:
                _search(near)

            if far is not None:
                # Dùng <= (không dùng <) để bảo toàn chính xác cả trường hợp hòa biên.
                if len(heap) < limit or (diff * diff) <= heap[0].dist_sq:
                    _search(far)
                else:
                    pruned += 1

        _search(self.root)
        candidates = _finalize_heap(heap)
        elapsed_ms = (perf_counter() - start) * 1000.0

        stats = QueryStats(
            method="kdtree",
            total_nodes=self.size,
            requested_l=requested_l,
            returned_l=len(candidates),
            visited_nodes=visited,
            distance_computations=dist_calls,
            pruned_branches=pruned,
            query_ms=elapsed_ms,
        )
        return SearchResult(candidates=candidates, stats=stats)

    def iter_nodes(self) -> Iterator[KDNode]:
        """Duyệt các nút trong cây theo thứ tự tiền thứ tự (pre-order)."""
        if self.root is None:
            return
        stack: list[KDNode] = [self.root]
        while stack:
            node = stack.pop()
            yield node
            if node.right is not None:
                stack.append(node.right)
            if node.left is not None:
                stack.append(node.left)

    def to_ascii(self, max_depth: int = 4) -> str:
        """Biểu diễn cây dạng văn bản thụt lề để minh họa trực quan."""
        if self.root is None:
            return "<empty KDTree>"

        lines: list[str] = []

        def _render(node: KDNode, level: int, branch: str) -> None:
            prefix = "  " * level + f"{branch} "
            coord = ", ".join(f"{v:.4g}" for v in node.point)
            lines.append(f"{prefix}[axis={node.axis}] {node.audio_id} ({coord})")
            if level + 1 >= max_depth and (node.left is not None or node.right is not None):
                lines.append("  " * (level + 1) + "...")
                return
            if node.left is not None:
                _render(node.left, level + 1, "L:")
            if node.right is not None:
                _render(node.right, level + 1, "R:")

        _render(self.root, 0, "Root:")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        """Tuần tự hóa cây thành danh sách phẳng JSON (an toàn, không dùng pickle)."""
        nodes: list[dict[str, Any]] = []
        if self.root is None:
            return {
                "dim": self.dim,
                "size": 0,
                "depth": 0,
                "build_ms": self.build_ms,
                "root_index": None,
                "nodes": nodes,
            }

        node_to_idx: dict[int, int] = {}
        order: list[KDNode] = []
        stack: list[KDNode] = [self.root]
        while stack:
            node = stack.pop()
            node_to_idx[id(node)] = len(order)
            order.append(node)
            if node.right is not None:
                stack.append(node.right)
            if node.left is not None:
                stack.append(node.left)

        for node in order:
            nodes.append(
                {
                    "audio_id": node.audio_id,
                    "point": [float(x) for x in node.point],
                    "axis": node.axis,
                    "left": node_to_idx[id(node.left)] if node.left is not None else None,
                    "right": node_to_idx[id(node.right)] if node.right is not None else None,
                }
            )

        return {
            "dim": self.dim,
            "size": self.size,
            "depth": self.depth,
            "build_ms": self.build_ms,
            "root_index": 0,
            "nodes": nodes,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "KDTree":
        """Khôi phục cây k-d từ dict phẳng JSON và kiểm tra toàn vẹn cấu trúc."""
        if not isinstance(payload, dict):
            raise ValueError("Dữ liệu cây k-d phải là dict")
        required = {"dim", "size", "depth", "root_index", "nodes"}
        missing = required - payload.keys()
        if missing:
            raise ValueError(f"Thiếu trường snapshot cây: {sorted(missing)}")

        dim = payload["dim"]
        if isinstance(dim, bool) or not isinstance(dim, int) or dim < 1:
            raise ValueError(f"dim cây không hợp lệ: {dim!r}")
        raw_nodes = payload["nodes"]
        if not isinstance(raw_nodes, list):
            raise ValueError("nodes phải là danh sách")

        root_index = payload["root_index"]
        if not raw_nodes:
            if root_index is not None or payload["size"] != 0:
                raise ValueError("Snapshot cây rỗng không nhất quán")
            return cls(root=None, dim=dim, size=0, depth=0, build_ms=float(payload.get("build_ms", 0.0)))

        if isinstance(root_index, bool) or not isinstance(root_index, int) or not (0 <= root_index < len(raw_nodes)):
            raise ValueError(f"root_index không hợp lệ: {root_index!r}")

        created: list[KDNode] = []
        seen_ids: set[str] = set()
        for idx, item in enumerate(raw_nodes):
            if not isinstance(item, dict):
                raise ValueError(f"Nút tại chỉ số {idx} không phải dict")
            audio_id = validate_audio_id(item.get("audio_id"))
            if audio_id in seen_ids:
                raise ValueError(f"Trùng audio_id trong snapshot cây: {audio_id}")
            seen_ids.add(audio_id)

            point_raw = item.get("point")
            if not isinstance(point_raw, list) or len(point_raw) != dim:
                raise ValueError(f"Tọa độ nút {audio_id} không khớp dim={dim}")
            point: list[float] = []
            for val in point_raw:
                if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
                    raise ValueError(f"Tọa độ nút {audio_id} chứa giá trị không hợp lệ: {val!r}")
                point.append(float(val))

            axis = item.get("axis")
            if isinstance(axis, bool) or not isinstance(axis, int) or not (0 <= axis < dim):
                raise ValueError(f"axis nút {audio_id} không hợp lệ: {axis!r}")

            created.append(KDNode(audio_id=audio_id, point=tuple(point), axis=axis))

        parent_seen: set[int] = set()
        for idx, item in enumerate(raw_nodes):
            node = created[idx]
            for child_key in ("left", "right"):
                child_idx = item.get(child_key)
                if child_idx is None:
                    continue
                if isinstance(child_idx, bool) or not isinstance(child_idx, int) or not (0 <= child_idx < len(created)):
                    raise ValueError(f"Chỉ số con {child_key} không hợp lệ tại nút {idx}: {child_idx!r}")
                if child_idx == root_index or child_idx in parent_seen:
                    raise ValueError(f"Cấu trúc cây snapshot không hợp lệ (chu trình hoặc nhiều cha tại nút {child_idx})")
                parent_seen.add(child_idx)
                setattr(node, child_key, created[child_idx])

        # Kiểm tra độ sâu thực tế và số nút có thể đi tới từ gốc.
        reachable = 0
        computed_depth = 0
        stack: list[tuple[KDNode, int]] = [(created[root_index], 1)]
        while stack:
            cur, lvl = stack.pop()
            reachable += 1
            if lvl > computed_depth:
                computed_depth = lvl
            if cur.right is not None:
                stack.append((cur.right, lvl + 1))
            if cur.left is not None:
                stack.append((cur.left, lvl + 1))

        if reachable != len(created) or payload["size"] != len(created):
            raise ValueError("Snapshot cây có nút rời rạc hoặc size không khớp")

        return cls(
            root=created[root_index],
            dim=dim,
            size=len(created),
            depth=computed_depth,
            build_ms=float(payload.get("build_ms", 0.0)),
        )
