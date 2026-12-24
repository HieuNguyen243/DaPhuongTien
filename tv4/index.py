"""Quản lý vòng đời chỉ mục vector, versioning, lazy rebuild và snapshot (TV4)."""

import csv
import json
import sqlite3
from collections.abc import Iterable, Sequence
from contextlib import closing
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from .config import DEFAULT_INDEX_CONFIG, IndexConfig
from .kdtree import KDTree, SearchResult, brute_force_search
from .vector import (
    VectorScaler,
    mfcc_to_mean_vector,
    validate_audio_id,
    validate_vector,
    validate_vectors_matrix,
)

SNAPSHOT_META_FILE = "index_snapshot.json"
SNAPSHOT_VECTORS_FILE = "vectors.npz"


@dataclass
class IndexRecord:
    """Bản ghi vector gốc và metadata ứng với một audio_id trong kho."""

    audio_id: str
    raw_vector: np.ndarray
    metadata: dict[str, Any] = field(default_factory=dict)


class AudioVectorIndex:
    """Chỉ mục vector 13 chiều hỗ trợ cập nhật kho an toàn và xây lại cây lười (lazy rebuild)."""

    def __init__(self, config: IndexConfig = DEFAULT_INDEX_CONFIG) -> None:
        self.config: IndexConfig = config
        self._records: dict[str, IndexRecord] = {}
        self.gallery_revision: int = 0
        self.index_version: int = 0
        self.built_revision: int | None = None
        self.built_at: str | None = None
        self._scaler: VectorScaler | None = None
        self._tree: KDTree | None = None
        self._scaled_points: list[tuple[str, tuple[float, ...]]] = []

    @property
    def size(self) -> int:
        """Số bản ghi hiện có trong kho."""
        return len(self._records)

    @property
    def dim(self) -> int:
        """Số chiều vector được chỉ mục chấp nhận."""
        return self.config.dim

    @property
    def feature_version(self) -> str:
        """Phiên bản đặc trưng MFCC đang gắn với chỉ mục."""
        return self.config.feature_version

    @property
    def is_dirty(self) -> bool:
        """True nếu dữ liệu đã đổi (hoặc chưa xây lần nào) so với phiên bản cây hiện tại."""
        return self.built_revision != self.gallery_revision

    @property
    def status(self) -> str:
        """Trạng thái chỉ mục: empty, stale hoặc ready."""
        if not self._records:
            return "empty"
        if self.is_dirty:
            return "stale"
        return "ready"

    @property
    def scaler(self) -> VectorScaler | None:
        """Scaler z-score đang hoạt động (None nếu kho rỗng hoặc chưa xây)."""
        return self._scaler

    @property
    def tree(self) -> KDTree | None:
        """Cây k-d đang hoạt động (None nếu kho rỗng hoặc đang stale)."""
        return self._tree

    @property
    def audio_ids(self) -> tuple[str, ...]:
        """Danh sách audio_id hiện có theo thứ tự tăng dần tất định."""
        return tuple(sorted(self._records))

    def __contains__(self, audio_id: object) -> bool:
        return isinstance(audio_id, str) and audio_id in self._records

    def contains(self, audio_id: str) -> bool:
        """Kiểm tra audio_id có nằm trong chỉ mục hay không."""
        return audio_id in self._records

    def get_record(self, audio_id: str) -> IndexRecord:
        """Lấy bản ghi theo audio_id (trả bản sao vector và metadata)."""
        if audio_id not in self._records:
            raise KeyError(f"Không tìm thấy audio_id trong chỉ mục: {audio_id}")
        rec = self._records[audio_id]
        return IndexRecord(
            audio_id=rec.audio_id,
            raw_vector=rec.raw_vector.copy(),
            metadata=dict(rec.metadata),
        )

    def get_metadata(self, audio_id: str) -> dict[str, Any]:
        """Lấy bản sao metadata của một audio_id."""
        if audio_id not in self._records:
            raise KeyError(f"Không tìm thấy audio_id trong chỉ mục: {audio_id}")
        return dict(self._records[audio_id].metadata)

    def _check_feature_version(self, feature_version: str | None) -> None:
        if feature_version is not None and feature_version != self.config.feature_version:
            raise ValueError(
                f"Phiên bản đặc trưng không khớp: chỉ mục dùng {self.config.feature_version!r}, "
                f"nhận {feature_version!r}. Hãy gọi reset(feature_version=...) trước khi nạp."
            )

    def _mark_dirty(self) -> None:
        """Tăng gallery_revision và vô hiệu hóa cây/scaler cũ để tránh trả dữ liệu lỗi thời."""
        self.gallery_revision += 1
        self._scaler = None
        self._tree = None
        self._scaled_points = []

    def add(
        self,
        audio_id: str,
        vector: Any,
        metadata: dict[str, Any] | None = None,
        feature_version: str | None = None,
    ) -> int:
        """Thêm một vector mới; báo lỗi nếu trùng audio_id."""
        valid_id = validate_audio_id(audio_id)
        if valid_id in self._records:
            raise ValueError(f"audio_id đã tồn tại trong chỉ mục: {valid_id}")
        self._check_feature_version(feature_version)
        vec = validate_vector(vector, expected_dim=self.config.dim, name=f"vector[{valid_id}]")
        meta = dict(metadata) if metadata is not None else {}

        self._records[valid_id] = IndexRecord(audio_id=valid_id, raw_vector=vec, metadata=meta)
        self._mark_dirty()
        return self.gallery_revision

    def upsert(
        self,
        audio_id: str,
        vector: Any,
        metadata: dict[str, Any] | None = None,
        feature_version: str | None = None,
    ) -> int:
        """Thêm mới hoặc thay thế vector của một audio_id."""
        valid_id = validate_audio_id(audio_id)
        self._check_feature_version(feature_version)
        vec = validate_vector(vector, expected_dim=self.config.dim, name=f"vector[{valid_id}]")
        meta = dict(metadata) if metadata is not None else {}

        self._records[valid_id] = IndexRecord(audio_id=valid_id, raw_vector=vec, metadata=meta)
        self._mark_dirty()
        return self.gallery_revision

    def add_from_mfcc(
        self,
        audio_id: str,
        mfcc_matrix: Any,
        metadata: dict[str, Any] | None = None,
        feature_version: str | None = None,
        replace: bool = False,
    ) -> int:
        """Tính vector trung bình từ ma trận MFCC (T, D) rồi thêm vào chỉ mục."""
        self._check_feature_version(feature_version)
        vec = mfcc_to_mean_vector(mfcc_matrix, expected_dim=self.config.dim)
        if replace:
            return self.upsert(audio_id, vec, metadata=metadata, feature_version=feature_version)
        return self.add(audio_id, vec, metadata=metadata, feature_version=feature_version)

    def add_batch(
        self,
        audio_ids: Sequence[str],
        vectors: Any,
        metadatas: Sequence[dict[str, Any] | None] | None = None,
        feature_version: str | None = None,
        replace: bool = False,
    ) -> int:
        """Thêm nhiều vector nguyên tử (kiểm tra toàn bộ trước khi thay đổi trạng thái)."""
        self._check_feature_version(feature_version)
        ids = [validate_audio_id(audio_id) for audio_id in audio_ids]
        if len(set(ids)) != len(ids):
            raise ValueError("Danh sách audio_ids đầu vào chứa phần tử trùng lặp")

        matrix = validate_vectors_matrix(vectors, expected_dim=self.config.dim)
        if matrix.shape[0] != len(ids):
            raise ValueError(
                f"Số lượng vector ({matrix.shape[0]}) không khớp số audio_id ({len(ids)})"
            )
        if metadatas is not None and len(metadatas) != len(ids):
            raise ValueError(
                f"Số lượng metadata ({len(metadatas)}) không khớp số audio_id ({len(ids)})"
            )

        if not replace:
            duplicates = [audio_id for audio_id in ids if audio_id in self._records]
            if duplicates:
                raise ValueError(f"audio_id đã tồn tại trong chỉ mục: {duplicates[:5]}")

        if not ids:
            return self.gallery_revision

        meta_list = metadatas if metadatas is not None else [None] * len(ids)
        for audio_id, vec, meta in zip(ids, matrix, meta_list, strict=True):
            self._records[audio_id] = IndexRecord(
                audio_id=audio_id,
                raw_vector=vec.copy(),
                metadata=dict(meta) if meta is not None else {},
            )

        self._mark_dirty()
        return self.gallery_revision

    def remove(self, audio_id: str) -> int:
        """Xóa một bản ghi khỏi kho và vô hiệu hóa cây hiện tại."""
        if audio_id not in self._records:
            raise KeyError(f"Không tìm thấy audio_id để xóa: {audio_id}")
        del self._records[audio_id]
        self._mark_dirty()
        return self.gallery_revision

    def update_metadata(self, audio_id: str, **updates: Any) -> dict[str, Any]:
        """Cập nhật metadata mà KHÔNG tăng gallery_revision và KHÔNG xây lại cây."""
        if audio_id not in self._records:
            raise KeyError(f"Không tìm thấy audio_id để cập nhật metadata: {audio_id}")
        rec = self._records[audio_id]
        rec.metadata.update(updates)
        return dict(rec.metadata)

    def reset(self, feature_version: str | None = None) -> int:
        """Xóa toàn bộ bản ghi và tùy chọn đổi feature_version khi đổi cấu hình MFCC."""
        if feature_version is not None:
            self.config = IndexConfig(
                dim=self.config.dim,
                feature_version=feature_version,
                scaler_eps=self.config.scaler_eps,
                index_format_version=self.config.index_format_version,
            )
        self._records.clear()
        self._mark_dirty()
        return self.gallery_revision

    def rebuild(self) -> dict[str, Any]:
        """Xây lại VectorScaler và KDTree từ toàn bộ vector gốc hiện hành."""
        ordered_ids = sorted(self._records)
        timestamp = datetime.now(UTC).isoformat(timespec="seconds")

        if not ordered_ids:
            self._scaler = None
            self._tree = KDTree(root=None, dim=self.config.dim, size=0, depth=0, build_ms=0.0)
            self._scaled_points = []
        else:
            raw_matrix = np.stack([self._records[i].raw_vector for i in ordered_ids], axis=0)
            scaler = VectorScaler.fit(
                raw_matrix,
                eps=self.config.scaler_eps,
                expected_dim=self.config.dim,
            )
            scaled_matrix = scaler.transform(raw_matrix)
            tree = KDTree.build(scaled_matrix, ordered_ids, dim=self.config.dim)
            scaled_points = [
                (audio_id, tuple(float(x) for x in row))
                for audio_id, row in zip(ordered_ids, scaled_matrix, strict=True)
            ]
            self._scaler = scaler
            self._tree = tree
            self._scaled_points = scaled_points

        self.index_version += 1
        self.built_revision = self.gallery_revision
        self.built_at = timestamp
        return self.get_index_meta()

    def ensure_ready(self) -> bool:
        """Đảm bảo chỉ mục đồng bộ với gallery_revision mới nhất (lazy rebuild)."""
        if self.is_dirty:
            self.rebuild()
            return True
        return False

    def query(
        self,
        query_vector: Any,
        top_l: int = 20,
        *,
        method: str = "kdtree",
        auto_rebuild: bool = True,
    ) -> SearchResult:
        """Truy vấn Top-L ứng viên bằng cây k-d (C) hoặc quét toàn bộ Euclid (B)."""
        if method not in ("kdtree", "brute_force"):
            raise ValueError(f"method không hợp lệ: {method!r} (chỉ nhận 'kdtree' hoặc 'brute_force')")

        q_raw = validate_vector(query_vector, expected_dim=self.config.dim, name="query_vector")

        rebuilt = False
        if self.is_dirty:
            if not auto_rebuild:
                raise RuntimeError(
                    "Chỉ mục đang ở trạng thái stale sau khi kho thay đổi; hãy gọi rebuild() "
                    "hoặc đặt auto_rebuild=True."
                )
            rebuilt = self.ensure_ready()

        if self._tree is None or self._scaler is None:
            empty_result = KDTree(root=None, dim=self.config.dim, size=0, depth=0).query(q_raw, top_l)
            if method == "brute_force":
                empty_result = brute_force_search(q_raw, (), top_l, dim=self.config.dim)
            return SearchResult(
                candidates=empty_result.candidates,
                stats=empty_result.stats,
                index_version=self.index_version,
                gallery_revision=self.gallery_revision,
                rebuilt=rebuilt,
            )

        q_scaled = self._scaler.transform(q_raw)
        if method == "kdtree":
            result = self._tree.query(q_scaled, top_l)
        else:
            result = brute_force_search(q_scaled, self._scaled_points, top_l, dim=self.config.dim)

        return SearchResult(
            candidates=result.candidates,
            stats=result.stats,
            index_version=self.index_version,
            gallery_revision=self.gallery_revision,
            rebuilt=rebuilt,
        )

    def query_from_mfcc(
        self,
        mfcc_matrix: Any,
        top_l: int = 20,
        *,
        method: str = "kdtree",
        auto_rebuild: bool = True,
    ) -> SearchResult:
        """Tính vector trung bình từ ma trận MFCC query rồi truy vấn Top-L."""
        q_vec = mfcc_to_mean_vector(mfcc_matrix, expected_dim=self.config.dim)
        return self.query(q_vec, top_l=top_l, method=method, auto_rebuild=auto_rebuild)

    def get_index_meta(self) -> dict[str, Any]:
        """Trả metadata chỉ mục tương ứng bảng index_meta trong thiết kế hệ thống."""
        return {
            "index_version": self.index_version,
            "gallery_revision": self.gallery_revision,
            "built_revision": self.built_revision,
            "feature_version": self.config.feature_version,
            "vector_dim": self.config.dim,
            "scaler_eps": self.config.scaler_eps,
            "vector_count": len(self._records),
            "tree_depth": self._tree.depth if self._tree is not None else 0,
            "build_ms": round(self._tree.build_ms, 4) if self._tree is not None else 0.0,
            "built_at": self.built_at,
            "status": self.status,
        }

    def save_snapshot(self, directory: str | Path) -> dict[str, Path]:
        """Lưu snapshot chỉ mục bằng JSON + .npz (không dùng pickle)."""
        self.ensure_ready()
        target_dir = Path(directory)
        target_dir.mkdir(parents=True, exist_ok=True)

        ordered_ids = sorted(self._records)
        if ordered_ids:
            raw_matrix = np.stack([self._records[i].raw_vector for i in ordered_ids], axis=0)
            scaled_matrix = np.asarray(
                [pt for _, pt in self._scaled_points],
                dtype=np.float32,
            )
        else:
            raw_matrix = np.empty((0, self.config.dim), dtype=np.float32)
            scaled_matrix = np.empty((0, self.config.dim), dtype=np.float32)

        vectors_path = target_dir / SNAPSHOT_VECTORS_FILE
        np.savez(vectors_path, raw_vectors=raw_matrix, scaled_vectors=scaled_matrix)

        meta_payload = {
            "index_format_version": self.config.index_format_version,
            "meta": self.get_index_meta(),
            "audio_ids": ordered_ids,
            "metadatas": [self._records[i].metadata for i in ordered_ids],
            "scaler": self._scaler.to_dict() if self._scaler is not None else None,
            "tree": self._tree.to_dict() if self._tree is not None else None,
        }
        snapshot_path = target_dir / SNAPSHOT_META_FILE
        snapshot_path.write_text(
            json.dumps(meta_payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return {"snapshot": snapshot_path, "vectors": vectors_path}

    @classmethod
    def load_snapshot(cls, directory: str | Path) -> "AudioVectorIndex":
        """Tải snapshot chỉ mục an toàn (allow_pickle=False) và kiểm tra nhất quán."""
        source_dir = Path(directory)
        snapshot_path = source_dir / SNAPSHOT_META_FILE
        vectors_path = source_dir / SNAPSHOT_VECTORS_FILE
        payload = json.loads(snapshot_path.read_text(encoding="utf-8"))

        if not isinstance(payload, dict):
            raise ValueError("Snapshot JSON phải là dict")
        meta = payload.get("meta")
        if not isinstance(meta, dict):
            raise ValueError("Snapshot thiếu trường meta hợp lệ")

        config = IndexConfig(
            dim=meta["vector_dim"],
            feature_version=meta["feature_version"],
            scaler_eps=meta["scaler_eps"],
            index_format_version=payload["index_format_version"],
        )
        audio_ids = [validate_audio_id(i) for i in payload["audio_ids"]]
        if len(set(audio_ids)) != len(audio_ids):
            raise ValueError("Snapshot chứa audio_id trùng lặp")
        metadatas = payload["metadatas"]
        if len(metadatas) != len(audio_ids):
            raise ValueError("Số lượng metadatas không khớp audio_ids trong snapshot")

        with np.load(vectors_path, allow_pickle=False) as npz:
            raw_matrix = validate_vectors_matrix(npz["raw_vectors"], expected_dim=config.dim)
            scaled_matrix = validate_vectors_matrix(npz["scaled_vectors"], expected_dim=config.dim)

        if raw_matrix.shape[0] != len(audio_ids) or scaled_matrix.shape[0] != len(audio_ids):
            raise ValueError("Số vector trong vectors.npz không khớp snapshot JSON")

        index = cls(config=config)
        index.gallery_revision = int(meta["gallery_revision"])
        index.index_version = int(meta["index_version"])
        index.built_revision = meta["built_revision"]
        index.built_at = meta["built_at"]

        for audio_id, raw_vec, rec_meta in zip(audio_ids, raw_matrix, metadatas, strict=True):
            index._records[audio_id] = IndexRecord(
                audio_id=audio_id,
                raw_vector=raw_vec.copy(),
                metadata=dict(rec_meta) if isinstance(rec_meta, dict) else {},
            )

        if audio_ids:
            if payload["scaler"] is None or payload["tree"] is None:
                raise ValueError("Snapshot không rỗng nhưng thiếu scaler hoặc tree")
            scaler = VectorScaler.from_dict(payload["scaler"])
            if scaler.dim != config.dim:
                raise ValueError("Số chiều scaler trong snapshot không khớp vector_dim")
            tree = KDTree.from_dict(payload["tree"])
            if tree.dim != config.dim or tree.size != len(audio_ids):
                raise ValueError("Cây k-d trong snapshot không khớp số lượng hoặc số chiều")
            index._scaler = scaler
            index._tree = tree
            index._scaled_points = [
                (audio_id, tuple(float(x) for x in row))
                for audio_id, row in zip(audio_ids, scaled_matrix, strict=True)
            ]
        else:
            index._scaler = None
            index._tree = KDTree(root=None, dim=config.dim, size=0, depth=0, build_ms=0.0)
            index._scaled_points = []

        return index

    def write_sqlite_meta(
        self,
        db_path: str | Path,
        *,
        scaler_path: str = "",
        tree_path: str = "",
    ) -> None:
        """Ghi thông tin phiên bản chỉ mục vào bảng index_meta của SQLite."""
        meta = self.get_index_meta()
        target = Path(db_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(target)) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS index_meta (
                    index_version INTEGER PRIMARY KEY,
                    gallery_revision INTEGER NOT NULL,
                    built_revision INTEGER,
                    feature_version TEXT NOT NULL,
                    vector_dim INTEGER NOT NULL,
                    scaler_eps REAL NOT NULL,
                    scaler_path TEXT,
                    tree_path TEXT,
                    vector_count INTEGER NOT NULL,
                    tree_depth INTEGER NOT NULL,
                    build_ms REAL NOT NULL,
                    built_at TEXT,
                    status TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                INSERT OR REPLACE INTO index_meta (
                    index_version, gallery_revision, built_revision, feature_version,
                    vector_dim, scaler_eps, scaler_path, tree_path, vector_count,
                    tree_depth, build_ms, built_at, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    meta["index_version"],
                    meta["gallery_revision"],
                    meta["built_revision"],
                    meta["feature_version"],
                    meta["vector_dim"],
                    meta["scaler_eps"],
                    scaler_path,
                    tree_path,
                    meta["vector_count"],
                    meta["tree_depth"],
                    meta["build_ms"],
                    meta["built_at"],
                    meta["status"],
                ),
            )
            conn.commit()

    @classmethod
    def from_mfcc_manifest(
        cls,
        manifest_path: str | Path,
        root: str | Path | None = None,
        *,
        config: IndexConfig | None = None,
        include_ids: Iterable[str] | None = None,
        exclude_ids: Iterable[str] | None = None,
        build: bool = True,
    ) -> "AudioVectorIndex":
        """Nạp trực tiếp các vector .npy từ results/mfcc_manifest.csv do TV2 xuất."""
        manifest = Path(manifest_path)
        base_dir = Path(root) if root is not None else manifest.resolve().parents[1]
        cfg = config if config is not None else DEFAULT_INDEX_CONFIG

        include_set = set(include_ids) if include_ids is not None else None
        exclude_set = set(exclude_ids) if exclude_ids is not None else set()

        audio_ids: list[str] = []
        vectors: list[np.ndarray] = []
        metadatas: list[dict[str, Any]] = []

        with manifest.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                rel_path = row["path"]
                audio_id = rel_path.removeprefix("dataset/").removesuffix(".wav")
                if include_set is not None and audio_id not in include_set:
                    continue
                if audio_id in exclude_set:
                    continue

                if row["feature_version"] != cfg.feature_version:
                    raise ValueError(
                        f"Dòng {audio_id} có feature_version={row['feature_version']!r}, "
                        f"không khớp cấu hình chỉ mục {cfg.feature_version!r}"
                    )
                if int(row["feature_dim"]) != cfg.dim:
                    raise ValueError(
                        f"Dòng {audio_id} có feature_dim={row['feature_dim']}, "
                        f"không khớp cấu hình chỉ mục {cfg.dim}"
                    )

                vec_path = base_dir / row["vector_path"]
                vec = np.load(vec_path, allow_pickle=False)
                vectors.append(validate_vector(vec, expected_dim=cfg.dim, name=str(vec_path)))
                audio_ids.append(audio_id)
                metadatas.append(
                    {
                        "label": row["label"],
                        "path": rel_path,
                        "sample_count": int(row["sample_count"]),
                        "frame_count": int(row["frame_count"]),
                        "feature_version": row["feature_version"],
                        "mfcc_path": row["mfcc_path"],
                        "vector_path": row["vector_path"],
                    }
                )

        index = cls(config=cfg)
        if audio_ids:
            index.add_batch(
                audio_ids,
                np.stack(vectors, axis=0),
                metadatas=metadatas,
                feature_version=cfg.feature_version,
            )
        if build:
            index.rebuild()
        return index
