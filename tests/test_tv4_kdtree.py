"""Bộ kiểm thử đơn vị và tích hợp cho module lập chỉ mục cây k-d (TV4)."""

import csv
import math
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

import numpy as np

from tv4 import (
    FEATURE_VERSION,
    VECTOR_DIM,
    AudioVectorIndex,
    IndexConfig,
    KDTree,
    VectorScaler,
    brute_force_search,
    mfcc_to_mean_vector,
)

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "results" / "mfcc_manifest.csv"


def _to_points(vectors: np.ndarray, ids: list[str]) -> list[tuple[str, tuple[float, ...]]]:
    return [
        (audio_id, tuple(float(x) for x in row))
        for audio_id, row in zip(ids, vectors, strict=True)
    ]


class TestTV4KDTree(unittest.TestCase):
    """Kiểm thử toàn diện từ 2D tính tay đến tích hợp dữ liệu thật 13 chiều."""

    def test_2d_hand_worked_structure_exact_and_pruning(self) -> None:
        points = [
            ("A", (2.0, 3.0)),
            ("B", (3.0, 1.5)),
            ("C", (4.0, 7.0)),
            ("D", (5.0, 4.0)),
            ("E", (7.0, 2.0)),
            ("F", (8.0, 6.0)),
            ("G", (9.0, 1.0)),
        ]
        ids = [p[0] for p in points]
        arr = np.asarray([p[1] for p in points], dtype=np.float32)
        tree = KDTree.build(arr, ids, dim=2)

        # Kiểm tra cấu trúc trung vị theo trục x -> y.
        self.assertEqual(tree.size, 7)
        self.assertEqual(tree.depth, 3)
        self.assertIsNotNone(tree.root)
        self.assertEqual(tree.root.audio_id, "D")
        self.assertEqual(tree.root.axis, 0)
        self.assertEqual(tree.root.left.audio_id, "A")
        self.assertEqual(tree.root.left.axis, 1)
        self.assertEqual(tree.root.right.audio_id, "E")
        self.assertEqual(tree.root.right.axis, 1)

        query = np.asarray([2.5, 2.5], dtype=np.float32)
        kd_res = tree.query(query, top_l=2)
        bf_res = brute_force_search(query, points, top_l=2, dim=2)

        self.assertEqual(
            [c.audio_id for c in kd_res.candidates],
            ["A", "B"],
        )
        self.assertEqual(
            [c.audio_id for c in kd_res.candidates],
            [c.audio_id for c in bf_res.candidates],
        )
        self.assertAlmostEqual(kd_res.candidates[0].distance, math.sqrt(0.5), places=6)
        self.assertAlmostEqual(kd_res.candidates[1].distance, math.sqrt(1.25), places=6)
        self.assertGreaterEqual(kd_res.stats.pruned_branches, 1)
        self.assertLess(kd_res.stats.visited_nodes, kd_res.stats.total_nodes)

    def test_13d_random_matches_brute_force_across_l(self) -> None:
        rng = np.random.default_rng(12345)
        vectors = rng.normal(loc=0.0, scale=2.5, size=(120, VECTOR_DIM)).astype(np.float32)
        ids = [f"clip_{i:03d}" for i in range(120)]
        points = _to_points(vectors, ids)
        tree = KDTree.build(vectors, ids, dim=VECTOR_DIM)
        queries = rng.normal(loc=0.0, scale=2.5, size=(15, VECTOR_DIM)).astype(np.float32)

        for q in queries:
            for top_l in (1, 5, 10, 20, 50, 120, 200):
                kd_res = tree.query(q, top_l=top_l)
                bf_res = brute_force_search(q, points, top_l=top_l, dim=VECTOR_DIM)
                self.assertEqual(kd_res.stats.returned_l, min(top_l, 120))
                self.assertEqual(
                    [c.audio_id for c in kd_res.candidates],
                    [c.audio_id for c in bf_res.candidates],
                )
                for a, b in zip(kd_res.candidates, bf_res.candidates, strict=True):
                    self.assertLessEqual(abs(a.distance - b.distance), 1e-12)

    def test_duplicate_coordinates_and_equidistant_tie_break(self) -> None:
        # Nhiều điểm trùng tọa độ và cách đều qua mặt phẳng chia x = 5.
        points = [
            ("id_e", (5.0, 0.0)),
            ("id_b", (5.0, 0.0)),
            ("id_d", (4.0, 0.0)),
            ("id_a", (6.0, 0.0)),
            ("id_c", (5.0, 1.0)),
            ("id_f", (5.0, -1.0)),
        ]
        ids = [p[0] for p in points]
        arr = np.asarray([p[1] for p in points], dtype=np.float32)
        tree = KDTree.build(arr, ids, dim=2)
        query = np.asarray([5.0, 0.0], dtype=np.float32)

        for top_l in (1, 2, 3, 4, 5, 6):
            kd_res = tree.query(query, top_l=top_l)
            bf_res = brute_force_search(query, points, top_l=top_l, dim=2)
            self.assertEqual(
                [c.audio_id for c in kd_res.candidates],
                [c.audio_id for c in bf_res.candidates],
            )
            self.assertEqual(kd_res.candidates[0].audio_id, "id_b")
            if top_l >= 2:
                self.assertEqual(kd_res.candidates[1].audio_id, "id_e")

    def test_empty_and_single_item_gallery(self) -> None:
        empty_idx = AudioVectorIndex()
        q = np.zeros(VECTOR_DIM, dtype=np.float32)
        res_empty = empty_idx.query(q, top_l=5)
        self.assertEqual(res_empty.candidates, ())
        self.assertEqual(res_empty.stats.total_nodes, 0)
        self.assertEqual(empty_idx.status, "empty")

        single_idx = AudioVectorIndex()
        v = np.arange(VECTOR_DIM, dtype=np.float32)
        single_idx.add("only_one", v, metadata={"label": "test"})
        res_single = single_idx.query(v, top_l=10)
        self.assertEqual(len(res_single.candidates), 1)
        self.assertEqual(res_single.candidates[0].audio_id, "only_one")
        self.assertEqual(res_single.candidates[0].distance, 0.0)
        self.assertTrue(np.all(single_idx.scaler.std == 0.0))
        self.assertTrue(np.all(single_idx.scaler.safe_std == np.float32(1e-8)))

    def test_scaler_zero_variance_dimension(self) -> None:
        mat = np.array(
            [
                [1.0, 5.0, -2.0],
                [3.0, 5.0, 0.0],
                [5.0, 5.0, 2.0],
            ],
            dtype=np.float32,
        )
        scaler = VectorScaler.fit(mat, eps=1e-8, expected_dim=3)
        self.assertEqual(float(scaler.std[1]), 0.0)
        self.assertEqual(scaler.safe_std[1], np.float32(1e-8))

        scaled = scaler.transform(mat)
        self.assertTrue(np.isfinite(scaled).all())
        self.assertTrue(np.allclose(scaled[:, 1], 0.0))
        restored = scaler.inverse_transform(scaled)
        self.assertTrue(np.allclose(restored, mat, atol=1e-6))

        # Điểm khác biệt trên chiều phương sai 0 vẫn cho giá trị hữu hạn.
        probe = np.array([3.0, 5.0 + 1e-4, 0.0], dtype=np.float32)
        scaled_probe = scaler.transform(probe)
        self.assertTrue(np.isfinite(scaled_probe).all())

    def test_mfcc_to_mean_vector_matches_tv2_saved_vectors(self) -> None:
        with MANIFEST_PATH.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))[:10]
        for row in rows:
            mfcc = np.load(ROOT / row["mfcc_path"], allow_pickle=False)
            saved_vec = np.load(ROOT / row["vector_path"], allow_pickle=False)
            computed = mfcc_to_mean_vector(mfcc, expected_dim=VECTOR_DIM)
            self.assertEqual(computed.dtype, np.float32)
            self.assertEqual(computed.shape, (VECTOR_DIM,))
            self.assertTrue(np.array_equal(computed, saved_vec))

    def test_real_dataset_integration_exact_match(self) -> None:
        idx = AudioVectorIndex.from_mfcc_manifest(MANIFEST_PATH, build=True)
        self.assertEqual(idx.size, 450)
        self.assertEqual(idx.status, "ready")

        probe_ids = idx.audio_ids[::45]
        for qid in probe_ids:
            q_vec = idx.get_record(qid).raw_vector
            for top_l in (1, 5, 20, 50):
                kd_res = idx.query(q_vec, top_l=top_l, method="kdtree")
                bf_res = idx.query(q_vec, top_l=top_l, method="brute_force")
                self.assertEqual(kd_res.candidates[0].audio_id, qid)
                self.assertEqual(
                    [c.audio_id for c in kd_res.candidates],
                    [c.audio_id for c in bf_res.candidates],
                )
                for a, b in zip(kd_res.candidates, bf_res.candidates, strict=True):
                    self.assertLessEqual(abs(a.distance - b.distance), 1e-12)

    def test_dynamic_update_lifecycle_and_lazy_rebuild(self) -> None:
        idx = AudioVectorIndex(IndexConfig(dim=2))
        idx.add("p1", [0.0, 0.0], metadata={"label": "a"})
        idx.add("p2", [1.0, 0.0], metadata={"label": "a"})
        idx.add("p3", [5.0, 0.0], metadata={"label": "b"})
        idx.rebuild()
        v1 = idx.index_version
        r1 = idx.gallery_revision

        # Sửa metadata không làm bẩn cây và không tăng revision/version.
        updated = idx.update_metadata("p1", note="renamed")
        self.assertEqual(updated["note"], "renamed")
        self.assertFalse(idx.is_dirty)
        self.assertEqual(idx.index_version, v1)
        self.assertEqual(idx.gallery_revision, r1)

        # Xóa nút -> stale -> auto_rebuild=False phải báo RuntimeError.
        idx.remove("p1")
        self.assertTrue(idx.is_dirty)
        self.assertEqual(idx.status, "stale")
        with self.assertRaises(RuntimeError):
            idx.query([0.0, 0.0], top_l=2, auto_rebuild=False)

        # Truy vấn mặc định tự lazy rebuild và không trả về ID đã xóa.
        res = idx.query([0.0, 0.0], top_l=3)
        self.assertTrue(res.rebuilt)
        self.assertEqual(idx.index_version, v1 + 1)
        self.assertEqual([c.audio_id for c in res.candidates], ["p2", "p3"])

        # upsert thay vector p3 về gần gốc tọa độ -> tự rebuild và đổi thứ hạng.
        idx.upsert("p3", [0.1, 0.0], metadata={"label": "b_moved"})
        self.assertTrue(idx.is_dirty)
        res2 = idx.query([0.0, 0.0], top_l=2)
        self.assertTrue(res2.rebuilt)
        self.assertEqual(idx.index_version, v1 + 2)
        self.assertEqual([c.audio_id for c in res2.candidates], ["p3", "p2"])

    def test_validation_guards_and_feature_version_reset(self) -> None:
        idx = AudioVectorIndex(IndexConfig(dim=3, feature_version="v1"))
        idx.add("a", [1.0, 2.0, 3.0], feature_version="v1")

        with self.assertRaises(ValueError):
            idx.add("a", [1.0, 2.0, 3.0])
        with self.assertRaises(ValueError):
            idx.add("", [1.0, 2.0, 3.0])
        with self.assertRaises(ValueError):
            idx.add("bad_dim", [1.0, 2.0])
        with self.assertRaises(ValueError):
            idx.add("has_nan", [1.0, float("nan"), 3.0])
        with self.assertRaises(ValueError):
            idx.add("has_inf", [1.0, float("inf"), 3.0])
        with self.assertRaises(ValueError):
            idx.add("bad_ver", [1.0, 2.0, 3.0], feature_version="v2")
        with self.assertRaises(ValueError):
            idx.query([1.0, 2.0, 3.0], top_l=0)
        with self.assertRaises(ValueError):
            idx.query([1.0, 2.0, 3.0], top_l=True)
        with self.assertRaises(ValueError):
            KDTree.build(np.zeros((2, 3), dtype=np.float32), ["only_one"])
        with self.assertRaises(ValueError):
            KDTree.build(np.zeros((2, 3), dtype=np.float32), ["dup", "dup"])
        with self.assertRaises(KeyError):
            idx.remove("missing")

        # reset cho phép đổi feature_version hợp lệ.
        idx.reset(feature_version="v2")
        self.assertEqual(idx.size, 0)
        self.assertEqual(idx.feature_version, "v2")
        idx.add("b", [0.0, 1.0, 2.0], feature_version="v2")
        self.assertEqual(idx.size, 1)
        self.assertEqual(FEATURE_VERSION, "mfcc_psf_v1")

    def test_snapshot_roundtrip_no_pickle_and_sqlite_meta(self) -> None:
        idx = AudioVectorIndex.from_mfcc_manifest(MANIFEST_PATH, build=True)
        q_vec = idx.get_record(idx.audio_ids[0]).raw_vector
        expected = idx.query(q_vec, top_l=10)

        with tempfile.TemporaryDirectory() as tmp:
            snap_dir = Path(tmp) / "snap"
            paths = idx.save_snapshot(snap_dir)
            self.assertTrue(paths["snapshot"].exists())
            self.assertTrue(paths["vectors"].exists())

            # Kiểm chứng tải được với allow_pickle=False.
            with np.load(paths["vectors"], allow_pickle=False) as npz:
                self.assertEqual(npz["raw_vectors"].shape, (450, VECTOR_DIM))
                self.assertEqual(npz["scaled_vectors"].shape, (450, VECTOR_DIM))

            loaded = AudioVectorIndex.load_snapshot(snap_dir)
            self.assertEqual(loaded.get_index_meta(), idx.get_index_meta())
            actual = loaded.query(q_vec, top_l=10)
            self.assertFalse(actual.rebuilt)
            self.assertEqual(actual.candidates, expected.candidates)

            db_path = Path(tmp) / "index.db"
            loaded.write_sqlite_meta(
                db_path,
                scaler_path=str(paths["snapshot"]),
                tree_path=str(paths["snapshot"]),
            )
            with closing(sqlite3.connect(db_path)) as conn:
                row = conn.execute(
                    "SELECT index_version, gallery_revision, feature_version, vector_dim, vector_count, status "
                    "FROM index_meta WHERE index_version = ?",
                    (loaded.index_version,),
                ).fetchone()
            self.assertEqual(
                row,
                (
                    loaded.index_version,
                    loaded.gallery_revision,
                    FEATURE_VERSION,
                    VECTOR_DIM,
                    450,
                    "ready",
                ),
            )

    def test_no_forbidden_dependencies_imported(self) -> None:
        forbidden_prefixes = ("scipy", "sklearn", "faiss", "python_speech_features")
        tv4_dir = ROOT / "tv4"
        for py_file in tv4_dir.glob("*.py"):
            text = py_file.read_text(encoding="utf-8")
            for bad in forbidden_prefixes:
                self.assertNotIn(f"import {bad}", text, f"Cấm import {bad} trong {py_file.name}")
                self.assertNotIn(f"from {bad}", text, f"Cấm import {bad} trong {py_file.name}")

        script = (
            "import sys\n"
            "import tv4\n"
            f"forbidden_prefixes = {forbidden_prefixes!r}\n"
            "loaded = [\n"
            "    name for name in sys.modules\n"
            "    if any(name == prefix or name.startswith(prefix + '.') for prefix in forbidden_prefixes)\n"
            "]\n"
            "if loaded:\n"
            "    print(f'Forbidden dependency loaded by importing tv4: {loaded}', file=sys.stderr)\n"
            "    raise SystemExit(1)\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", script],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
