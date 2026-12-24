import contextlib
import io
import sys
import unittest
from unittest.mock import patch

import numpy as np

from tv4 import AudioVectorIndex, IndexConfig
from tv5 import __main__ as tv5_cli
from tv5 import (
    SimilaritySearch,
    candidate_coverage_at_k,
    fit_mfcc_scaler,
    hit_rate_at_k,
    precision_at_k,
    recall_at_k,
    rank_by_dtw,
    top_k_overlap,
)


class TestTV5Search(unittest.TestCase):
    def test_empty_gallery_returns_empty_for_all_methods(self) -> None:
        index = AudioVectorIndex()

        def unexpected_loader(_audio_id: str) -> np.ndarray:
            self.fail("Không được tải MFCC khi gallery rỗng")

        engine = SimilaritySearch(index, unexpected_loader)
        query_mfcc = np.zeros((2, 13), dtype=np.float32)
        query_vector = np.zeros(13, dtype=np.float32)
        for method in ("full_dtw", "brute_force", "kdtree"):
            with self.subTest(method=method):
                result = engine.search(
                    query_mfcc,
                    query_vector,
                    top_k=5,
                    top_l=10,
                    method=method,
                )
                self.assertEqual(result.candidates, ())
                self.assertEqual(result.candidate_ids, ())
                self.assertEqual(result.stats.gallery_size, 0)
                self.assertEqual(result.stats.candidate_count, 0)
                self.assertEqual(result.stats.dtw_calls, 0)
                self.assertEqual(result.stats.vector_nodes_visited, 0)

    def test_cli_empty_gallery_exits_before_fitting_scaler(self) -> None:
        with (
            patch.object(sys, "argv", ["tv5", "query.npy", "--manifest", "empty.csv"]),
            patch.object(tv5_cli, "load_query", return_value=(
                np.zeros((1, 13), dtype=np.float32),
                np.zeros(13, dtype=np.float32),
            )),
            patch.object(tv5_cli.Path, "open", return_value=io.StringIO("path,mfcc_path\n")),
            patch.object(
                tv5_cli.AudioVectorIndex,
                "from_mfcc_manifest",
                return_value=AudioVectorIndex(),
            ),
            patch.object(tv5_cli, "fit_mfcc_scaler", side_effect=AssertionError("unexpected scaler fit")),
            contextlib.redirect_stdout(io.StringIO()) as output,
        ):
            tv5_cli.main()
        self.assertIn("Gallery rỗng", output.getvalue())

    def test_top_l_must_be_at_least_top_k(self) -> None:
        index = AudioVectorIndex()
        engine = SimilaritySearch(index, lambda _audio_id: np.zeros((1, 13), dtype=np.float32))
        for method in ("full_dtw", "brute_force", "kdtree"):
            with self.subTest(method=method):
                with self.assertRaisesRegex(ValueError, "top_l phải >= top_k"):
                    engine.search(
                        np.zeros((1, 13), dtype=np.float32),
                        np.zeros(13, dtype=np.float32),
                        top_k=10,
                        top_l=5,
                        method=method,
                    )

    def test_top_l_must_be_positive(self) -> None:
        index = AudioVectorIndex()
        engine = SimilaritySearch(index, lambda _audio_id: np.zeros((1, 13), dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "top_l phải là số nguyên >= 1"):
            engine.search(
                np.zeros((1, 13), dtype=np.float32),
                np.zeros(13, dtype=np.float32),
                top_k=1,
                top_l=0,
            )

    def test_gallery_mfcc_scaler_uses_all_frames_and_handles_constant_dimension(self) -> None:
        matrices = [
            np.array([[1.0, 5.0], [3.0, 5.0]], dtype=np.float32),
            np.array([[5.0, 5.0]], dtype=np.float32),
        ]
        mean, std = fit_mfcc_scaler(matrices, expected_dim=2)
        np.testing.assert_allclose(mean, [3.0, 5.0])
        self.assertAlmostEqual(float(std[0]), np.sqrt(8.0 / 3.0), places=6)
        self.assertGreater(float(std[1]), 0.0)

    def test_metrics_hand_worked(self) -> None:
        ranked = ["dog_a", "cat_a", "dog_b", "bird_a", "dog_c"]
        relevant = {"dog_a", "dog_b", "dog_c", "dog_d"}
        self.assertAlmostEqual(precision_at_k(ranked, relevant, 5), 3 / 5)
        self.assertAlmostEqual(recall_at_k(ranked, relevant, 5), 3 / 4)
        self.assertEqual(hit_rate_at_k(ranked, relevant, 5), 1.0)
        self.assertAlmostEqual(candidate_coverage_at_k(ranked, set(ranked[:3]), 5), 3 / 5)
        self.assertAlmostEqual(top_k_overlap(ranked[:3], ["cat_a", "dog_a", "dog_b"], 3), 1.0)

    def test_rank_by_dtw_stable_and_normalized(self) -> None:
        q = np.array([[0.0], [1.0], [2.0]], dtype=np.float32)
        mfcc = {
            "b": np.array([[0.0], [0.5], [1.5], [2.0]], dtype=np.float32),
            "a": np.array([[0.0], [1.0], [2.0]], dtype=np.float32),
        }
        ranked, calls, elapsed = rank_by_dtw(q, mfcc.keys(), mfcc.get, top_k=2)
        self.assertEqual(calls, 2)
        self.assertGreaterEqual(elapsed, 0.0)
        self.assertEqual([r.audio_id for r in ranked], ["a", "b"])
        self.assertEqual(ranked[0].distance, 0.0)

    def test_similarity_search_full_brute_kdtree(self) -> None:
        index = AudioVectorIndex(IndexConfig(dim=2))
        index.add("a", [0.0, 0.0], metadata={"label": "A"})
        index.add("b", [1.0, 0.0], metadata={"label": "B"})
        index.add("c", [5.0, 0.0], metadata={"label": "C"})
        index.rebuild()
        matrices = {
            "a": np.array([[0.0], [0.0]], dtype=np.float32),
            "b": np.array([[1.0], [1.0]], dtype=np.float32),
            "c": np.array([[5.0], [5.0]], dtype=np.float32),
        }
        engine = SimilaritySearch(index, matrices.get)
        q = np.array([[0.0], [0.0]], dtype=np.float32)
        for method in ("full_dtw", "brute_force", "kdtree"):
            response = engine.search(q, [0.0, 0.0], top_k=3, top_l=3, method=method)
            self.assertEqual(response.candidates[0].audio_id, "a")
            self.assertEqual(response.stats.dtw_calls, 3)
            self.assertEqual(len(response.candidate_ids), 3)

    def test_validation_guards(self) -> None:
        index = AudioVectorIndex()
        engine = SimilaritySearch(index, lambda _audio_id: np.zeros((1, 13), dtype=np.float32))
        with self.assertRaises(ValueError):
            engine.search(np.zeros((2, 13), dtype=np.float32), np.zeros(13), top_k=0)
        with self.assertRaises(ValueError):
            engine.search(np.zeros((2, 13), dtype=np.float32), np.zeros(13), method="bad")


if __name__ == "__main__":
    unittest.main()
