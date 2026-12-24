"""Đánh giá độc lập chỉ mục cây k-d (TV4) trên tập 450 clip thật (chia fold chống rò rỉ)."""

import csv
import random
import re
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from .index import AudioVectorIndex

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "results" / "mfcc_manifest.csv"
METADATA_PATH = ROOT / "dataset" / "metadata.csv"
RESULTS_DIR = ROOT / "results"
BENCHMARK_CSV = RESULTS_DIR / "kdtree_benchmark.csv"
SAMPLE_QUERY_CSV = RESULTS_DIR / "kdtree_sample_query.csv"

SEED = 42
WARMUP_RUNS = 1
REPEAT_RUNS = 5
FULL_L_VALUES = (5, 10, 20, 50, 100, 200)
SUBSCALE_L_VALUES = (20, 50)
SUBSCALES = (100, 200, 300)


def _percentile(values: list[float], pct: float) -> float:
    """Tính phân vị tuyến tính đơn giản cho danh sách không rỗng."""
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * (pct / 100.0)
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    frac = pos - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def build_leak_free_split(
    metadata_path: Path = METADATA_PATH,
) -> tuple[list[str], list[str], list[str], dict[str, str]]:
    """Tách gallery/query theo fold và di chuyển bản ghi trùng nguồn sang gallery.

    - UrbanSound8K: fold 1-8 vào gallery, fold 9-10 vào query.
    - ESC-50: fold 1-4 vào gallery, fold 5 vào query.
    Nếu cùng recording ID (fsID/clip_id) xuất hiện ở cả hai phía, toàn bộ clip
    liên quan bên query sẽ được chuyển sang gallery để loại bỏ rò rỉ dữ liệu.
    """
    gallery: list[dict[str, Any]] = []
    query: list[dict[str, Any]] = []
    labels: dict[str, str] = {}

    with metadata_path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            rel = row["path"]
            audio_id = rel.removesuffix(".wav")
            stem = Path(rel).stem
            labels[audio_id] = row["label"]

            if row["source"] == "UrbanSound8K":
                match = re.search(r"fold(\d+)", row["url"])
                if not match:
                    raise ValueError(f"Không trích xuất được fold cho {audio_id}")
                fold = int(match.group(1))
                rec_id = f"US8K:{stem.split('-')[0]}"
                is_query = fold >= 9
            else:
                fold = int(stem.split("-")[0])
                rec_id = f"ESC50:{stem.split('-')[1]}"
                is_query = fold == 5

            item = {"audio_id": audio_id, "label": row["label"], "rec_id": rec_id}
            (query if is_query else gallery).append(item)

    gallery_recs = {item["rec_id"] for item in gallery}
    moved_ids: list[str] = []
    clean_query: list[dict[str, Any]] = []
    for item in query:
        if item["rec_id"] in gallery_recs:
            gallery.append(item)
            moved_ids.append(item["audio_id"])
        else:
            clean_query.append(item)

    g_recs_final = {item["rec_id"] for item in gallery}
    q_recs_final = {item["rec_id"] for item in clean_query}
    assert not (g_recs_final & q_recs_final), "Còn recording ID bị trùng giữa gallery và query!"

    g_labels = {item["label"] for item in gallery}
    q_labels = {item["label"] for item in clean_query}
    assert len(g_labels) == 15 and len(q_labels) == 15, "Cả gallery và query phải đủ 15 lớp!"

    return (
        sorted(item["audio_id"] for item in gallery),
        sorted(item["audio_id"] for item in clean_query),
        sorted(moved_ids),
        labels,
    )


def build_nested_order(gallery_ids: list[str], labels: dict[str, str], seed: int = SEED) -> list[str]:
    """Sắp thứ tự phân tầng theo nhãn (round-robin) để các tập con N lồng nhau."""
    by_label: dict[str, list[str]] = defaultdict(list)
    for audio_id in gallery_ids:
        by_label[labels[audio_id]].append(audio_id)

    rng = random.Random(seed)
    for items in by_label.values():
        items.sort()
        rng.shuffle(items)

    ordered: list[str] = []
    label_names = sorted(by_label)
    while len(ordered) < len(gallery_ids):
        for name in label_names:
            if by_label[name]:
                ordered.append(by_label[name].pop())
    return ordered


def _time_method(
    index: AudioVectorIndex,
    query_vec: np.ndarray,
    top_l: int,
    method: str,
) -> tuple[Any, list[float]]:
    """Chạy warm-up và lặp đo thời gian cho một truy vấn bằng perf_counter."""
    for _ in range(WARMUP_RUNS):
        last = index.query(query_vec, top_l=top_l, method=method, auto_rebuild=False)
    times: list[float] = []
    for _ in range(REPEAT_RUNS):
        last = index.query(query_vec, top_l=top_l, method=method, auto_rebuild=False)
        times.append(last.stats.query_ms)
    return last, times


def verify_dynamic_updates(
    index: AudioVectorIndex,
    probe_query: np.ndarray,
    top_l: int = 20,
) -> dict[str, Any]:
    """Kiểm chứng vòng đời: sửa metadata không rebuild; xóa/thêm tự động rebuild."""
    baseline = index.query(probe_query, top_l=top_l, method="kdtree")
    version_before = index.index_version
    revision_before = index.gallery_revision

    target_ids = [cand.audio_id for cand in baseline.candidates[:5]]
    saved_records = [index.get_record(audio_id) for audio_id in target_ids]

    # 1. Sửa metadata không làm bẩn cây.
    index.update_metadata(target_ids[0], note="tv4_check")
    assert not index.is_dirty
    assert index.index_version == version_before
    assert index.gallery_revision == revision_before

    # 2. Xóa 5 clip đứng đầu -> cây chuyển stale, truy vấn kế tiếp tự rebuild.
    for audio_id in target_ids:
        index.remove(audio_id)
    assert index.is_dirty and index.status == "stale"

    after_remove = index.query(probe_query, top_l=top_l, method="kdtree")
    assert after_remove.rebuilt is True
    assert index.index_version == version_before + 1
    returned_after_remove = {cand.audio_id for cand in after_remove.candidates}
    assert returned_after_remove.isdisjoint(target_ids), "Clip đã xóa vẫn xuất hiện!"

    # 3. Thêm lại 5 clip -> tự rebuild và khôi phục chính xác 100% Top-L ban đầu.
    for rec in saved_records:
        index.add(rec.audio_id, rec.raw_vector, metadata=rec.metadata)
    assert index.is_dirty

    after_restore = index.query(probe_query, top_l=top_l, method="kdtree")
    assert after_restore.rebuilt is True
    assert index.index_version == version_before + 2
    assert [c.audio_id for c in after_restore.candidates] == [c.audio_id for c in baseline.candidates]

    return {
        "metadata_no_rebuild": True,
        "removed_count": len(target_ids),
        "removed_ids_absent": True,
        "restored_exact_match": True,
        "versions": (version_before, after_remove.index_version, after_restore.index_version),
    }


def run_evaluation() -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Chạy toàn bộ đánh giá TV4 trên dataset 450 clip và lưu CSV kết quả."""
    gallery_ids, query_ids, moved_ids, labels = build_leak_free_split()
    nested_order = build_nested_order(gallery_ids, labels, seed=SEED)

    # Tải sẵn toàn bộ vector query từ manifest.
    query_store = AudioVectorIndex.from_mfcc_manifest(
        MANIFEST_PATH,
        include_ids=query_ids,
        build=False,
    )
    query_pairs = [(qid, query_store.get_record(qid).raw_vector) for qid in query_ids]

    scales = [n for n in SUBSCALES if n < len(gallery_ids)] + [len(gallery_ids)]
    bench_rows: list[dict[str, Any]] = []
    sample_rows: list[dict[str, Any]] = []
    full_index: AudioVectorIndex | None = None

    for n_size in scales:
        subset_ids = nested_order[:n_size]
        idx = AudioVectorIndex.from_mfcc_manifest(
            MANIFEST_PATH,
            include_ids=subset_ids,
            build=True,
        )
        if n_size == len(gallery_ids):
            full_index = idx

        meta = idx.get_index_meta()
        l_values = FULL_L_VALUES if n_size == len(gallery_ids) else SUBSCALE_L_VALUES

        for top_l in l_values:
            exact_matches = 0
            max_dist_diff = 0.0
            visited_list: list[int] = []
            pruned_list: list[int] = []
            brute_times_all: list[float] = []
            kd_times_all: list[float] = []

            for qid, q_vec in query_pairs:
                bf_res, bf_times = _time_method(idx, q_vec, top_l, "brute_force")
                kd_res, kd_times = _time_method(idx, q_vec, top_l, "kdtree")

                bf_ids = [c.audio_id for c in bf_res.candidates]
                kd_ids = [c.audio_id for c in kd_res.candidates]
                is_exact = bf_ids == kd_ids
                dist_diff = max(
                    (abs(a.distance - b.distance) for a, b in zip(bf_res.candidates, kd_res.candidates, strict=True)),
                    default=0.0,
                )
                assert is_exact and dist_diff <= 1e-12, (
                    f"Sai lệch B vs C tại N={n_size}, L={top_l}, query={qid}: diff={dist_diff}"
                )

                exact_matches += int(is_exact)
                max_dist_diff = max(max_dist_diff, dist_diff)
                visited_list.append(kd_res.stats.visited_nodes)
                pruned_list.append(kd_res.stats.pruned_branches)
                brute_times_all.extend(bf_times)
                kd_times_all.extend(kd_times)

                # Ghi log chi tiết từng query tại cấu hình chính (N_full, L=20).
                if n_size == len(gallery_ids) and top_l == 20:
                    q_label = labels[qid]
                    top1 = kd_res.candidates[0]
                    top5_hits = sum(1 for c in kd_res.candidates[:5] if labels[c.audio_id] == q_label)
                    top20_hits = sum(1 for c in kd_res.candidates[:20] if labels[c.audio_id] == q_label)
                    sample_rows.append(
                        {
                            "query_id": qid,
                            "query_label": q_label,
                            "exact_match": is_exact,
                            "max_dist_diff": f"{dist_diff:.2e}",
                            "visited_nodes": kd_res.stats.visited_nodes,
                            "total_nodes": n_size,
                            "visit_ratio_pct": round(kd_res.stats.visit_ratio * 100.0, 2),
                            "pruned_branches": kd_res.stats.pruned_branches,
                            "brute_ms": round(statistics.median(bf_times), 4),
                            "kdtree_ms": round(statistics.median(kd_times), 4),
                            "top1_id": top1.audio_id,
                            "top1_label": labels[top1.audio_id],
                            "top1_dist": round(top1.distance, 6),
                            "same_label_in_top5": top5_hits,
                            "same_label_in_top20": top20_hits,
                        }
                    )

            brute_med = statistics.median(brute_times_all)
            kd_med = statistics.median(kd_times_all)
            avg_visited = sum(visited_list) / len(visited_list)
            avg_pruned = sum(pruned_list) / len(pruned_list)

            bench_rows.append(
                {
                    "N": n_size,
                    "L": top_l,
                    "num_queries": len(query_pairs),
                    "tree_depth": meta["tree_depth"],
                    "build_ms": round(meta["build_ms"], 4),
                    "exact_match_rate_pct": round(100.0 * exact_matches / len(query_pairs), 2),
                    "max_dist_diff": f"{max_dist_diff:.2e}",
                    "avg_visited_nodes": round(avg_visited, 2),
                    "visit_ratio_pct": round(100.0 * avg_visited / n_size, 2),
                    "avg_pruned_branches": round(avg_pruned, 2),
                    "brute_median_ms": round(brute_med, 4),
                    "brute_p95_ms": round(_percentile(brute_times_all, 95.0), 4),
                    "kdtree_median_ms": round(kd_med, 4),
                    "kdtree_p95_ms": round(_percentile(kd_times_all, 95.0), 4),
                    "speedup_median": round(brute_med / kd_med, 3) if kd_med > 0 else 0.0,
                }
            )

    assert full_index is not None
    dyn_report = verify_dynamic_updates(full_index, query_pairs[0][1], top_l=20)
    dyn_report["moved_for_leak_free"] = moved_ids
    dyn_report["gallery_size"] = len(gallery_ids)
    dyn_report["query_size"] = len(query_ids)

    RESULTS_DIR.mkdir(exist_ok=True)
    with BENCHMARK_CSV.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(bench_rows[0].keys()))
        writer.writeheader()
        writer.writerows(bench_rows)

    with SAMPLE_QUERY_CSV.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(sample_rows[0].keys()))
        writer.writeheader()
        writer.writerows(sample_rows)

    return bench_rows, sample_rows, dyn_report


def main() -> None:
    bench_rows, sample_rows, dyn_report = run_evaluation()
    print(
        f"Split: gallery={dyn_report['gallery_size']}, query={dyn_report['query_size']}, "
        f"moved_to_gallery={dyn_report['moved_for_leak_free']}"
    )
    print(
        f"\n{'N':>4} {'L':>4} {'Depth':>5} {'Exact%':>7} {'Visited':>8} "
        f"{'Visit%':>7} {'Pruned':>7} {'Brute_ms':>9} {'KD_ms':>8} {'Speedup':>8}"
    )
    for r in bench_rows:
        print(
            f"{r['N']:>4} {r['L']:>4} {r['tree_depth']:>5} {r['exact_match_rate_pct']:>7.2f} "
            f"{r['avg_visited_nodes']:>8.2f} {r['visit_ratio_pct']:>7.2f} "
            f"{r['avg_pruned_branches']:>7.2f} {r['brute_median_ms']:>9.4f} "
            f"{r['kdtree_median_ms']:>8.4f} {r['speedup_median']:>8.3f}"
        )
    print(f"\nDynamic update check: {dyn_report}")
    print(f"Benchmark CSV:    {BENCHMARK_CSV} ({len(bench_rows)} rows)")
    print(f"Sample query CSV: {SAMPLE_QUERY_CSV} ({len(sample_rows)} rows)")


if __name__ == "__main__":
    main()
