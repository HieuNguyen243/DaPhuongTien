"""Đánh giá truy xuất TV5 trên dữ liệu UrbanSound8K/ESC-50 đã trích xuất."""

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from tv4 import AudioVectorIndex
from tv4.evaluation import build_leak_free_split
from .search import (
    SimilaritySearch,
    candidate_coverage_at_k,
    hit_rate_at_k,
    original_rank,
    fit_mfcc_scaler,
    precision_at_k,
    recall_at_k,
    top_k_overlap,
)


ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "results" / "mfcc_manifest.csv"
RESULTS_DIR = ROOT / "results"
BENCHMARK_CSV = RESULTS_DIR / "tv5_search_benchmark.csv"
SAMPLE_CSV = RESULTS_DIR / "tv5_search_sample.csv"


def _stratified_ids(
    ids: list[str],
    labels: dict[str, str],
    limit: int,
    seed: int,
) -> list[str]:
    """Chọn tập con lồng nhau theo nhãn, seed cố định, không thay đổi thứ tự dữ liệu."""
    if limit >= len(ids):
        return sorted(ids)
    by_label: dict[str, list[str]] = defaultdict(list)
    for audio_id in ids:
        by_label[labels[audio_id]].append(audio_id)
    rng = random.Random(seed)
    for items in by_label.values():
        items.sort()
        rng.shuffle(items)
    ordered: list[str] = []
    label_names = sorted(by_label)
    while len(ordered) < limit:
        progressed = False
        for label in label_names:
            if by_label[label]:
                ordered.append(by_label[label].pop())
                progressed = True
                if len(ordered) == limit:
                    break
        if not progressed:
            break
    return sorted(ordered)


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        raise ValueError("Không thể tính percentile trên danh sách rỗng")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * percentile / 100.0
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def run_evaluation(
    k_values: tuple[int, ...] = (5, 10),
    l_values: tuple[int, ...] = (20, 50, 100, 200),
    gallery_limit: int = 200,
    query_limit: int = 20,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if gallery_limit < 1 or query_limit < 1:
        raise ValueError("gallery_limit và query_limit phải là số nguyên dương")
    if not k_values or any(k < 1 for k in k_values):
        raise ValueError("k_values phải chứa số nguyên dương")
    if not l_values or any(l < max(k_values) for l in l_values):
        raise ValueError("Mọi L phải lớn hơn hoặc bằng max(K)")

    gallery_ids, query_ids, _moved, labels = build_leak_free_split()
    gallery_ids = _stratified_ids(gallery_ids, labels, gallery_limit, seed)
    query_ids = _stratified_ids(query_ids, labels, query_limit, seed)
    if any(k > len(gallery_ids) for k in k_values):
        raise ValueError("K không được lớn hơn số lượng gallery thực tế")
    if not any(l <= len(gallery_ids) for l in l_values):
        raise ValueError("Không có giá trị L nào phù hợp với gallery thực tế")
    index = AudioVectorIndex.from_mfcc_manifest(
        MANIFEST_PATH,
        include_ids=gallery_ids,
        build=True,
    )

    def mfcc_loader(audio_id: str) -> np.ndarray:
        row = mfcc_rows_by_id[audio_id]
        return np.load(ROOT / row["mfcc_path"], allow_pickle=False)

    with MANIFEST_PATH.open("r", encoding="utf-8", newline="") as handle:
        mfcc_rows = list(csv.DictReader(handle))
    mfcc_rows_by_id = {
        row["path"].removeprefix("dataset/").removesuffix(".wav"): row
        for row in mfcc_rows
    }
    mfcc_cache: dict[str, np.ndarray] = {}

    def cached_mfcc_loader(audio_id: str) -> np.ndarray:
        if audio_id not in mfcc_cache:
            mfcc_cache[audio_id] = mfcc_loader(audio_id)
        return mfcc_cache[audio_id]

    gallery_mfcc = [cached_mfcc_loader(audio_id) for audio_id in gallery_ids]
    mfcc_mean, mfcc_std = fit_mfcc_scaler(gallery_mfcc, expected_dim=index.dim)
    engine = SimilaritySearch(index, cached_mfcc_loader, mfcc_mean, mfcc_std)
    query_records: list[tuple[str, np.ndarray, np.ndarray]] = []
    for query_id in query_ids:
        rec = index.get_record(query_id) if query_id in index else None
        if rec is not None:
            continue
        mfcc = cached_mfcc_loader(query_id)
        vector = mfcc.mean(axis=0, dtype=np.float64).astype(np.float32)
        query_records.append((query_id, mfcc, vector))

    benchmark: list[dict[str, Any]] = []
    sample: list[dict[str, Any]] = []

    print(
        f"[TV5] gallery={len(gallery_ids)}, query={len(query_records)}, "
        f"L={l_values}, seed={seed}",
        flush=True,
    )
    print(
        "[TV5] Full-DTW baseline will run once: "
        f"{len(query_records) * len(gallery_ids)} DTW calls "
        f"({len(query_records)} queries x {len(gallery_ids)} gallery)",
        flush=True,
    )

    full_results: dict[str, Any] = {}
    full_times: list[float] = []
    for query_pos, (query_id, q_mfcc, q_vector) in enumerate(query_records, start=1):
        print(
            f"[TV5] Full-DTW query {query_pos}/{len(query_records)}: {query_id}",
            flush=True,
        )
        full = engine.search(
            q_mfcc,
            q_vector,
            top_k=max(k_values),
            top_l=len(gallery_ids),
            method="full_dtw",
        )
        full_results[query_id] = full
        full_times.append(full.stats.total_ms)

    for top_l in l_values:
        if top_l > len(gallery_ids):
            continue
        sums = {
            method: {
                k: {"p": 0.0, "r": 0.0, "h": 0.0}
                for k in k_values
            }
            for method in ("full", "brute", "kdtree")
        }
        coverage_sums = {k: 0.0 for k in k_values}
        overlap_sums = {k: 0.0 for k in k_values}
        brute_times: list[float] = []
        kdtree_times: list[float] = []

        print(
            f"[TV5] Indexed rerank L={top_l} ({len(query_records)} queries)",
            flush=True,
        )
        for query_pos, (query_id, q_mfcc, q_vector) in enumerate(query_records, start=1):
            if query_pos == 1 or query_pos % 5 == 0 or query_pos == len(query_records):
                print(
                    f"[TV5] Indexed rerank L={top_l} query {query_pos}/{len(query_records)}",
                    flush=True,
                )
            brute = engine.search(q_mfcc, q_vector, top_k=max(k_values), top_l=top_l, method="brute_force")
            kd = engine.search(q_mfcc, q_vector, top_k=max(k_values), top_l=top_l, method="kdtree")

            full = full_results[query_id]
            full_ids = [r.audio_id for r in full.candidates]
            brute_ids = [r.audio_id for r in brute.candidates]
            kd_ids = [r.audio_id for r in kd.candidates]
            brute_candidates = set(brute.candidate_ids)
            kd_candidates = set(kd.candidate_ids)
            if brute_candidates != kd_candidates:
                raise AssertionError(
                    f"Brute-force và k-d không thống nhất Top-L ứng viên cho {query_id}, L={top_l}"
                )
            if brute_ids != kd_ids:
                raise AssertionError(
                    f"Brute-force và k-d không thống nhất xếp hạng DTW cho {query_id}, L={top_l}"
                )
            relevant = {audio_id for audio_id in gallery_ids if labels[audio_id] == labels[query_id]}

            brute_times.append(brute.stats.total_ms)
            kdtree_times.append(kd.stats.total_ms)

            for k in k_values:
                for method, result_ids in (
                    ("full", full_ids),
                    ("brute", brute_ids),
                    ("kdtree", kd_ids),
                ):
                    sums[method][k]["p"] += precision_at_k(result_ids, relevant, k)
                    sums[method][k]["r"] += recall_at_k(result_ids, relevant, k)
                    sums[method][k]["h"] += hit_rate_at_k(result_ids, relevant, k)
                coverage_sums[k] += candidate_coverage_at_k(full_ids, kd_candidates, k)
                overlap_sums[k] += top_k_overlap(kd_ids, full_ids, k)

            sample.append(
                {
                    "query_id": query_id,
                    "query_label": labels[query_id],
                    "L": top_l,
                    "full_dtw_top5": "|".join(full_ids[:5]),
                    "brute_top5": "|".join(brute_ids[:5]),
                    "kdtree_top5": "|".join(kd_ids[:5]),
                    "kd_dtw_calls": kd.stats.dtw_calls,
                    "candidate_count": kd.stats.candidate_count,
                    "kd_visited_nodes": kd.stats.vector_nodes_visited,
                    "kd_pruned_branches": kd.stats.vector_nodes_pruned,
                    "candidate_coverage_at_k": round(
                        candidate_coverage_at_k(full_ids, kd_candidates, max(k_values)),
                        6,
                    ),
                    "top_k_overlap_full": round(
                        top_k_overlap(kd_ids, full_ids, max(k_values)),
                        6,
                    ),
                    "full_query_ms": round(full.stats.total_ms, 4),
                    "brute_query_ms": round(brute.stats.total_ms, 4),
                    "kdtree_query_ms": round(kd.stats.total_ms, 4),
                    "original_rank_full": original_rank(full_ids, query_id),
                }
            )

        count = len(query_records)
        if count == 0:
            continue
        for k in k_values:
            benchmark.append(
                {
                    "N": len(gallery_ids),
                    "L": top_l,
                    "K": k,
                    "gallery_size_actual": len(gallery_ids),
                    "query_size_actual": count,
                    "num_queries": count,
                    "full_dtw_calls_per_query": len(gallery_ids),
                    "full_dtw_calls_total": len(gallery_ids) * count,
                    "brute_dtw_calls_per_query": top_l,
                    "brute_dtw_calls_total": top_l * count,
                    "kdtree_dtw_calls_per_query": top_l,
                    "kdtree_dtw_calls_total": top_l * count,
                    "full_precision_at_k": round(sums["full"][k]["p"] / count, 6),
                    "full_recall_at_k": round(sums["full"][k]["r"] / count, 6),
                    "full_hit_rate_at_k": round(sums["full"][k]["h"] / count, 6),
                    "brute_precision_at_k": round(sums["brute"][k]["p"] / count, 6),
                    "brute_recall_at_k": round(sums["brute"][k]["r"] / count, 6),
                    "brute_hit_rate_at_k": round(sums["brute"][k]["h"] / count, 6),
                    "kdtree_precision_at_k": round(sums["kdtree"][k]["p"] / count, 6),
                    "kdtree_recall_at_k": round(sums["kdtree"][k]["r"] / count, 6),
                    "kdtree_hit_rate_at_k": round(sums["kdtree"][k]["h"] / count, 6),
                    "candidate_coverage_at_k": round(coverage_sums[k] / count, 6),
                    "top_k_overlap_full": round(overlap_sums[k] / count, 6),
                    "full_dtw_median_ms": round(float(np.median(full_times)), 4),
                    "full_dtw_p95_ms": round(_percentile(full_times, 95.0), 4),
                    "brute_median_ms": round(float(np.median(brute_times)), 4),
                    "brute_p95_ms": round(_percentile(brute_times, 95.0), 4),
                    "kdtree_median_ms": round(float(np.median(kdtree_times)), 4),
                    "kdtree_p95_ms": round(_percentile(kdtree_times, 95.0), 4),
                    "full_over_brute_speedup": round(
                        float(np.median(full_times)) / float(np.median(brute_times)),
                        4,
                    ),
                    "full_over_kdtree_speedup": round(
                        float(np.median(full_times)) / float(np.median(kdtree_times)),
                        4,
                    ),
                }
            )

    RESULTS_DIR.mkdir(exist_ok=True)
    if benchmark:
        with BENCHMARK_CSV.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(benchmark[0].keys()))
            writer.writeheader()
            writer.writerows(benchmark)
    if sample:
        with SAMPLE_CSV.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(sample[0].keys()))
            writer.writeheader()
            writer.writerows(sample)
    return benchmark, sample


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate TV5 retrieval on a reproducible subset")
    parser.add_argument("--gallery-limit", type=int, default=200, help="Gallery file count (default 200)")
    parser.add_argument("--query-limit", type=int, default=10, help="Independent query count (default 10)")
    parser.add_argument("--l-values", type=str, default="20,50", help="Comma-separated L values")
    parser.add_argument("--k-values", type=str, default="5,10", help="Comma-separated K values")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.gallery_limit < 1 or args.gallery_limit > 500:
        parser.error("--gallery-limit phải trong khoảng 1 đến 500")
    if args.query_limit < 1:
        parser.error("--query-limit phải là số nguyên dương")

    k_values = tuple(int(v.strip()) for v in args.k_values.split(",") if v.strip())
    l_values = tuple(int(v.strip()) for v in args.l_values.split(",") if v.strip())
    if not k_values or any(k < 1 for k in k_values):
        parser.error("--k-values không hợp lệ")
    if not l_values or any(l < 1 for l in l_values):
        parser.error("--l-values không hợp lệ")

    benchmark, sample = run_evaluation(
        k_values=k_values,
        l_values=l_values,
        gallery_limit=args.gallery_limit,
        query_limit=args.query_limit,
        seed=args.seed,
    )
    print(f"TV5 benchmark: {BENCHMARK_CSV} ({len(benchmark)} rows)")
    print(f"TV5 sample:     {SAMPLE_CSV} ({len(sample)} rows)")


if __name__ == "__main__":
    main()
