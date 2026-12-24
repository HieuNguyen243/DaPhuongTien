"""Giao diện dòng lệnh (CLI) cho module lập chỉ mục cây k-d (TV4)."""

import argparse
from pathlib import Path

import numpy as np

from .index import AudioVectorIndex
from .kdtree import KDTree, brute_force_search
from .vector import mfcc_to_mean_vector

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "results" / "mfcc_manifest.csv"


def _cmd_demo_2d(_args: argparse.Namespace) -> None:
    """Chạy ví dụ 2D tính tay (có minh họa cắt nhánh qua mặt phẳng x = 5)."""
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
    coords = np.asarray([p[1] for p in points], dtype=np.float32)
    tree = KDTree.build(coords, ids, dim=2)
    query = np.asarray([2.5, 2.5], dtype=np.float32)

    print("=== VÍ DỤ 2D CÂY K-D ===")
    print(f"Tổng số nút: {tree.size}, độ sâu: {tree.depth}")
    print(tree.to_ascii(max_depth=5))
    print(f"\nĐiểm truy vấn q = ({query[0]:.1f}, {query[1]:.1f})")

    for top_l in (2, 3):
        kd_res = tree.query(query, top_l=top_l)
        bf_res = brute_force_search(query, points, top_l=top_l, dim=2)
        exact = [c.audio_id for c in kd_res.candidates] == [c.audio_id for c in bf_res.candidates]
        max_diff = max(
            abs(a.distance - b.distance)
            for a, b in zip(kd_res.candidates, bf_res.candidates, strict=True)
        )
        print(f"\n--- Top-L = {top_l} ---")
        for cand in kd_res.candidates:
            print(f"  #{cand.rank} {cand.audio_id}  dist={cand.distance:.6f}")
        print(
            f"C (k-d): duyệt {kd_res.stats.visited_nodes}/{kd_res.stats.total_nodes} nút "
            f"({kd_res.stats.visit_ratio * 100:.1f}%), cắt {kd_res.stats.pruned_branches} nhánh"
        )
        print(
            f"B (brute): duyệt {bf_res.stats.visited_nodes}/{bf_res.stats.total_nodes} nút | "
            f"Khớp B vs C: {exact} (max_diff={max_diff:.2e})"
        )


def _load_query_vector(target: str, manifest: Path) -> tuple[np.ndarray, str]:
    """Tải vector truy vấn từ audio_id trong manifest hoặc từ tệp .npy."""
    candidate_path = Path(target)
    if candidate_path.exists() and candidate_path.suffix.lower() == ".npy":
        arr = np.load(candidate_path, allow_pickle=False)
        if arr.ndim == 2:
            return mfcc_to_mean_vector(arr), f"MFCC {arr.shape} -> mean(13)"
        return arr.astype(np.float32), f"vector .npy {arr.shape}"

    full_idx = AudioVectorIndex.from_mfcc_manifest(manifest, build=False)
    if target not in full_idx:
        raise ValueError(
            f"Không tìm thấy audio_id {target!r} trong {manifest} và cũng không phải tệp .npy hợp lệ"
        )
    rec = full_idx.get_record(target)
    return rec.raw_vector, f"manifest ({rec.metadata.get('label', '?')})"


def _cmd_query(args: argparse.Namespace) -> None:
    """Truy vấn Top-L trên chỉ mục 13 chiều xây từ manifest TV2."""
    exclude = {args.target} if args.exclude_self else None
    index = AudioVectorIndex.from_mfcc_manifest(args.manifest, exclude_ids=exclude, build=True)
    q_raw, source_desc = _load_query_vector(args.target, args.manifest)
    q_norm = index.scaler.transform(q_raw) if index.scaler is not None else q_raw

    kd_res = index.query(q_raw, top_l=args.top_l, method="kdtree")
    meta = index.get_index_meta()

    print("=== TRUY VẤN CÂY K-D 13 CHIỀU (TV4) ===")
    print(f"Target: {args.target} [{source_desc}]")
    print(
        f"Index: version={meta['index_version']}, revision={meta['gallery_revision']}, "
        f"N={meta['vector_count']}, depth={meta['tree_depth']}, build_ms={meta['build_ms']:.3f}"
    )
    print(f"Query raw (13):  {np.round(q_raw, 4).tolist()}")
    print(f"Query norm (13): {np.round(q_norm, 4).tolist()}")
    print(f"\nTop-{args.top_l} ứng viên gần nhất theo Euclid chuẩn hóa:")
    for cand in kd_res.candidates:
        label = index.get_metadata(cand.audio_id).get("label", "?")
        print(f"  #{cand.rank:<2d} {cand.audio_id:<36s} {label:<18s} dist={cand.distance:.6f}")

    st = kd_res.stats
    print(
        f"\nK-d stats: visited={st.visited_nodes}/{st.total_nodes} "
        f"({st.visit_ratio * 100:.1f}%), pruned={st.pruned_branches}, "
        f"time={st.query_ms:.3f} ms"
    )

    if args.compare_brute:
        bf_res = index.query(q_raw, top_l=args.top_l, method="brute_force")
        exact_ids = [c.audio_id for c in kd_res.candidates] == [c.audio_id for c in bf_res.candidates]
        max_diff = max(
            (abs(a.distance - b.distance) for a, b in zip(kd_res.candidates, bf_res.candidates, strict=True)),
            default=0.0,
        )
        print(
            f"Brute stats: visited={bf_res.stats.visited_nodes}/{bf_res.stats.total_nodes}, "
            f"time={bf_res.stats.query_ms:.3f} ms"
        )
        print(f"Khớp B vs C: {exact_ids} (max_abs_diff={max_diff:.2e})")
        if not exact_ids or max_diff > 1e-12:
            raise AssertionError("Phát hiện sai lệch giữa cây k-d và brute-force!")


def _cmd_build(args: argparse.Namespace) -> None:
    """Xây chỉ mục từ manifest TV2, in thống kê và tùy chọn lưu snapshot."""
    index = AudioVectorIndex.from_mfcc_manifest(args.manifest, build=True)
    meta = index.get_index_meta()
    print("=== XÂY DỰNG CHỈ MỤC TV4 ===")
    for key, val in meta.items():
        print(f"  {key}: {val}")
    if index.scaler is not None:
        print(f"  scaler_mean: {np.round(index.scaler.mean, 4).tolist()}")
        print(f"  scaler_std:  {np.round(index.scaler.std, 4).tolist()}")
    if args.output is not None:
        paths = index.save_snapshot(args.output)
        print(f"Snapshot JSON: {paths['snapshot']}")
        print(f"Vectors NPZ:   {paths['vectors']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="CLI lập chỉ mục cây k-d (TV4)")
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo-2d", help="Chạy ví dụ cây k-d 2D tính tay")
    p_demo.set_defaults(func=_cmd_demo_2d)

    p_query = sub.add_parser("query", help="Truy vấn Top-L trên chỉ mục 13 chiều")
    p_query.add_argument("target", help="audio_id trong manifest hoặc đường dẫn tệp .npy")
    p_query.add_argument("--top-l", type=int, default=10, help="Số ứng viên L cần lấy")
    p_query.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST, help="Đường dẫn mfcc_manifest.csv")
    p_query.add_argument("--exclude-self", action="store_true", help="Loại bỏ chính audio_id truy vấn khỏi gallery")
    p_query.add_argument("--compare-brute", action="store_true", help="Đối chiếu 100% với phương án B (brute-force)")
    p_query.set_defaults(func=_cmd_query)

    p_build = sub.add_parser("build", help="Xây chỉ mục từ manifest TV2")
    p_build.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST, help="Đường dẫn mfcc_manifest.csv")
    p_build.add_argument("--output", type=Path, default=None, help="Thư mục lưu snapshot (không dùng pickle)")
    p_build.set_defaults(func=_cmd_build)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
