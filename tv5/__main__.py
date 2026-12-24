"""CLI tìm kiếm TV5."""

import argparse
import csv
from pathlib import Path

import numpy as np

from tv1 import codec
from tv1.audio_io import read_wav
from tv2 import extract_mfcc, mean_vector
from tv4 import AudioVectorIndex
from .search import SimilaritySearch, fit_mfcc_scaler


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "results" / "mfcc_manifest.csv"


def _positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"must be a positive integer, got {value!r}") from exc
    if parsed < 1:
        raise argparse.ArgumentTypeError(f"must be a positive integer, got {value!r}")
    return parsed


def load_query(path: Path) -> tuple[np.ndarray, np.ndarray]:
    suffix = path.suffix.lower()
    if suffix == ".npy":
        arr = np.load(path, allow_pickle=False)
        if arr.ndim == 1:
            arr = arr.astype(np.float32)
            mfcc = arr[None, :]
        elif arr.ndim == 2:
            mfcc = arr.astype(np.float32)
        else:
            raise ValueError("Tệp .npy truy vấn phải là vector (13,) hoặc MFCC (T,13)")
        vector = mean_vector(mfcc)
        return mfcc, vector
    if suffix == ".wav":
        samples, _ = read_wav(path)
    elif suffix == ".dph":
        samples = codec.decode(path.read_bytes())
    else:
        raise ValueError("Query chỉ hỗ trợ .wav, .dph hoặc .npy")
    mfcc = extract_mfcc(samples)
    return mfcc, mean_vector(mfcc)


def main() -> None:
    parser = argparse.ArgumentParser(description="Tìm kiếm âm thanh tương tự TV5")
    parser.add_argument("query", type=Path, help="Tệp .wav, .dph hoặc .npy truy vấn")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--k", type=_positive_int, default=10)
    parser.add_argument("--l", type=_positive_int, default=100)
    parser.add_argument("--method", choices=("full_dtw", "brute_force", "kdtree"), default="kdtree")
    parser.add_argument("--exclude-query-id", action="store_true")
    args = parser.parse_args()

    if args.l < args.k:
        parser.error(f"--l must be greater than or equal to --k (got --l {args.l}, --k {args.k})")

    mfcc, raw_vector = load_query(args.query)
    mfcc_paths: dict[str, Path] = {}
    query_path_ids: dict[Path, str] = {}
    with args.manifest.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            audio_id = row["path"].removeprefix("dataset/").removesuffix(".wav")
            mfcc_paths[audio_id] = ROOT / row["mfcc_path"]
            query_path_ids[(ROOT / row["path"]).resolve()] = audio_id
            query_path_ids[(ROOT / row["mfcc_path"]).resolve()] = audio_id
            query_path_ids[(ROOT / "compressed" / Path(audio_id).with_suffix(".dph")).resolve()] = audio_id

    exclude_ids = None
    if args.exclude_query_id:
        query_id = query_path_ids.get(args.query.resolve())
        if query_id is None:
            raise ValueError(
                "--exclude-query-id chỉ dùng được khi query khớp tệp WAV, DPH hoặc MFCC trong manifest"
            )
        exclude_ids = (query_id,)

    index = AudioVectorIndex.from_mfcc_manifest(
        args.manifest,
        exclude_ids=exclude_ids,
        build=True,
    )
    if index.size == 0:
        print("Gallery rỗng; không có kết quả tìm kiếm.")
        return

    mfcc_cache: dict[str, np.ndarray] = {}

    def mfcc_loader(audio_id: str) -> np.ndarray:
        if audio_id not in mfcc_paths:
            raise KeyError(f"Không tìm thấy MFCC trong manifest cho {audio_id}")
        if audio_id not in mfcc_cache:
            mfcc_cache[audio_id] = np.load(mfcc_paths[audio_id], allow_pickle=False)
        return mfcc_cache[audio_id]

    gallery_matrices = [mfcc_loader(audio_id) for audio_id in index.audio_ids]
    mfcc_mean, mfcc_std = fit_mfcc_scaler(gallery_matrices, expected_dim=index.dim)
    engine = SimilaritySearch(index, mfcc_loader, mfcc_mean, mfcc_std)
    response = engine.search(
        mfcc,
        raw_vector,
        top_k=args.k,
        top_l=args.l,
        method=args.method,
    )
    print(f"Method: {response.stats.method}")
    print(f"Gallery: {response.stats.gallery_size}; candidates: {response.stats.candidate_count}")
    for item in response.candidates:
        print(f"#{item.rank:<2d} {item.audio_id:<40s} DTW={item.distance:.6f}")
    print(
        f"DTW calls={response.stats.dtw_calls}, "
        f"candidate_ms={response.stats.candidate_ms:.3f}, "
        f"DTW_ms={response.stats.dtw_ms:.3f}, total_ms={response.stats.total_ms:.3f}"
    )


if __name__ == "__main__":
    main()
