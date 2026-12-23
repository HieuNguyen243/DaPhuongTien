import csv
from pathlib import Path
from time import perf_counter

import numpy as np

from tv1 import codec
from tv1.audio_io import read_wav

from . import FEATURE_VERSION, extract_mfcc, mean_vector


def process_file(wav_path: Path, root: Path, mfcc_dir: Path, vector_dir: Path) -> dict:
    """Trích xuất, lưu .npy và kiểm tra khớp với tệp .dph (nếu có)."""
    label = wav_path.parent.name
    stem = wav_path.stem

    samples, info = read_wav(wav_path)
    start = perf_counter()
    mfcc = extract_mfcc(samples)
    vec = mean_vector(mfcc)
    elapsed_ms = (perf_counter() - start) * 1000

    mfcc_path = mfcc_dir / label / f"{stem}.npy"
    vec_path = vector_dir / label / f"{stem}.npy"
    mfcc_path.parent.mkdir(parents=True, exist_ok=True)
    vec_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(mfcc_path, mfcc)
    np.save(vec_path, vec)

    # Kiểm chứng liên hệ codec (TV1 -> TV2): cùng q từ .wav và .dph phải cho cùng MFCC.
    dph_path = root / "compressed" / label / f"{stem}.dph"
    codec_match = ""
    if dph_path.exists():
        restored = codec.decode(dph_path.read_bytes())
        codec_match = np.array_equal(mfcc, extract_mfcc(restored))

    return {
        "path": wav_path.relative_to(root).as_posix(),
        "label": label,
        "sample_count": info["sample_count"],
        "frame_count": int(mfcc.shape[0]),
        "feature_dim": int(mfcc.shape[1]),
        "feature_version": FEATURE_VERSION,
        "mfcc_path": mfcc_path.relative_to(root).as_posix(),
        "vector_path": vec_path.relative_to(root).as_posix(),
        "extract_ms": round(elapsed_ms, 3),
        "has_nan": bool(not np.isfinite(mfcc).all()),
        "mean_norm": round(float(np.linalg.norm(vec)), 5),
        "codec_exact_match": codec_match,
    }


def main():
    root = Path(__file__).resolve().parents[1]
    dataset_dir = root / "dataset"
    mfcc_dir = root / "features" / "mfcc"
    vector_dir = root / "features" / "vectors"
    results_dir = root / "results"
    results_dir.mkdir(exist_ok=True)

    wav_files = sorted(dataset_dir.glob("*/*.wav"))
    if not wav_files:
        raise ValueError("Không tìm thấy tệp WAV nào trong dataset/")

    rows = [process_file(path, root, mfcc_dir, vector_dir) for path in wav_files]
    out_csv = results_dir / "mfcc_manifest.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    checked = [r for r in rows if r["codec_exact_match"] != ""]
    matched = sum(1 for r in checked if r["codec_exact_match"] is True)
    avg_ms = sum(r["extract_ms"] for r in rows) / len(rows)
    nan_count = sum(1 for r in rows if r["has_nan"])
    print(f"Processed: {len(rows)} files")
    print(f"NaN/Inf files: {nan_count}")
    print(f"Codec exact match: {matched}/{len(checked)}")
    print(f"Avg extract time: {avg_ms:.3f} ms/clip")
    print(f"Manifest: {out_csv}")


if __name__ == "__main__":
    main()
