import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from tv1 import codec
from tv1.audio_io import read_wav

from . import FEATURE_VERSION, extract_mfcc, mean_vector


def load_pcm(source: Path):
    """Đọc tín hiệu PCM16 từ tệp .wav hoặc .dph (TV1)."""
    ext = source.suffix.lower()
    if ext == ".wav":
        samples, _ = read_wav(source)
        return samples
    if ext == ".dph":
        return codec.decode(source.read_bytes())
    raise ValueError("Chỉ hỗ trợ tệp .wav hoặc .dph")


def main():
    parser = argparse.ArgumentParser(description="Trích xuất đặc trưng MFCC (TV2)")
    parser.add_argument("source", type=Path, help="Đường dẫn tệp .wav hoặc .dph")
    parser.add_argument("--save", type=Path, help="Lưu ma trận MFCC ra tệp .npy")
    args = parser.parse_args()

    samples = load_pcm(args.source)
    start = perf_counter()
    mfcc = extract_mfcc(samples)
    vec = mean_vector(mfcc)
    elapsed_ms = (perf_counter() - start) * 1000

    print(f"File: {args.source}")
    print(f"Version: {FEATURE_VERSION}")
    print(f"Samples: {len(samples)}")
    print(f"MFCC shape: {mfcc.shape}, dtype: {mfcc.dtype}")
    print(f"Min/Max: {mfcc.min():.4f} / {mfcc.max():.4f}")
    print(f"Mean vector (13): {np.round(vec, 4)}")
    print(f"Time: {elapsed_ms:.3f} ms")

    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.save, mfcc)
        print(f"Saved: {args.save}")


if __name__ == "__main__":
    main()
