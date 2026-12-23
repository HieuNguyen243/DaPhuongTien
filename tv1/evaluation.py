import csv
from pathlib import Path
from time import perf_counter

from . import codec
from .audio_io import read_wav, wav_bytes


def measure(samples):
    stats = {}
    start = perf_counter()
    data = codec.encode(samples, stats)
    middle = perf_counter()
    restored = codec.decode(data)
    end = perf_counter()
    if samples != restored:
        raise ValueError("PCM giải mã khác dữ liệu đầu vào")

    raw = len(samples) * 2
    size = len(data)
    wav = len(wav_bytes(samples))
    stats.update(samples=len(samples), raw_pcm_bytes=raw, mode0_bytes=16 + raw,
                 wav_bytes=wav, codec_bytes=size, ratio_mode0=round((16 + raw) / size, 5),
                 ratio_wav=round(wav / size, 5), saved_pct=round(100 * (1 - size / (16 + raw)), 3),
                 encode_ms=round((middle - start) * 1000, 3),
                 decode_ms=round((end - middle) * 1000, 3),
                 mae=0, max_error=0, match_pct=100)
    return stats


def main():
    root = Path(__file__).resolve().parents[1]
    rows = []
    for path in sorted((root / "dataset").glob("*/*.wav")):
        samples, info = read_wav(path)
        rows.append(dict(path=path.relative_to(root).as_posix(), **info, **measure(samples)))
    if not rows:
        raise ValueError("Không tìm thấy WAV")
    results = root / "results"
    results.mkdir(exist_ok=True)
    with (results / "compression.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print("Mode 1:", sum(r["mode"] for r in rows), "/", len(rows))
    print("Mode 0:", sum(r["mode"] == 0 for r in rows), "/", len(rows))


if __name__ == "__main__":
    main()
