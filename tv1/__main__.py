import argparse
from pathlib import Path

from . import codec
from .audio_io import read_wav, wav_bytes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path, nargs="?")
    args = parser.parse_args()
    source = args.source
    ext = source.suffix.lower()
    if ext == ".wav":
        samples, info = read_wav(source)
        stats = {}
        data = codec.encode(samples, stats)
        if codec.decode(data) != samples:
            raise ValueError("Sai dữ liệu sau khi giải mã")
        print(info)
        print(stats)
        print("PCM:", len(samples) * 2, "bytes, DPH:", len(data), "bytes")
        target = args.output or source.with_suffix(".dph")
    elif ext == ".dph":
        samples = codec.decode(source.read_bytes())
        data = wav_bytes(samples)
        target = args.output or source.with_suffix(".decoded.wav")
    else:
        parser.error("Cần tệp .wav hoặc .dph")

    with target.open("xb") as out:
        out.write(data)
    print(target)


if __name__ == "__main__":
    main()
