"""Tải 15 nhóm WAV từ Hugging Face bằng Python 3.12, không cần cài thêm thư viện."""
import csv
import hashlib
import io
import random
import re
import time
import wave
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1] / "dataset"
COUNT = 30
SOURCES = {
    "UrbanSound8K": ("1b8115722ecb83284854a1452b2d702c27ad5bcc",
                     "air_conditioner car_horn children_playing dog_bark drilling "
                     "engine_idling gun_shot jackhammer siren street_music"),
    "ESC50": ("18d8d1922ac8ad677de02e294b0c9f461ec41be1",
              "rain sea_waves chirping_birds footsteps helicopter"),
}


def fetch(url):
    for attempt in range(4):
        try:
            with urlopen(url, timeout=30) as response:
                return response.read()
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def candidates(base, labels):
    groups = defaultdict(set)
    # Hai tập train có nhiều dòng chung. Khử trùng theo đường dẫn.
    for fold in (1, 2):
        raw = fetch(base + f"csv_files/train_{fold}.csv")
        for row in csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))):
            label = row["classname"].replace(" ", "_")
            path = row["path"]
            if label in labels and re.fullmatch(r"audios/(?:fold\d+/)?[\w-]+\.wav", path):
                groups[label].add(path)
    return groups


def ordered(paths, source):
    items = sorted(paths)
    random.Random(42).shuffle(items)
    first, rest = {}, []
    for path in items:
        recording = Path(path).stem.split("-")[int(source == "ESC50")]
        if recording in first:
            rest.append(path)
        else:
            first[recording] = path
    return list(first.values()) + rest


def read_audio(job):
    url, dest = job
    try:
        data = dest.read_bytes() if dest.exists() else fetch(url)
        with wave.open(io.BytesIO(data)) as audio:
            n = audio.getnframes()
            pcm = audio.readframes(n)
            if not n or len(pcm) != n * audio.getnchannels() * audio.getsampwidth():
                raise ValueError("Incomplete WAV")
            return data, hashlib.sha256(pcm).hexdigest(), n / audio.getframerate()
    except (OSError, EOFError, ValueError, wave.Error) as exc:
        print("Skip", dest.name, exc, flush=True)
        return None


def main():
    ROOT.mkdir(exist_ok=True)
    seen, rows = set(), []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for source, (revision, names) in SOURCES.items():
            base = f"https://huggingface.co/datasets/MahiA/{source}/resolve/{revision}/"
            groups = candidates(base, names.split())
            for label in names.split():
                folder = ROOT / label
                folder.mkdir(exist_ok=True)
                paths = ordered(groups[label], source)
                paths.sort(key=lambda p: not (folder / Path(p).name).exists())
                needed = COUNT
                while needed and paths:
                    batch, paths = paths[:needed], paths[needed:]
                    jobs = [(base + p, folder / Path(p).name) for p in batch]
                    for (url, dest), result in zip(jobs, pool.map(read_audio, jobs)):
                        if not result or result[1] in seen:
                            continue
                        data, digest, seconds = result
                        if not dest.exists():
                            with dest.open("xb") as out:
                                out.write(data)
                        seen.add(digest)
                        rows.append((label, dest.relative_to(ROOT).as_posix(), source,
                                     url, round(seconds, 6), digest))
                        needed -= 1
                print(label, COUNT - needed, len(rows), flush=True)
                if needed or len(list(folder.glob("*.wav"))) != COUNT:
                    raise RuntimeError(f"Check WAV count in {folder}")
    with (ROOT / "metadata.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(["label", "path", "source", "url", "seconds", "pcm_sha256"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
