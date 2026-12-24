import wave
from io import BytesIO
from pathlib import Path

from .codec import pcm
from .preprocess import RATE, normalize


def read_pcm(source, max_seconds=5):
    if isinstance(source, Path):
        source = str(source)
    with wave.open(source, "rb") as audio:
        channels, width, rate, count = audio.getparams()[:4]
        if width not in (1, 2, 3, 4) or not 1 <= channels <= 32 or not 1 <= rate <= 384000:
            raise ValueError("Thông số WAV không hợp lệ")
        if not count or count > max_seconds * rate:
            raise ValueError("WAV rỗng hoặc quá dài")
        raw = audio.readframes(count)
        if len(raw) != count * width * channels or audio.readframes(1):
            raise ValueError("Dữ liệu WAV thiếu mẫu hoặc khung không đầy đủ")

    if width == 1:
        samples = [x - 128 for x in raw]
    elif width == 2:
        samples = pcm.decode(raw)
    else:
        samples = [int.from_bytes(raw[i:i + width], "little", signed=True)
                   for i in range(0, len(raw), width)]

    return samples, channels, rate, width, count


def read_wav(source, max_seconds=5):
    samples, channels, rate, width, count = read_pcm(source, max_seconds)
    q = normalize(samples, channels, rate, width * 8)
    info = dict(original_sr=rate, channels=channels, bit_depth=width * 8,
                duration=count / rate, canonical_sr=RATE, sample_count=len(q),
                near_silent=max(map(abs, q)) <= 3)
    return q, info


def wav_bytes(samples):
    out = BytesIO()
    with wave.open(out, "wb") as audio:
        audio.setparams((1, 2, RATE, 0, "NONE", "NONE"))
        audio.writeframes(pcm.encode(samples))
    return out.getvalue()
