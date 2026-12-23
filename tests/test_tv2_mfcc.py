from pathlib import Path

import numpy as np
import pytest

from tv1 import codec
from tv1.audio_io import read_wav
from tv2 import extract_mfcc, fit_scaler, mean_vector, transform_scaler
from tv2.config import SAMPLE_RATE

ROOT = Path(__file__).resolve().parents[1]


def make_sine(freq: float, seconds: float = 0.5) -> np.ndarray:
    t = np.arange(int(SAMPLE_RATE * seconds), dtype=np.float32) / SAMPLE_RATE
    return (0.5 * np.sin(2 * np.pi * freq * t) * 32767).astype(np.int16)


def test_real_wav_shape_and_dtype():
    sample_wav = next((ROOT / "dataset").glob("*/*.wav"))
    samples, _ = read_wav(sample_wav)
    mfcc = extract_mfcc(samples)
    vec = mean_vector(mfcc)

    assert mfcc.ndim == 2
    assert mfcc.shape[0] >= 1
    assert mfcc.shape[1] == 13
    assert mfcc.dtype == np.float32
    assert np.isfinite(mfcc).all()
    assert vec.shape == (13,)
    assert vec.dtype == np.float32


def test_silence_has_no_nan_or_inf():
    silence = np.zeros(SAMPLE_RATE, dtype=np.int16)
    mfcc = extract_mfcc(silence)
    assert mfcc.shape[1] == 13
    assert np.isfinite(mfcc).all()


def test_different_sine_frequencies_differ():
    m1 = mean_vector(extract_mfcc(make_sine(440)))
    m2 = mean_vector(extract_mfcc(make_sine(1000)))
    assert not np.allclose(m1, m2)


def test_short_and_long_lengths():
    short_mfcc = extract_mfcc(np.zeros(100, dtype=np.int16))
    one_frame = extract_mfcc(np.zeros(400, dtype=np.int16))
    long_mfcc = extract_mfcc(make_sine(440, seconds=2.0))

    assert short_mfcc.shape == (1, 13)
    assert one_frame.shape == (1, 13)
    assert long_mfcc.shape[0] > one_frame.shape[0]


def test_deterministic_output():
    sig = make_sine(500, seconds=0.3)
    assert np.array_equal(extract_mfcc(sig), extract_mfcc(sig))


def test_matches_tv1_codec_roundtrip():
    sample_wav = next((ROOT / "dataset").glob("*/*.wav"))
    q, _ = read_wav(sample_wav)
    restored = codec.decode(codec.encode(q))
    assert np.array_equal(extract_mfcc(q), extract_mfcc(restored))


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        extract_mfcc(np.array([], dtype=np.int16))
    with pytest.raises(ValueError):
        extract_mfcc(np.array([0.0, np.nan, 0.1], dtype=np.float32))
    with pytest.raises(ValueError):
        extract_mfcc(np.array([0.0, np.inf, 0.1], dtype=np.float32))


def test_zscore_scaler_zero_mean_unit_std():
    m1 = extract_mfcc(make_sine(300, seconds=0.5))
    m2 = extract_mfcc(make_sine(900, seconds=0.5))
    mean, std = fit_scaler([m1, m2])
    scaled = transform_scaler(np.vstack([m1, m2]), mean, std)

    assert np.allclose(scaled.mean(axis=0), 0.0, atol=1e-4)
    assert np.allclose(scaled.std(axis=0), 1.0, atol=1e-3)
