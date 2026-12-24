import base64

import numpy as np
from python_speech_features import sigproc, get_filterbanks
from tv1.audio_io import read_pcm
from tv2 import extract_mfcc
from tv2.config import DEFAULT_CONFIG as cfg
from tv2.mfcc import to_float_signal


def envelope(x):
    edges = np.linspace(0, len(x), min(1200, len(x)) + 1, dtype=int)[:-1]
    low = np.minimum.reduceat(x, edges)
    high = np.maximum.reduceat(x, edges)
    return np.column_stack((low, high)).round(6).tolist()


def original(source):
    samples, channels, rate, width, count = read_pcm(source)
    x = np.asarray(samples).reshape(count, channels) / (1 << (width * 8 - 1))
    return dict(rate=rate, channels=channels, bits=width*8, count=count,
                waves=[envelope(channel) for channel in x.T[:2]])


def decibels(values):
    peak = float(values.max())
    if not peak:
        return np.full(values.shape, -80, dtype=np.int8)
    db = 10 * np.log10(np.maximum(values / peak, 1e-8))
    return np.rint(db).astype(np.int8)


def analyze(samples, source=None):
    signal = to_float_signal(samples)
    length = round(cfg.sample_rate * cfg.win_len)
    step = round(cfg.sample_rate * cfg.win_step)
    window = np.hamming(length)
    frames = sigproc.framesig(signal, length, step)
    power = sigproc.powspec(frames * window, cfg.n_fft)
    filters = get_filterbanks(cfg.n_filt, cfg.n_fft, cfg.sample_rate, cfg.low_freq, cfg.high_freq)
    mel = power @ filters.T
    mfcc = extract_mfcc(samples)
    return dict(source=source, wave=envelope(signal.astype(float)), rate=cfg.sample_rate,
                step=step, length=length, fft=cfg.n_fft, window=window.round(8).tolist(),
                spectrum=base64.b64encode(decibels(power).tobytes()).decode(),
                mel=decibels(mel).tolist(), mfcc=mfcc.tolist())
