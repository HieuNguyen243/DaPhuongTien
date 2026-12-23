import math
import operator
from array import array
from functools import lru_cache

RATE = 16000


@lru_cache(maxsize=1024)
def filter_weights(rate, phase):
    cutoff = min(1, RATE / rate) * 0.94
    radius = math.ceil(12 / cutoff)
    weights = []
    for i in range(1 - radius, radius + 1):
        x = i - phase / RATE
        a = math.pi * cutoff * x
        sinc = math.sin(a) / a if a else 1
        window = (1 + math.cos(math.pi * x / radius)) / 2
        weights.append(sinc * window)
    total = sum(weights)
    return [w / total for w in weights]


def resample(samples, rate):
    if rate == RATE:
        return samples

    radius = len(filter_weights(rate, 0)) // 2
    data = [samples[0]] * (radius - 1) + samples + [samples[-1]] * radius
    result = []
    for pos in range(0, len(samples) * RATE, rate):
        index, phase = divmod(pos, RATE)
        weights = filter_weights(rate, phase)
        value = sum(map(operator.mul, data[index:index + len(weights)], weights))
        result.append(value)
    return result


def normalize(samples, channels, rate, bits):
    scale = channels * (1 << (bits - 1))
    if channels == 1:
        mono = [x / scale for x in samples]
    elif channels == 2:
        mono = [(a + b) / scale for a, b in zip(samples[::2], samples[1::2])]
    else:
        mono = [sum(samples[i:i + channels]) / scale for i in range(0, len(samples), channels)]

    pcm = array("h")
    for x in resample(mono, rate):
        pcm.append(max(-32768, min(32767, round(x * 32768))))
    return pcm
