from array import array


def encode(samples):
    if not len(samples):
        raise ValueError("PCM rỗng")
    first = previous = int(samples[0])
    diffs = array("i")
    for sample in samples[1:]:
        current = int(sample)
        diffs.append(current - previous)
        previous = current
    return first, diffs


def decode(first, diffs):
    if not -32768 <= first <= 32767:
        raise ValueError("Mẫu đầu ngoài miền PCM16")
    samples = array("h", [first])
    current = int(first)
    for diff in diffs:
        current += diff
        if not -32768 <= current <= 32767:
            raise ValueError("Mẫu ngoài miền PCM16")
        samples.append(current)
    return samples
