from struct import Struct

from . import dpcm, huffman, pcm

HEADER = Struct("<4sBBIBBI")
FIRST = Struct("<hI")
ENTRY = Struct("<iI")
BITS = Struct("<I")


def encode(samples, stats=None, max_samples=80000):
    n = len(samples)
    if not 1 <= n <= max_samples:
        raise ValueError("Số mẫu không hợp lệ")
    raw = pcm.encode(samples)
    first, diffs = dpcm.encode(samples)
    freq, count, payload = huffman.encode(diffs)
    size = HEADER.size + FIRST.size + ENTRY.size * len(freq) + BITS.size + len(payload)
    mode = int(n > 1 and size < HEADER.size + len(raw))
    if stats is not None:
        stats.update(mode=mode, symbols=len(freq), table_bytes=8 * len(freq),
                     bit_count=count, compressed_bytes=size if n > 1 else None)

    header = HEADER.pack(b"DPH1", 1, mode, 16000, 1, 16, n)
    if mode == 0:
        return header + raw
    body = bytearray(FIRST.pack(first, len(freq)))
    for x in sorted(freq):
        body.extend(ENTRY.pack(x, freq[x]))
    body.extend(BITS.pack(count))
    return header + body + payload


def decode(data, max_samples=80000):
    if len(data) < HEADER.size:
        raise ValueError("Thiếu header DPH")
    magic, version, mode, rate, channels, bits, n = HEADER.unpack_from(data)
    if (magic, version, rate, channels, bits) != (b"DPH1", 1, 16000, 1, 16):
        raise ValueError("Sai định dạng DPH1")
    if mode not in (0, 1) or not 1 <= n <= max_samples:
        raise ValueError("Chế độ hoặc số mẫu không hợp lệ")

    pos = HEADER.size
    if mode == 0:
        if len(data) != pos + n * 2:
            raise ValueError("Sai kích thước PCM")
        return pcm.decode(data[pos:])

    if len(data) < pos + FIRST.size:
        raise ValueError("Thiếu thông tin DPCM")
    first, m = FIRST.unpack_from(data, pos)
    pos += FIRST.size
    if not 1 <= m < n or len(data) < pos + m * ENTRY.size + BITS.size:
        raise ValueError("Sai kích thước bảng tần suất")

    freq = {}
    previous = -65536
    for i in range(m):
        x, amount = ENTRY.unpack_from(data, pos)
        pos += ENTRY.size
        if not previous < x <= 65535 or not amount:
            raise ValueError("Bảng tần suất không hợp lệ")
        freq[x] = amount
        previous = x
    if sum(freq.values()) != n - 1:
        raise ValueError("Sai tổng tần suất")

    count, = BITS.unpack_from(data, pos)
    pos += BITS.size
    diffs = huffman.decode(freq, count, data[pos:])
    return dpcm.decode(first, diffs)
