def encode(values, codes):
    data = bytearray()
    buffer = size = count = 0
    for value in values:
        code, length = codes[value]
        buffer = (buffer << length) | code
        size += length
        count += length
        while size >= 8:
            size -= 8
            data.append(buffer >> size)
            buffer &= (1 << size) - 1
    if size:
        data.append(buffer << (8 - size))
    return count, bytes(data)


def decode(count, data):
    if count < 0 or len(data) != (count + 7) // 8:
        raise ValueError("Sai độ dài luồng bit")
    padding = -count % 8
    if padding and data[-1] & ((1 << padding) - 1):
        raise ValueError("Bit đệm khác 0")
    for byte in data:
        for shift in range(7, -1, -1):
            if not count:
                return
            yield (byte >> shift) & 1
            count -= 1
