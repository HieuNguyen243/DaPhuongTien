import heapq
from array import array

from . import bitstream


def build_tree(freq):
    heap = [(n, x, x) for x, n in freq.items()]
    heapq.heapify(heap)
    while len(heap) > 1:
        a, x, left = heapq.heappop(heap)
        b, y, right = heapq.heappop(heap)
        heapq.heappush(heap, (a + b, min(x, y), (left, right)))
    return heap[0][2] if heap else None


def build_codes(tree):
    codes = {}

    def visit(node, code, length):
        if isinstance(node, int):
            codes[node] = (code, length or 1)
        else:
            visit(node[0], code * 2, length + 1)
            visit(node[1], code * 2 + 1, length + 1)

    if tree is not None:
        visit(tree, 0, 0)
    return codes


def encode(diffs):
    freq = {}
    for x in diffs:
        freq[x] = freq.get(x, 0) + 1
    codes = build_codes(build_tree(freq))
    count, data = bitstream.encode(diffs, codes)
    return freq, count, data


def decode(freq, count, data):
    if any(n <= 0 for n in freq.values()):
        raise ValueError("Tần suất không hợp lệ")
    root = node = build_tree(freq)
    remaining = freq.copy()
    result = array("i")
    for bit in bitstream.decode(count, data):
        if isinstance(root, tuple):
            node = node[bit]
        elif bit or root is None:
            raise ValueError("Mã Huffman không hợp lệ")
        if isinstance(node, int):
            remaining[node] -= 1
            if remaining[node] < 0:
                raise ValueError("Sai tần suất Huffman")
            result.append(node)
            node = root
    if node is not root or any(remaining.values()):
        raise ValueError("Luồng Huffman chưa hoàn chỉnh")
    return result
