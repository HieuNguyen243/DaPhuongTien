"""Ví dụ: python -m tv3 [mfcc_a.npy mfcc_b.npy]"""

import argparse

import numpy as np

from . import dtw


def main():
    parser = argparse.ArgumentParser(description="So sánh hai chuỗi MFCC bằng DTW (TV3)")
    parser.add_argument("first", nargs="?", help="MFCC .npy thứ nhất; bỏ trống để dùng ví dụ")
    parser.add_argument("second", nargs="?", help="MFCC .npy thứ hai")
    args = parser.parse_args()
    if args.first and args.second:
        a, b = np.load(args.first), np.load(args.second)
    elif not args.first and not args.second:
        a = np.array([[0.0], [1.0], [2.0]])
        b = np.array([[0.0], [0.5], [1.5], [2.0]])
        print("Ví dụ tính tay: x=[0,1,2], y=[0,0.5,1.5,2]")
    else:
        parser.error("cần cung cấp cả hai tệp .npy hoặc không cung cấp tệp nào")
    result = dtw(a, b)
    print(f"Shape: {a.shape} vs {b.shape}")
    print(f"Tổng chi phí: {result.total_cost:.6f}")
    print(f"Số bước đường căn chỉnh: {len(result.path)}")
    print(f"Khoảng cách chuẩn hóa: {result.distance:.6f}")
    print(f"Đường căn chỉnh (i,j): {result.path}")
    print("Ma trận chi phí tích lũy:")
    print(np.array2string(result.cost_matrix, precision=3, suppress_small=True))


if __name__ == "__main__":
    main()
