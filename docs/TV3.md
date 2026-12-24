# Phần TV3 — So sánh chuỗi MFCC bằng DTW

TV3 cài đặt Dynamic Time Warping để so sánh **hai** đoạn âm thanh. Mỗi đầu vào là chuỗi MFCC dạng `(T, D)`; theo cấu hình TV2, `D = 13`, còn `T` thay đổi theo độ dài clip.

## Cách chạy

```powershell
# Chạy ví dụ tính tay, in ma trận chi phí tích lũy và đường căn chỉnh
python -m tv3

# So sánh hai ma trận MFCC đã lưu bằng TV2
python -m tv3 features/mfcc/dog_bark/102547-3-0-2.npy features/mfcc/dog_bark/102547-3-0-2.npy
```

## Dùng trong Python

```python
import numpy as np
from tv3 import dtw, dtw_distance

a = np.load("features/mfcc/dog_bark/102547-3-0-2.npy")
b = np.load("features/mfcc/dog_bark/102547-3-0-2.npy")
result = dtw(a, b)
print(result.distance)       # tổng chi phí / số bước căn chỉnh
print(result.total_cost)     # tổng chi phí trên đường tối ưu
print(result.path)           # tuple các cặp frame (i, j), bao gồm hai đầu
print(result.cost_matrix)    # ma trận chi phí tích lũy N × M
score = dtw_distance(a, b)   # tiện dùng để xếp hạng tăng dần
```

## Thuật toán và chuẩn hóa

Chi phí cục bộ giữa frame `x[i]` và `y[j]` là khoảng cách Euclid. Ma trận tích lũy thỏa mãn:

`D[i,j] = d(x[i], y[j]) + min(D[i-1,j-1], D[i-1,j], D[i,j-1])`.

Điều kiện biên bắt đầu ở `(0,0)`; đường đi kết thúc ở `(N-1,M-1)` và chỉ được đi chéo, xuống hoặc sang phải. Hàm truy vết đường tối ưu từ ô cuối về ô đầu. Điểm trả về là tổng chi phí chia cho số cặp frame trên đường đi, để giảm ảnh hưởng trực tiếp của độ dài căn chỉnh. Khi hòa, ưu tiên bước chéo, rồi xuống, rồi sang phải để kết quả ổn định.

Độ phức tạp thời gian và bộ nhớ là `O(NM)`; ma trận được giữ lại để trình bày/kiểm tra. Đây là Full-DTW baseline, không giới hạn cửa sổ.

## Ví dụ tính tay

Với `x=[[0],[1],[2]]`, `y=[[0],[0.5],[1.5],[2]]`, chi phí cục bộ là trị tuyệt đối hiệu hai giá trị. Theo quy tắc phá hòa của implementation, đường tối ưu là `((0,0),(0,1),(1,2),(2,3))`, tổng chi phí `1.0`, có 4 bước; khoảng cách chuẩn hóa là `0.25`. Có đường tối ưu khác cùng tổng chi phí.
