# Phần TV1

Chạy bằng Python 3.12 tại thư mục dự án. Không cần cài thêm thư viện.

```powershell
python -m tv1 dataset/dog_bark/102547-3-0-2.wav dog.dph
python -m tv1 dog.dph dog.wav
python -m tv1.evaluation
```

Hai lệnh đầu tạo file mới và báo lỗi nếu tên đã tồn tại. Lệnh cuối đo tất cả WAV trong dataset và cập nhật [bảng kết quả](../results/compression.csv).

Nếu cần tải dữ liệu, chạy `python scripts/download_audio.py` từ thư mục dự án.

## Dùng trong Python

```python
from tv1 import codec
from tv1.audio_io import read_wav, wav_bytes
from tv1.codec import dpcm, huffman

q, info = read_wav("dataset/dog_bark/102547-3-0-2.wav")
stats = {}
data = codec.encode(q, stats)
restored = codec.decode(data)
audio = wav_bytes(restored)

first, diffs = dpcm.encode(q)
freq, count, payload = huffman.encode(diffs)
values = huffman.decode(freq, count, payload)
assert dpcm.decode(first, values) == q
```

read_wav trả về mảng số nguyên 16 bit có dấu và thông tin nguồn. TV2 dùng q ở 16.000 Hz, chia từng mẫu cho 32768 để lấy số thực. Tín hiệu nhiều kênh được lấy trung bình. Khi đổi tần số, bộ lọc sinc có cửa sổ Hann giảm các thành phần có thể gây gập phổ. Giới hạn mặc định là 5 giây. near_silent bằng True khi mọi mẫu có trị tuyệt đối không quá 3.

DPCM giữ mẫu đầu và lấy từng mẫu trừ mẫu trước. Ví dụ [10, 13, 12, 15] cho mẫu đầu 10 và dãy [3, -1, 3]. Giải mã bằng cách cộng dồn. Huffman ghép hai nút ít xuất hiện nhất, ưu tiên giá trị nhỏ nhất khi hòa. Nhánh trái mang bit 0, nhánh phải mang bit 1. Với [3, -1, 3, 0, 3, -1, 3, 0], kết quả là 12 bit hợp lệ, hai byte 96 50 ở hệ 16.

## Đọc bảng kết quả

compressed_bytes là kích thước dự kiến của mode 1, gồm cả bảng tần suất và phần đệm. codec_bytes là kích thước thực sau khi chọn mode. Mode 0 lưu PCM16 khi mode 1 không nhỏ hơn. ratio_mode0 và ratio_wav lần lượt lấy kích thước PCM có header DPH và WAV chuẩn chia cho codec_bytes. saved_pct dùng mốc mode 0. Thời gian đo từng lượt mã hóa và giải mã không gồm đọc WAV hoặc chuẩn hóa. Chỉ ghi kết quả sau khi xác nhận toàn bộ mảng giải mã bằng chính xác mảng PCM16 chuẩn.
