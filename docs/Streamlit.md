# Âm Sắc

Từ thư mục dự án, dùng Python 3.12 và chạy các lệnh PowerShell sau. Hai lệnh đầu chỉ cần thiết khi chưa có môi trường.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -B -m streamlit run app.py
```

Mở http://127.0.0.1:8501 trên máy chạy ứng dụng. Cấu hình trong .streamlit/config.toml giới hạn truy cập trên máy cục bộ và cho phép đọc ảnh bìa từ static.

## Sử dụng

- **Thư viện** đọc dataset/metadata.csv và phát WAV giải mã từ compressed. Nhập tên không dấu hoặc mã tệp để lọc. Chọn tên để xem, nhấn nút phát để nghe, nhấn vào sóng âm để tua.
- **Tải tệp lên** nhận WAV PCM hoặc DPH tối đa 5 giây và 16 MB. Chọn loại âm thanh để gán ảnh bìa và danh mục. Ứng dụng giữ nguyên tệp tải lên và thông tin JSON trong `dataset/uploads/`, lưu bản nén trong `compressed/uploads/` và đặc trưng trong `features/mfcc/uploads/`. Sao lưu cả ba thư mục để giữ đầy đủ dữ liệu cá nhân. Các thư mục này được Git bỏ qua. Menu ba chấm cho phép tải xuống, đổi tên hoặc xóa bản tải lên. Khi xóa, ứng dụng xóa cả tệp gốc, thông tin, bản nén và đặc trưng tương ứng. 450 bản ghi có sẵn được giữ nguyên.
- **Tìm tương tự** dùng chuỗi MFCC đầy đủ, loại mã của truy vấn khỏi kho, chuẩn hóa theo các bản còn lại. K là số kết quả. L là số ứng viên được chuyển sang DTW sau khi lọc bằng Euclid hoặc cây k-d. Full-DTW duyệt toàn kho nên có thể mất vài phút. Bấm tên hoặc nút phát của kết quả để nghe ngay tại dòng đó. Kéo trên sóng âm để tua. Bấm Nghe bản gốc để quay lại vị trí đang nghe của truy vấn. Mỗi lần chỉ phát một đoạn. Muốn đổi truy vấn, chọn bản ghi khác trong Thư viện.
- **Mã hóa** hiển thị số mẫu, sai phân, bảng Huffman, kích thước của hai phương án và tệp có thể tải xuống. Kiểm tra khôi phục trên trang này lấy PCM giải mã làm đầu vào và kiểm tra lại DPCM cùng Huffman.

## Đối chiếu giao diện với mẫu B

| Điểm khác | Mẫu B | Quan sát khi chạy | Điều chỉnh |
|---|---|---|---|
| Bản ghi mặc định | Mưa rơi với lá xanh | Ban đầu là tiếng chó sủa | Chọn bản ghi mưa 5 giây và ảnh lá có giọt nước |
| Thứ tự danh sách | Nhiều loại trong trang đầu | Ban đầu là 10 tiếng chó sủa | Xen kẽ 15 loại theo từng lượt |
| Phụ đề di động | Chỉ số lượng bản ghi | Câu dài xuống hai dòng | Ẩn phần mô tả thêm ở màn hình hẹp |
| Sóng âm | Vạch xanh tách biệt | Các vạch dày khi thu nhỏ | Giảm mật độ vạch trên điện thoại, lấy biên độ thực |
| Bảng di động | Tên, thời lượng, nút nghe | Không đủ chỗ cho sáu cột | Ẩn số thứ tự và danh mục, dùng kính lúp cho tìm tương tự |
| Phân biệt các bản cùng nhãn | Mỗi tên xuất hiện một lần | Có 30 bản mỗi loại | Giữ mã tệp dưới tên để chọn đúng bản |
| Thời lượng | Số liệu minh họa dài hơn 5 giây | Dữ liệu thực dài tối đa 5 giây | Hiện số đo của tệp, giữ phần thập phân với clip dưới một giây |
| Nguồn dữ liệu | Bộ lọc môi trường | Metadata chỉ có nguồn và nhãn | Dùng bộ lọc nguồn để tránh tự suy đoán địa điểm |


## Phân tích tín hiệu

Chọn tên bản ghi trong Thư viện rồi mở Phân tích. Các biểu đồ theo dõi bản đang phát. Dùng hai nút mũi tên, kéo thanh chọn khung hoặc nhấn vào phổ đồ để dừng phát và xem một khung. Khi đổi bước, khung được giữ lại.

1. **Chuẩn hóa** đặt biên độ tương đối của WAV và PCM16 cùng thang đo. Mỗi cột biểu diễn cực tiểu và cực đại của một nhóm mẫu. WAV có hơn hai kênh chỉ vẽ hai kênh đầu ở phần trước chuẩn hóa. Tệp WAV tải lên từ phiên bản này lưu thêm thông số và đường bao tín hiệu trong SQLite. Tệp DPH hoặc bản đã tải trước đó có thể thiếu thông tin gốc.
2. **Chia khung** so sánh 400 mẫu tại vị trí đã chọn trước và sau nhân cửa sổ Hamming. Khung kế tiếp cách 320 mẫu. Khung cuối được đệm 0 nếu thiếu mẫu.
3. **FFT** hiển thị phổ công suất trên cả đoạn và tại khung được chọn, từ 0 đến 8.000 Hz.
4. **Mel** biểu diễn năng lượng theo 26 dải. Hai phổ dùng dB tương đối so với cực đại riêng của mỗi biểu đồ, làm tròn đến 1 dB và giới hạn dưới ở −80 dB để hiển thị.
5. **MFCC** dùng trực tiếp kết quả TV2 trước chuẩn hóa Z-score. Mỗi cột tương ứng với một khung, màu xanh lam biểu diễn giá trị âm và xanh chanh biểu diễn giá trị dương.

## Đối chiếu trang Phân tích với mẫu B

| Điểm khác | Mẫu B | Giao diện thực tế | Điều chỉnh |
|---|---|---|---|
| Điều hướng | Bốn mục ngang | Thêm mục thứ năm | Thu khoảng cách, ẩn biểu tượng ở cỡ trung gian, giữ nhãn trên điện thoại |
| Nội dung dưới trình phát | Bộ lọc | Năm bước xử lý | Dùng lại màu nút chính và đường viền của bộ lọc |
| Vị trí phát | Một thanh sóng | Thêm thanh chọn khung | Đồng bộ khung với thời gian, tách điều khiển âm lượng |
| So sánh tín hiệu | Một màu xanh chanh | Nhiều đường dữ liệu | Giữ xanh chanh cho PCM16 và thêm chú giải màu cho nguồn |
| Độ rộng biểu đồ | Bảng rút gọn trên điện thoại | Biểu đồ và 13 hệ số | Xếp dọc dạng sóng, giảm số nhãn trên trục, cho bảng hệ số cuộn ngang |
| Trục hệ số | Mẫu không có biểu đồ MFCC | Nhãn ban đầu sát mép ô | Căn nhãn theo tâm từng hàng và từng cột |

## Đối chiếu phần nghe thử với mẫu B

| Thay đổi | Mẫu B | Giao diện khi kiểm tra | Điều chỉnh |
|---|---|---|---|
| Điều hướng | Bốn mục có Đánh giá | Sau khi thêm Phân tích từng có năm mục | Giữ bốn mục, bỏ Đánh giá theo yêu cầu |
| Trình phát chính | Một bản ghi đang chọn | Kết quả từng thay thế bản truy vấn | Giữ ảnh bìa, tên, mã và vị trí phát bản gốc |
| Nút phát | Nút tròn từng dòng | Bấm nút cần phát đúng kết quả | Dùng trình phát nghe thử tách riêng và kiểm tra nút tạm dừng |
| Sóng âm | Xanh chanh cho bản đang nghe | Nhiều sóng cùng màu sẽ khó phân biệt | Dùng xám cho các dòng khác, xanh chanh cho tiến trình nghe thử |
| Điện thoại | Rút gọn hàng thư viện | Cần thêm điểm DTW và thanh tua | Xếp điểm cạnh tên, trình phát riêng ở hàng dưới |
