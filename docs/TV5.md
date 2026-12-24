# Phần TV5 - Tìm kiếm và xếp hạng âm thanh tương tự

TV5 điều phối ba phương án truy xuất:

- `full_dtw`: duyệt toàn bộ clip trong gallery bằng DTW.
- `brute_force`: quét vector Euclid bằng TV4 lấy Top-L rồi rerank bằng DTW.
- `kdtree`: lấy Top-L bằng cây k-d TV4 rồi rerank bằng DTW.

Không sử dụng nhãn để tạo ứng viên; nhãn chỉ dùng để tính Precision, Recall và Hit Rate sau khi xếp hạng.
Truy vấn CLI và benchmark chuẩn hóa chuỗi MFCC bằng mean/std fit trên gallery hiện
hành; các ma trận được cache trong quá trình tìm kiếm. Có thể loại đúng audio_id
truy vấn bằng manifest với `--exclude-query-id`.

## Cách chạy

```powershell
python -m unittest tests/test_tv5_search.py -v
python -m tv5 dataset/dog_bark/102547-3-0-2.wav --k 10 --l 100 --method kdtree
python -m tv5.evaluation
```

## Benchmark quy mô thử nghiệm

Lệnh mặc định chạy `N=200`, `query=10`, `L=20,50`. CSV hiện tại cho thấy Full-DTW
median khoảng 41 giây/query, vì vậy không nên bắt đầu bằng tập 500 file. Cấu hình
pilot đề xuất trước là `N=100`, `query=5`, `L=20`, `K=5,10`; chỉ tăng lên 200/10
và thêm L=50 sau khi người chạy xác nhận thời gian chờ phù hợp. Giới hạn CLI tối đa 500:

```powershell
python -m tv5.evaluation --gallery-limit 100 --query-limit 5 --l-values 20 --k-values 5,10 --seed 42
```

Benchmark in tiến độ, cache MFCC đã nạp, chỉ chạy Full-DTW một lần cho mỗi query
thay vì lặp lại Full-DTW cho từng giá trị L. Không ghi CSV cho đến khi toàn bộ
đo lường của lần chạy đã hoàn thành.

## Kết quả benchmark đã chạy

Lần chạy ghi trong `results/tv5_search_benchmark.csv` dùng seed 42, gallery 200,
query 10, K=5/10 và L=20/50. Đây là kết quả thật trên tập con thử nghiệm, không
đại diện toàn bộ dataset:

- Full-DTW: 2.000 lần DTW; median mỗi query 41.072 giây, p95 66.190 giây trong CSV hiện tại.
- B và C: lần lượt 200/500 lần DTW toàn lượt ở L=20/50; Top-L và thứ hạng B/C
  được kiểm tra trùng khớp.
- Candidate coverage@5: 0.78 (L=20), 0.94 (L=50); @10: 0.76, 0.96.
- P@5 của Full-DTW và indexed khoảng 0.06; Recall@5 khoảng 0.022. Kết quả này
  cho thấy MFCC-DTW không tự bảo đảm cùng nhãn sẽ đứng gần nhau; giữ nguyên số
  liệu, không diễn giải thành độ chính xác cao.
- Median truy vấn B/C lần lượt khoảng 5.229/5.538 giây tại L=20 và
  13.587/13.574 giây tại L=50. Cây k-d không luôn nhanh hơn quét vector.
- KD-tree thăm trung bình 199.1/200 node tại L=20 và 199.8/200 tại L=50 trong
  10 query. TV4 chuẩn hóa vector theo z-score trên gallery và pruning so sánh
  bình phương khoảng cách tới mặt phẳng với khoảng cách của ứng viên xấu nhất,
  dùng `<=` để giữ tie. Hai lựa chọn này phù hợp; số chiều 13 cùng L/N=10–25%
  làm cận một trục yếu và bán kính Top-L lớn, nên khó cắt nhánh. Chưa thay đổi
  thuật toán hoặc khẳng định k-d nhanh hơn.

CSV bao gồm median, p95, speedup, số DTW, P/R/Hit Rate của cả ba phương pháp,
candidate coverage và Top-K overlap. `tv5_search_sample.csv` lưu kết quả từng
query để có thể kiểm tra lại.

## API chính

- `SimilaritySearch.search(...)`
- `rank_by_dtw(...)`
- `full_dtw_search(...)`
- `brute_force_dtw_search(...)`
- `precision_at_k`, `recall_at_k`, `hit_rate_at_k`
- `candidate_coverage_at_k`, `top_k_overlap`, `original_rank`
