# Báo cáo Day 19 · Active learning

## 1. Dữ liệu và quy ước

- **Weight khởi tạo:** `yolo26n.pt` (COCO), được ghi trong metrics của cả baseline và các vòng train.
- **Tập test:** 30 ảnh, kích thước 480 × 300, lấy từ ba đoạn ghi R04, R05 và R06. Các kết quả đều dùng cùng SHA-256 `a47535c67fcaed93f866a49f7aaefc5d89f34fae28b01d7abb55db516dbe051c`; khớp `labels/test.sha256`. Commit `08349af` (“Chot bo test”, 2026-12-03) chính là mốc khóa bộ test: commit này lưu nhãn 30 ảnh trong `labels/test.xml` và mã SHA-256 trong `labels/test.sha256`, trước các commit gán nhãn train round0–2. Vì vậy, các vòng được so sánh trên cùng một tập test cố định, tách khỏi pool train.
- **Số box test:** `car` 86, `truck` 9, `pedestrian` 13 (tổng 108 box).
- **Vòng 0:** 20 ảnh khởi tạo từ pool theo seed 42 qua `tools/al.py init`; danh sách nằm trong `selections/round0.txt`. Mục tiêu là có tập khởi đầu trải qua nhiều đoạn ghi/tình huống trước khi dùng độ bất định của model. Vòng 1 và 2 mỗi vòng chọn 15 ảnh từ pool bằng active learning.
- **Quy ước nhãn:** theo `docs/GUIDELINE.md`: ba lớp `car`, `truck`, `pedestrian`; box phần nhìn thấy; ngưỡng chiều cao 16 px; không gán rơ-moóc, xe buýt, xe đạp/xe máy, đèn và biển báo. Không tìm thấy quy ước ngoại lệ riêng trong tệp bài làm.
- **Cấu hình train:** cùng `yolo26n.pt`, 50 epoch, `imgsz=640`, `freeze=23`, AdamW, seed 19 và cấu hình augmentation giống nhau ở round0–2.

## 2. Kết quả trên cùng tập test

AP50 là AP tại IoU 0,50. mAP50 là trung bình AP50 của ba lớp.

| Model | Ảnh train tích lũy | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline COCO | 0 | 0.632 | 0.837 | 0.759 | 0.796 | 0.868 | 0.331 | 0.696 |
| Round 0 | 20 | 0.731 | 0.914 | 0.787 | 0.846 | 0.932 | 0.568 | 0.693 |
| Round 1 | 35 | 0.765 | 0.873 | 0.824 | 0.848 | 0.923 | 0.655 | 0.716 |
| Round 2 | 50 | 0.787 | 0.844 | 0.852 | 0.848 | 0.921 | 0.718 | 0.722 |

Từ baseline đến round2, mAP50 tăng **0.155**. Theo lớp, AP50 `car` tăng 0.053 (0.868 → 0.921), `truck` tăng 0.387 (0.331 → 0.718), và `pedestrian` tăng 0.026 (0.696 → 0.722). `truck` cải thiện nhiều nhất nhưng vẫn là lớp có AP50 thấp nhất. Round2 có TP/FP/FN lần lượt là car 79/11/7, truck 7/5/2, pedestrian 6/1/7. Precision tổng đạt đỉnh ở round0 (0.914), sau đó giảm còn 0.844 ở round2; recall tăng dần lên 0.852. F1 round1 và round2 gần như bằng nhau (0.848).

## 3. Các vòng active learning

| Vòng | Ảnh đã duyệt / được chọn | Box giữ / chỉnh / đổi lớp / thêm / xóa | Kết quả |
|---|---:|---|---|
| Round 0 | 20 / 20 | Gán từ đầu; thống kê sửa pre-label không áp dụng | Train tích lũy 20 ảnh; mAP50 0.731 |
| Round 1 | 15 / 15 | 58 / 7 / 0 / 12 / 6 | Train tích lũy 35 ảnh; mAP50 0.765 |
| Round 2 | 15 / 15 | 39 / 1 / 1 / 7 / 8 | Train tích lũy 50 ảnh; mAP50 0.787 |

Round1 có 25 thay đổi box ngoài số giữ nguyên; round2 có 17. Các số này lấy trực tiếp từ `labels/roundN.edits.json`. Sau khi unpack round2, repo cũng có danh sách `selections/round3.txt` và `prelabels/round3.xml`, nhưng không có nhãn được duyệt hay kết quả train round3; vì vậy điểm cuối báo cáo là round2.

## 4. Phân tích lỗi và lựa chọn ảnh

- **Lớp cải thiện rõ nhất:** `truck`, lớp yếu nhất ở baseline, tăng AP50 từ 0.331 lên 0.718 sau hai vòng bổ sung nhãn. Điều này phù hợp với việc bổ sung ví dụ train cho lớp có ít box nhất trong test (9 box), nhưng chưa chứng minh riêng active learning gây ra toàn bộ cải thiện.
- **Ví dụ bỏ sót (FN):** ở `d19_024.jpg`, nhãn test có một pedestrian nhỏ ở mép trái (xấp xỉ box 5,154–14,176). Round2 không có dự đoán pedestrian khớp box đó ở IoU ≥ 0.50. Một giả thuyết là người quá nhỏ và ở sát mép nên khó phát hiện.
- **Ví dụ nhận nhầm (FP):** ở `d19_253.jpg`, round2 dự đoán `pedestrian` với confidence 0.560 tại box xấp xỉ (440,121)–(466,182), không khớp box pedestrian nào trong nhãn test tại IoU ≥ 0.50. Ở mép phải ảnh có người cạnh/đang đi xe đạp; theo guideline người đang đạp xe không thuộc lớp pedestrian, nên đây có thể là nhầm lẫn với người đi xe đạp. Đây là giả thuyết từ ảnh và phép đối chiếu box.
- **Ảnh được chọn:** vòng 0 là tập khởi tạo theo seed; vòng 1 và 2 do model xếp theo độ bất định, lọc ảnh gần trùng và ảnh cùng đoạn ghi quá sát nhau. mAP tăng từ 0.731 lên 0.765 rồi 0.787 trong khi số ảnh train tăng từ 20 lên 35 rồi 50. Vì cả chiến lược chọn ảnh và lượng dữ liệu thay đổi cùng lúc, kết quả này gợi ý ích lợi của vòng lặp nhưng không tách được tác động nhân quả của riêng cách chọn ảnh.

## 5. Giới hạn và bước tiếp theo

Test chỉ có 30 ảnh từ ba đoạn ghi và lớp `truck`/`pedestrian` ít mẫu hơn `car`; số đo có thể biến động theo ảnh và chưa đại diện cho mọi điều kiện giao thông. So sánh các phase dùng cùng test, weight khởi tạo và cấu hình, nhưng số ảnh train tích lũy tăng qua từng phase. Kết quả không khẳng định mức tổng quát hóa tương tự trên dữ liệu khác.

Tôi dừng sau round2 với 50 ảnh train và mAP50 0.787. Nếu có thêm thời gian, tôi sẽ kiểm tra và duyệt 15 ảnh ứng viên round3, train/đo với cùng cấu hình, rồi cập nhật báo cáo bằng kết quả vòng đó. `models/final.pt` hiện trùng SHA-256 với model round2 (`7fd7d4af688ccf665114f5f6e778a1e09e53ada387b00d599dd06309bfb00f93`).
