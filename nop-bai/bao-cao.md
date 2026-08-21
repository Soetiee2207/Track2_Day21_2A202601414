# Báo Cáo Lab Day 21 - CI/CD cho AI Systems
| | |
|---|---|
| Họ và tên | Nguyễn Nhật Minh |
| MSSV | 2A202601414 |
| Lớp / Khóa | K4 |
| Repo GitHub | https://github.com/Soetiee2207/Track2_Day21_2A202601414.git |
| Ngày nộp | 21/08/2026 |

---

## 1. Bộ Siêu Tham Số Đã Chọn và Lý Do

<!-- Khoảng 120 - 150 từ. Điền kết quả thật từ MLflow UI ở Bước 1, tối thiểu 3 lần chạy. -->

| Lần chạy | n_estimators | learning_rate | max_depth | f1_score | accuracy |
|---|---|---|---|---|---|
| 1 | 100 | 0.1 | 3 | 0.71| 0.88 |
| 2 | 50 | 0.05 | 2 | 0.7 | 0.88 |
| 3 | 200 | 0.1 | 5 | 0.71 | 0.87 |

**Bộ siêu tham số đã chọn:** `n_estimators=100`, `learning_rate=0.1`, `max_depth=3`.

**Lý do:** 
  Bộ siêu tham số được chọn là n_estimators=100, learning_rate=0.1, max_depth=3 vì đạt f1_score cao nhất 0.71, bằng với lần chạy thứ 3 và cao hơn lần chạy thứ 2 (0.70). Tuy lần chạy thứ 1 và thứ 2 đều có accuracy cao nhất là 0.88, nhưng accuracy không phải tiêu chí chính để lựa chọn mô hình. F1-score phản ánh tốt hơn sự cân bằng giữa precision và recall. Đáng chú ý, lần chạy thứ 3 có f1_score cũng đạt 0.71 nhưng accuracy chỉ đạt 0.87, cho thấy accuracy cao không nhất thiết đồng nghĩa với khả năng phân loại tốt hơn. Về sự đánh đổi, khi giảm learning_rate xuống 0.05 và n_estimators xuống 50, f1_score giảm nhẹ. Khi tăng n_estimators lên 200 với learning_rate 0.1, f1_score không cải thiện thêm so với 100 cây, trong khi accuracy giảm.
---

## 2. Vì Sao Ngưỡng Chất Lượng Đặt Trên F1 Chứ Không Phải Accuracy

<!-- Khoảng 120 - 150 từ. -->

___

<!--
Cần nêu được:
  - Phân bố lớp của tập dữ liệu (tỷ lệ lớp thu nhập > 50K) và hệ quả của nó.
  - Accuracy của một mô hình luôn trả lời "thu nhập thấp" là bao nhiêu, vì sao con số
    đó gây hiểu nhầm.
  - F1 của lớp dương đo điều gì mà accuracy không đo được.
  - Vì sao KHÔNG dùng average="weighted" hay average="macro" khi gọi f1_score.
-->

---

## 3. Khó Khăn Gặp Phải và Cách Giải Quyết

<!-- Nêu 2 - 3 khó khăn thật, mỗi ô một câu ngắn. -->

| Khó khăn | Nguyên nhân | Cách giải quyết |
|---|---|---|
| ___ | ___ | ___ |
| ___ | ___ | ___ |
| ___ | ___ | ___ |

---

## 4. So Sánh Bước 2 và Bước 3 (bắt buộc, 2 - 3 câu)

<!-- Lấy số liệu từ bảng ở mục 3.6 của tasks/buoc-3.md. -->

| | f1_score | accuracy |
|---|---|---|
| Bước 2 (chỉ `train_batch1`) | ___ | ___ |
| Bước 3 (thêm `train_batch2`) | ___ | ___ |

**Nhận xét:** ___

<!--
Một câu trả lời trung thực kiểu "f1 giảm 0,01 vì dữ liệu mới cùng phân phối, không mang
thêm thông tin mới" được đánh giá cao hơn kết luận sai rằng thêm dữ liệu luôn tốt hơn.
-->

---

## 5. Phần Bonus Đã Thực Hiện (nếu có)

<!-- Xóa cả mục 5 nếu không làm bonus. Mỗi bonus tối đa 1 dòng. -->

- [ ] Bonus 1 - Tracking MLflow từ xa với DagsHub: ___
- [ ] Bonus 2 - Điều chỉnh ngưỡng quyết định: ___
- [ ] Bonus 3 - Báo cáo precision / recall tự động: ___
- [ ] Bonus 4 - Hoàn trả về phiên bản trước: ___
- [ ] Bonus 5 - Cảnh báo lệch lạc dữ liệu: ___
