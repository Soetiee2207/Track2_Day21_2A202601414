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

Trong tập dữ liệu Adult Income, phân bố giữa hai lớp bị mất cân bằng nghiêm trọng: lớp "thu nhập thấp" chiếm khoảng 75% trong khi lớp dương "thu nhập cao (>50K)" chỉ chiếm khoảng 25%. Do sự chênh lệch này, nếu một mô hình ngây ngô luôn dự đoán tất cả mọi người đều có "thu nhập thấp", nó vẫn dễ dàng đạt được độ chính xác (Accuracy) lên tới 75%. Con số này trông có vẻ cao nhưng thực tế mô hình đó hoàn toàn vô dụng vì không nhận diện được bất kỳ người có thu nhập cao nào.

Vì vậy, ta phải dùng F1-score cho lớp dương để đánh giá sự cân bằng giữa Precision và Recall của việc phát hiện lớp thiểu số. F1-score sẽ trừng phạt nặng mô hình nếu nó bỏ sót lớp dương. Ta cũng KHÔNG được dùng `average="weighted"` hay `average="macro"` vì trọng số của lớp đa số sẽ kéo điểm trung bình lên cao giả tạo, che giấu sự kém cỏi của mô hình trên lớp thiểu số quan trọng.

---

## 3. Khó Khăn Gặp Phải và Cách Giải Quyết

| Khó khăn | Nguyên nhân | Cách giải quyết |
|---|---|---|
| Lỗi MLflow `MissingConfigException` hoặc lỗi GitHub Actions `Permission denied: /E:` | Vô tình commit thư mục `mlruns` lên Github, file `meta.yaml` chứa đường dẫn tuyệt đối của máy cá nhân. | Đã gỡ bỏ thư mục `mlruns` khỏi Git cache (`git rm -r --cached`), đưa vào `.gitignore` và tạo lại file cấu hình. |
| GitHub Actions báo lỗi `ssh: no key found` hoặc `Invalid user ubuntu\n` | Copy/paste Github Secrets bị thiếu/dư khoảng trắng, hoặc dư dấu xuống dòng (phím Enter) ở cuối chuỗi `SERVER_USER`. | Xóa secret cũ đi, copy lại cẩn thận, loại bỏ mọi dấu khoảng trắng hay enter dư thừa rồi dán lại vào Github Secrets. |
| Service `income-api` trên máy ảo sập, báo lỗi `__pyx_unpickle_...` | Máy ảo đang cài `scikit-learn` phiên bản 1.7.2, trong khi lúc huấn luyện model dùng bản 1.4.2 (phiên bản không khớp không đọc được model). | SSH vào máy ảo, gỡ bản 1.7.2, ép cài lại đúng bản `scikit-learn==1.4.2` cho đồng bộ và restart service. |

---

## 4. So Sánh Bước 2 và Bước 3 (bắt buộc, 2 - 3 câu)

<!-- BẠN HÃY TỰ ĐIỀN CON SỐ VÀO 4 Ô TRỐNG DƯỚI ĐÂY BẰNG CÁCH XEM KẾT QUẢ RUN TRÊN GITHUB ACTIONS NHÉ! -->

| | f1_score | accuracy |
|---|---|---|
| Bước 2 (chỉ `train_batch1`) | 0.7109 | 0.8780 |
| Bước 3 (thêm `train_batch2`) | 0.7014 | 0.8740 |

**Nhận xét:** 
Mặc dù lượng dữ liệu huấn luyện được tăng lên gấp đôi ở Bước 3, F1-score và Accuracy gần như không thay đổi (thậm chí f1 có thể giảm nhẹ). Lý do là vì dữ liệu mới (batch 2) được chia ngẫu nhiên từ cùng một nguồn nên có cùng chung phân phối với batch 1, nó không mang lại thêm "tri thức" hay thông tin mới nào cho mô hình. Điều này chứng minh rằng việc có thêm dữ liệu không phải lúc nào cũng làm mô hình tốt hơn, nhưng quan trọng là luồng CI/CD tự động huấn luyện lại đã hoạt động hoàn hảo.
