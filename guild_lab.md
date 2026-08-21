# Guild Lab - Hướng Dẫn Hoàn Thành Lab Day 21: CI/CD cho AI Systems

> Tài liệu này là bản hướng dẫn chi tiết, step by step, kèm **giải thích ý nghĩa từng bước**
> và **code tham khảo cho toàn bộ các vị trí TODO** trong repo.
> File gốc hướng dẫn của đề bài nằm ở: `README.md`, `tasks/buoc-1.md`, `tasks/buoc-2.md`, `tasks/buoc-3.md`.

---

## MỤC LỤC

1. [Tổng quan bài lab](#1-tổng-quan-bài-lab)
2. [Hiểu bài toán và dữ liệu trước khi viết code](#2-hiểu-bài-toán-và-dữ-liệu-trước-khi-viết-code)
3. [Chuẩn bị môi trường](#3-chuẩn-bị-môi-trường)
4. [BƯỚC 1 - Thực nghiệm cục bộ với MLflow](#4-bước-1--thực-nghiệm-cục-bộ-với-mlflow)
5. [BƯỚC 2 - Pipeline CI/CD tự động](#5-bước-2--pipeline-cicd-tự-động)
6. [BƯỚC 3 - Huấn luyện liên tục khi có dữ liệu mới](#6-bước-3--huấn-liện-liên-tục-khi-có-dữ-liệu-mới)
7. [Nộp bài](#7-nộp-bài)
8. [Bonus (tối đa +20 điểm)](#8-bonus-tối-đa-20-điểm)
9. [Xử lý sự cố tổng hợp](#9-xử-lý-sự-cố-tổng-hợp)

---

## 1. Tổng quan bài lab

### 1.1 Bạn sẽ xây dựng được gì?

Một hệ thống MLOps hoàn chỉnh với vòng đời: **dữ liệu mới → huấn luyện tự động → kiểm tra chất lượng → triển khai tự động**.

| Bước | Nội dung | Công cụ | Điểm |
|---|---|---|---|
| 1 | Thực nghiệm cục bộ, theo dõi thí nghiệm | MLflow | 24 |
| 2 | Pipeline CI/CD 4 jobs + API phục vụ mô hình | GitHub Actions, DVC, FastAPI, Cloud VM | 44 |
| 3 | Huấn luyện lại tự động khi có dữ liệu mới | DVC + GitHub Actions trigger | 12 |

### 1.2 Kiến trúc tổng thể

```
[Máy tính cá nhân]
      |
      |  git push
      v
[GitHub repository]
      |
      |  GitHub Actions kích hoạt tự động (khi .dvc / src/*.py / params.yaml thay đổi)
      v
[Runner: Unit Test -> Train -> Quality Gate (f1 >= 0.65) -> Release]
      |                                          |
      |  dvc pull                                |  upload model.joblib
      v                                          v
[Cloud Object Storage]                      [Cloud VM]
  data/*.csv                                  income-api (FastAPI)
  artifacts/current/model.joblib              POST /score
```

**Ý nghĩa từng thành phần:**

- **MLflow**: sổ tay thí nghiệm. Mỗi lần chạy ghi lại siêu tham số (params), chỉ số (metrics) và mô hình (artifacts) để so sánh khách quan thay vì nhớ bằng đầu.
- **DVC**: "Git cho dữ liệu". File CSV quá lớn không commit trực tiếp vào git; DVC lưu **con trỏ `.dvc`** (chứa hash MD5) vào git, còn file thật đẩy lên cloud storage. Nhờ đó mọi phiên bản dữ liệu đều tái tạo được.
- **GitHub Actions**: máy chủ chạy pipeline miễn phí. Mỗi lần push đúng điều kiện, nó tạo một môi trường sạch, pull dữ liệu, huấn luyện, kiểm tra chất lượng rồi deploy.
- **Quality Gate**: chốt chặn tự động. Model kém (f1 < 0.65) không bao giờ được đến tay người dùng.
- **FastAPI trên VM**: REST API phục vụ dự đoán thật qua mạng.

---

## 2. Hiểu bài toán và dữ liệu trước khi viết code

### 2.1 Bài toán

Dự đoán thu nhập của một người **trên hay dưới 50K USD/năm** từ dữ liệu điều tra dân số Hoa Kỳ 1994 (bộ Adult/Census Income của UCI). Đây là bài toán **phân loại nhị phân**.

### 2.2 Quy trình xử lý dữ liệu (`prepare_data.py` — đã cung cấp, chỉ chạy 1 lần)

Script này làm gì (đọc hiểu, không cần sửa):

1. Tải 2 file gốc từ UCI (`adult.data` 32.561 dòng + `adult.test` 16.281 dòng).
2. Loại bỏ dòng thiếu giá trị (đánh dấu `?`) → còn **45.222 mẫu**.
3. Mã hóa 5 cột chuỗi (`workclass`, `marital_status`, `occupation`, `relationship`, `sex`) thành số nguyên **theo thứ tự bảng chữ cái** (ví dụ workclass: 0=Federal-gov, 1=Local-gov, 2=Private...).
4. Tạo cột `target`: 0 = `<=50K`, 1 = `>50K`.
5. Trộn ngẫu nhiên (`random_state=42`) rồi chia 3 file:

| File | Số mẫu | Vai trò |
|---|---|---|
| `data/train_batch1.csv` | 22.361 | Huấn luyện ở Bước 1, 2 |
| `data/holdout.csv` | 500 | **Đánh giá duy nhất**, không bao giờ dùng để train |
| `data/train_batch2.csv` | 22.361 | Dữ liệu "mới" giả lập ở Bước 3 |

**Ý nghĩa của holdout:** nếu đánh giá trên chính dữ liệu đã học, điểm số sẽ lạc quan giả tạo (overfitting). Holdout đóng vai trò "đề thi mà model chưa từng thấy".

### 2.3 ⭐ Khái niệm quan trọng nhất của cả lab: Vì sao dùng F1 chứ không phải Accuracy?

Dữ liệu **mất cân bằng lớp**: chỉ **24,8%** mẫu thuộc lớp dương (>50K).

Hệ quả: một mô hình **vô dụng** luôn trả lời "thu nhập thấp" cho mọi đầu vào vẫn đạt:

```
accuracy = 0.752   <- trông rất cao nhưng model không học được gì
f1_score = 0.000   <- phản ánh đúng sự vô dụng
```

Vì vậy:

- **Chỉ số quyết định của lab = f1_score của lớp dương** (target = 1).
- Ngưỡng quality gate ở Bước 2: `f1_score >= 0.65`.
- Accuracy vẫn log để tham khảo nhưng **không** dùng để chặn triển khai.

⚠️ **Lỗi kinh điển phải tránh** khi gọi `f1_score(y_eval, preds)`:
- KHÔNG truyền `average="weighted"` hay `average="macro"` — các chế độ này bị lớp đa số kéo điểm lên, phá hỏng ý nghĩa của ngưỡng 0.65.
- Mặc định (không truyền `average`) = tính cho lớp dương — đây là cái ta cần.

---

## 3. Chuẩn bị môi trường

### 3.1 Kiểm tra phần mềm

```bash
python --version     # >= 3.10
git --version
gcloud --version     # HOẶC aws --version HOẶC az --version (chọn 1 provider)
```

### 3.2 Tạo repo GitHub

Tạo một **repo public mới, rỗng** trên GitHub, clone về máy:

```bash
git clone https://github.com/<username>/<ten-repo>.git
cd <ten-repo>
# Copy toàn bộ nội dung khung bài lab vào đây, rồi commit lần đầu
git add .
git commit -m "feat: nội dung lab Day 21"
git push origin main
```

### 3.3 Môi trường ảo Python

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
# source .venv/bin/activate     # Linux/macOS

pip install -r requirements.txt
```

**Ý nghĩa các thư viện chính trong `requirements.txt`:**

| Thư viện | Vai trò |
|---|---|
| mlflow | Theo dõi thí nghiệm (Bước 1) |
| scikit-learn | Thuật toán GradientBoostingClassifier + metrics |
| pandas | Đọc/xử lý CSV |
| dvc[gs] | Quản lý phiên bản dữ liệu; extra `[gs]`=GCP, `[s3]`=AWS, `[azure]`=Azure |
| pytest | Unit test (Job 1 của pipeline) |
| fastapi + uvicorn | REST API phục vụ dự đoán trên VM |
| joblib | Lưu/tải model ra file `.joblib` |
| google-cloud-storage | SDK upload/download model lên GCS |

### 3.4 Tạo dữ liệu

```bash
python prepare_data.py
```

Kết quả mong đợi:

```
train_batch1.csv : 22361 mau
holdout.csv      : 500 mau
train_batch2.csv : 22361 mau
Ty le lop >50K   : 24.8%
```

Nếu tỷ lệ lớp khác 24.8% → có lỗi, kiểm tra lại script.

---

## 4. BƯỚC 1 - Thực nghiệm cục bộ với MLflow

> File hướng dẫn gốc: `tasks/buoc-1.md`. File cần sửa: `params.yaml`, `src/train.py`.

### 4.1 Cấu hình MLflow tracking cục bộ

Đặt biến môi trường (PowerShell):

```powershell
$env:MLFLOW_TRACKING_URI = "sqlite:///mlflow.db"
$env:MLFLOW_ARTIFACT_ROOT = "./mlartifacts"
```

(Git Bash / Linux: `export MLFLOW_TRACKING_URI=sqlite:///mlflow.db`)

**Ý nghĩa:** MLflow lưu metadata thí nghiệm vào file SQLite `mlflow.db` ngay trên máy — không cần server riêng. Cả hai file này đều nằm trong `.gitignore` vì là dữ liệu sinh ra cục bộ.

### 4.2 Hiểu `params.yaml`

```yaml
n_estimators: 100    # Số cây boosting cộng dồn
learning_rate: 0.1   # Mức đóng góp của mỗi cây
max_depth: 3         # Độ sâu tối đa mỗi cây
```

**Ý nghĩa thuật toán:** GradientBoosting khác RandomForest — các cây **không độc lập**, cây sau học để sửa lỗi cây trước. Do đó:

- `learning_rate` nhỏ → mỗi cây đóng góp ít → cần nhiều cây hơn (`n_estimators` lớn) để bù. Đây là cặp **đánh đổi**.
- `max_depth` lớn → cây phức tạp → dễ overfit.

Bảng gợi ý thử nghiệm:

| Tham số | Giá trị nên thử |
|---|---|
| n_estimators | 50, 100, 200 |
| learning_rate | 0.05, 0.1, 0.2 |
| max_depth | 2, 3, 5 |

### 4.3 Hoàn thành `src/train.py` (10 TODO)

File hiện tại là khung rỗng. Đây là **code hoàn chỉnh** kèm giải thích từng dòng:

```python
import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
import json
import joblib
import os
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score

F1_THRESHOLD = 0.65


def train(
    params: dict,
    data_path: str = "data/train_batch1.csv",
    eval_path: str = "data/holdout.csv",
) -> float:

    # TODO 1: Doc du lieu huan luyen va danh gia
    df_train = pd.read_csv(data_path)
    df_eval = pd.read_csv(eval_path)

    # TODO 2: Tach dac trung (X) va nhan (y)
    X_train = df_train.drop(columns=["target"])
    y_train = df_train["target"]
    X_eval = df_eval.drop(columns=["target"])
    y_eval = df_eval["target"]

    with mlflow.start_run():

        # TODO 3: Ghi nhan cac sieu tham so
        mlflow.log_params(params)

        # TODO 4: Khoi tao va huan luyen GradientBoostingClassifier
        model = GradientBoostingClassifier(**params, random_state=42)
        model.fit(X_train, y_train)

        # TODO 5: Du doan tren tap holdout va tinh chi so
        preds = model.predict(X_eval)
        f1 = f1_score(y_eval, preds)          # lop duong, KHONG truyen average
        acc = accuracy_score(y_eval, preds)

        # TODO 6: Ghi nhan chi so vao MLflow
        mlflow.log_metric("f1_score", f1)
        mlflow.log_metric("accuracy", acc)
        mlflow.sklearn.log_model(model, "model")

        # TODO 7: In ket qua ra man hinh
        print(f"F1: {f1:.4f} | Accuracy: {acc:.4f}")

        # TODO 8: Luu metrics ra file outputs/report.json
        os.makedirs("outputs", exist_ok=True)
        with open("outputs/report.json", "w") as f:
            json.dump({"f1_score": f1, "accuracy": acc}, f)

        # TODO 9: Luu mo hinh ra file models/model.joblib
        os.makedirs("models", exist_ok=True)
        joblib.dump(model, "models/model.joblib")

    # TODO 10: Tra ve f1
    return f1


if __name__ == "__main__":
    with open("params.yaml") as f:
        params = yaml.safe_load(f)
    train(params)
```

**Giải thích ý nghĩa từng khối:**

| Khối | Ý nghĩa |
|---|---|
| `pd.read_csv(...)` | Nạp dữ liệu từ file CSV vào DataFrame |
| `drop(columns=["target"])` | Tách ma trận đặc trưng X (10 cột) khỏi vector nhãn y (cột target) |
| `with mlflow.start_run():` | Mở một "run" — mọi log_params/log_metric bên dưới đều thuộc run này; kết thúc block tự đóng run |
| `mlflow.log_params(params)` | Ghi siêu tham số để sau này biết run nào dùng tham số nào |
| `GradientBoostingClassifier(**params, random_state=42)` | `**params` bung dict thành keyword arguments; `random_state=42` đảm bảo chạy lại ra cùng kết quả (tính tái tạo) |
| `model.predict(X_eval)` | Dự đoán trên tập holdout — dữ liệu model chưa từng thấy |
| `f1_score(y_eval, preds)` | F1 của lớp dương. **Tuyệt đối không thêm `average=`** |
| `mlflow.sklearn.log_model(model, "model") | Lưu model vào artifact của run — có thể tải lại bất cứ lúc nào |
| `outputs/report.json` | **Hợp đồng giữa Bước 1 và Bước 2**: GitHub Actions đọc file này để lấy f1 cho quality gate |
| `models/model.joblib` | Model nhị phân hóa — sẽ được upload lên cloud storage và serve bởi FastAPI |
| `return f1` | Cho phép unit test (Bước 2) gọi hàm và kiểm tra giá trị trả về |

### 4.4 Chạy ít nhất 3 thí nghiệm

Sửa `params.yaml` giữa các lần chạy:

```bash
# Lan 1: mac dinh (100, 0.1, 3)
python src/train.py

# Sua params.yaml thanh: n_estimators: 50, learning_rate: 0.05, max_depth: 2
python src/train.py

# Sua params.yaml thanh: n_estimators: 200, learning_rate: 0.1, max_depth: 5
python src/train.py
```

Sau mỗi lần chạy kiểm tra 2 file đã sinh ra: `outputs/report.json` và `models/model.joblib`.

**Quan sát quan trọng:** accuracy gần như không đổi giữa các lần chạy (~0.85–0.87) trong khi f1_score biến động rõ rệt. Đây chính là bằng chứng thực nghiệm cho lý thuyết ở mục 2.3.

### 4.5 Phân tích trên MLflow UI

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Mở http://localhost:5000 rồi:

1. Nhấn **Columns** (góc phải bảng) → tick `f1_score`, `accuracy`, `n_estimators`, `learning_rate`, `max_depth`.
2. Sort theo `f1_score` giảm dần → tìm bộ tốt nhất.
3. Chọn nhiều run → **Compare** để xem biểu đồ so sánh.
4. Kiểm tra: run có accuracy cao nhất có trùng run có f1 cao nhất không? (Thường KHÔNG trùng — ghi nhận xét này vào báo cáo.)

📸 **Chụp màn hình `01-mlflow-ui.png`** (ít nhất 3 run, thấy rõ cả f1 và accuracy).

### 4.6 Checklist trước khi sang Bước 2

- [ ] `src/train.py` chạy không lỗi
- [ ] `outputs/report.json` tồn tại, chứa cả `f1_score` và `accuracy`
- [ ] `models/model.joblib` tồn tại
- [ ] MLflow UI có ≥ 3 run với tham số khác nhau
- [ ] `params.yaml` chứa bộ tốt nhất, **f1 ≥ 0.65** (nếu không, Bước 2 sẽ bị chặn ở Quality Gate!)
- [ ] Đã điền mục 1 của `nop-bai/bao-cao.md` (làm ngay, đừng để cuối cùng)

---

## 5. BƯỚC 2 - Pipeline CI/CD tự động

> File hướng dẫn gốc: `tasks/buoc-2.md`. Files cần sửa: `src/serve.py`, `tests/test_train.py`, `.github/workflows/cicd.yml`.

Hướng dẫn dưới dùng **GCP làm ví dụ**. Nếu dùng AWS/Azure, ánh xạ theo bảng:

| Khái niệm | GCP | AWS | Azure |
|---|---|---|---|
| Object Storage | GCS | S3 | Blob Storage |
| VM | Compute Engine | EC2 | Azure VM |
| CLI | `gcloud`/`gsutil` | `aws` | `az` |
| DVC extra | `dvc[gs]` | `dvc[s3]` | `dvc[azure]` |
| Credentials | Service Account JSON | Access Key | Connection String |

### 5.1 Tạo bucket lưu trữ (2.1)

```bash
export PROJECT=<YOUR_PROJECT>
export BUCKET=<BUCKET_NAME>       # ten duy nhat toan cau

gsutil mb -p $PROJECT -l us-central1 gs://$BUCKET
gcloud services enable storage.googleapis.com --project $PROJECT
```

**Ý nghĩa:** Bucket là "ổ đĩa chung" nơi cả DVC (dữ liệu) lẫn pipeline (model) đặt file. CI runner không có ổ đĩa riêng — nó tải mọi thứ từ đây về mỗi lần chạy.

### 5.2 Tạo Service Account (2.2)

```bash
gcloud iam service-accounts create income-lab-sa \
  --display-name "Income Lab SA" --project $PROJECT

gsutil iam ch \
  serviceAccount:income-lab-sa@$PROJECT.iam.gserviceaccount.com:roles/storage.objectAdmin \
  gs://$BUCKET

gcloud iam service-accounts keys create sa-key.json \
  --iam-account income-lab-sa@$PROJECT.iam.gserviceaccount.com
```

**Ý nghĩa:**
- Service Account = "tài khoản robot" để chương trình (DVC, CI runner) xác thực, thay vì dùng tài khoản cá nhân.
- Nguyên tắc **quyền tối thiểu**: cấp `roles/storage.objectAdmin` **chỉ trên bucket này** (đọc/ghi/xóa object) — KHÔNG dùng `roles/storage.admin` vì quyền đó xóa được cả bucket.
- `sa-key.json` là chìa khóa bí mật — đã có trong `.gitignore`, **tuyệt đối không commit**.

### 5.3 Cấu hình DVC (2.3)

```bash
dvc init

# Tro remote den cloud storage (GCP):
dvc remote add -d labstore gs://$BUCKET/dvc
dvc remote modify labstore credentialpath sa-key.json

# Theo doi 3 file du lieu bang DVC:
dvc add data/train_batch1.csv
dvc add data/holdout.csv
dvc add data/train_batch2.csv

# Commit CON TRO (.dvc), khong phai CSV:
git add data/*.dvc .gitignore .dvc/config
git commit -m "feat: track datasets with DVC"

# Day file that len cloud:
dvc push
```

**Ý nghĩa từng lệnh:**

| Lệnh | Ý nghĩa |
|---|---|
| `dvc init` | Khởi tạo thư mục `.dvc/` trong repo |
| `dvc remote add -d labstore ...` | Khai báo nơi lưu trữ xa; `-d` = đặt làm mặc định |
| `credentialpath sa-key.json` | DVC dùng key nào để xác thực khi push/pull |
| `dvc add <file>` | Di chuyển file vào vùng quản lý DVC, sinh file con trỏ `<file>.dvc` chứa hash MD5 + tự thêm file gốc vào `.gitignore` |
| `git add *.dvc` | Git chỉ quản lý con trỏ (nhẹ, vài trăm byte) — phiên bản hóa được mà không phình repo |
| `dvc push` | Đẩy nội dung thật lên bucket dưới prefix `dvc/` |

✅ **Kiểm tra:** mở Cloud Storage Console, thấy các file xuất hiện trong `gs://<bucket>/dvc/`. 📸 Đây là tư liệu cho ảnh `05-cloud-storage.png`.

### 5.4 Tạo VM (2.4)

```bash
gcloud compute instances create income-api \
  --zone=us-central1-a --machine-type=e2-small \
  --image-family=ubuntu-2204-lts --image-project=ubuntu-os-cloud \
  --tags=income-api --project $PROJECT

# Mo cong 8080 cho API:
gcloud compute firewall-rules create allow-income-api \
  --allow=tcp:8080 --target-tags=income-api --project $PROJECT

# Lay IP cong khai (luu lai):
gcloud compute instances describe income-api --zone=us-central1-a \
  --format='get(networkInterfaces[0].accessConfigs[0].natIP)'
```

**Ý nghĩa:** VM là máy chủ thật chạy API. Firewall mặc định chặn mọi cổng — rule trên chỉ mở tcp:8080 cho máy mang tag `income-api` (chỉ đúng con VM này, không mở cho cả project). `e2-small` đủ nhẹ cho gói free tier.

### 5.5 Cấu hình VM một lần thủ công (2.5)

```bash
gcloud compute ssh income-api --zone=us-central1-a
# Ben trong VM:
sudo apt update && sudo apt install -y python3-pip
pip3 install fastapi uvicorn scikit-learn joblib google-cloud-storage
mkdir -p ~/models ~/src
exit

# Copy key len VM (tu may ca nhan):
gcloud compute scp sa-key.json income-api:~/sa-key.json --zone=us-central1-a
```

**Ý nghĩa:** VM cần SDK Python để (a) chạy FastAPI, (b) tải model từ GCS bằng chính service account key vừa copy. Thư mục `~/models` là nơi `serve.py` lưu file model tải về.

### 5.6 Hoàn thành `src/serve.py` (2.6) — 8 TODO

Code hoàn chỉnh:

```python
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from google.cloud import storage
import joblib
import os

app = FastAPI()

ARTIFACT_BUCKET = os.environ["ARTIFACT_BUCKET"]
MODEL_KEY = "artifacts/current/model.joblib"
MODEL_PATH = os.path.expanduser("~/models/model.joblib")


def download_model():
    """Tai model tu cloud storage ve may khi server khoi dong."""
    client = storage.Client()                       # TODO 1: dung GOOGLE_APPLICATION_CREDENTIALS
    bucket = client.bucket(ARTIFACT_BUCKET)         # TODO 2
    blob = bucket.blob(MODEL_KEY)                   # TODO 3
    blob.download_to_filename(MODEL_PATH)           # TODO 4
    print("Model da duoc tai xuong tu cloud storage.")  # TODO 5


download_model()                 # chay 1 lan khi module duoc import
model = joblib.load(MODEL_PATH)


class ScoreRequest(BaseModel):
    features: list[float]


@app.get("/healthz")
def healthz():
    return {"status": "ok"}      # TODO 6


@app.post("/score")
def score(req: ScoreRequest):
    if len(req.features) != 10:  # TODO 7
        raise HTTPException(
            status_code=400,
            detail="Expected 10 features (adult income)",
        )
    pred = model.predict([req.features])            # TODO 8
    prediction = int(pred[0])
    label = "thu_nhap_cao" if prediction == 1 else "thu_nhap_thap"
    return {"prediction": prediction, "label": label}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8080)
```

**Giải thích thiết kế:**

| Thành phần | Ý nghĩa |
|---|---|
| `os.environ["ARTIFACT_BUCKET"]` | Tên bucket không hard-code trong code — truyền qua biến môi trường từ systemd, giúp cùng một code chạy ở mọi môi trường |
| `download_model()` gọi lúc import | Server luôn khởi động với model mới nhất có trên storage; mỗi lần restart service = tải model mới |
| `BaseModel` (pydantic) | Tự validate JSON đầu vào: thiếu/sai kiểu trường `features` → FastAPI tự trả lỗi 400 kèm thông báo rõ ràng |
| `/healthz` | Endpoint "mạch đập" — Release job gọi sau khi restart để xác nhận deploy thành công |
| Check `len == 10` | Model huấn luyện với đúng 10 đặc trưng; đầu vào sai số lượng sẽ gây lỗi khó hiểu, nên chặn sớm với HTTP 400 |
| `int(pred[0])` | numpy trả về kiểu `np.int64` — chuyển sang `int` Python để JSON serialize được |
| `host="0.0.0.0"` | Lắng nghe trên MỌI interface — nếu để `127.0.0.1` thì chỉ gọi được từ trong VM, curl từ máy bạn sẽ timeout |

Upload lên VM:

```bash
gcloud compute scp src/serve.py income-api:~/src/serve.py --zone=us-central1-a
```

### 5.7 Systemd service trên VM (2.7)

SSH vào VM rồi tạo file service (nhớ thay `<YOUR_BUCKET_NAME>`):

```bash
sudo tee /etc/systemd/system/income-api.service > /dev/null <<EOF
[Unit]
Description=Income Model Inference Server
After=network.target

[Service]
User=$USER
WorkingDirectory=/home/$USER
Environment="ARTIFACT_BUCKET=<YOUR_BUCKET_NAME>"
Environment="GOOGLE_APPLICATION_CREDENTIALS=/home/$USER/sa-key.json"
ExecStart=/usr/bin/python3 /home/$USER/src/serve.py
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl daemon-reload
sudo systemctl enable income-api
```

**Ý nghĩa:**

| Dòng | Ý nghĩa |
|---|---|
| `After=network.target` | Chờ mạng sẵn sàng mới start (server cần mạng để tải model) |
| `Environment=...` | Tiêm 2 biến môi trường: tên bucket + đường dẫn key xác thực GCS |
| `Restart=always` + `RestartSec=5` | Service crash → tự sống lại sau 5 giây |
| `enable` | Tự start khi VM reboot |
| `daemon-reload` | Bắt systemd đọc lại file cấu hình vừa tạo |

⚠️ **Chưa start service lúc này** — model chưa tồn tại trên storage cho đến khi pipeline chạy lần đầu. Nếu start sớm, `serve.py` sẽ crash khi download_model() không tìm thấy file.

### 5.8 SSH key cho GitHub Actions (2.8)

```bash
# Chay tren MAY CA NHAN:
ssh-keygen -t ed25519 -f ~/.ssh/income_deploy -N "" -C "github-actions-deploy"

# Them public key vao danh sach tin cay cua VM:
gcloud compute ssh income-api --zone=us-central1-a \
  --command "echo '$(cat ~/.ssh/income_deploy.pub)' >> ~/.ssh/authorized_keys"
```

**Ý nghĩa:** GitHub Actions cần SSH vào VM để restart service. Thay vì dùng mật khẩu, ta tạo cặp khóa ed25519: private key (`income_deploy`) đưa vào GitHub Secrets, public key (`.pub`) đặt trên VM. VM chỉ chấp nhận ai giữ private key.

### 5.9 Thêm 5 GitHub Secrets (2.9)

Repo GitHub → **Settings > Secrets and variables > Actions > New repository secret**:

| Secret | Giá trị |
|---|---|
| `STORAGE_CREDENTIALS` | Toàn bộ nội dung `sa-key.json` (JSON) |
| `ARTIFACT_BUCKET` | Tên bucket |
| `SERVER_HOST` | IP công khai của VM |
| `SERVER_USER` | Tên user trên VM (`echo $USER` trong SSH session) |
| `SERVER_SSH_KEY` | Toàn bộ nội dung private key `~/.ssh/income_deploy` (bắt đầu bằng `-----BEGIN OPENSSH PRIVATE KEY-----`) |

⚠️ Không có khoảng trắng thừa đầu/cuối khi dán. Secrets được mã hóa — không ai xem lại được sau khi lưu, chỉ ghi đè.

### 5.10 Hoàn thành `tests/test_train.py` (2.10) — 9 TODO

```python
import os
import json
import numpy as np
import pandas as pd
from src.train import train


FEATURE_NAMES = [
    "age", "workclass", "education_num", "marital_status", "occupation",
    "relationship", "sex", "capital_gain", "capital_loss", "hours_per_week",
]


def _make_temp_data(tmp_path):
    rng = np.random.default_rng(0)
    n = 200

    # TODO 1: Mang X kich thuoc (n, 10), gia tri [0, 1)
    X = rng.random((n, len(FEATURE_NAMES)))

    # TODO 2: Mang y n phan tu nguyen trong [0, 2)  <- can tren la 2 vi chi co 2 lop!
    y = rng.integers(0, 2, size=n)

    # TODO 3: DataFrame + cot target
    df = pd.DataFrame(X, columns=FEATURE_NAMES)
    df["target"] = y

    # TODO 4: 160 dong dau = train, 40 dong cuoi = holdout
    train_path = str(tmp_path / "train.csv")
    eval_path = str(tmp_path / "holdout.csv")
    df.iloc[:160].to_csv(train_path, index=False)
    df.iloc[160:].to_csv(eval_path, index=False)

    # TODO 5
    return train_path, eval_path


def test_train_returns_float(tmp_path):
    train_path, eval_path = _make_temp_data(tmp_path)

    # TODO 6: Goi train() voi sieu tham so NHO de test chay nhanh
    f1 = train(
        {"n_estimators": 10, "learning_rate": 0.1, "max_depth": 2},
        data_path=train_path,
        eval_path=eval_path,
    )

    # TODO 7
    assert isinstance(f1, float)
    assert 0.0 <= f1 <= 1.0


def test_report_file_created(tmp_path):
    train_path, eval_path = _make_temp_data(tmp_path)
    train(
        {"n_estimators": 10, "learning_rate": 0.1, "max_depth": 2},
        data_path=train_path,
        eval_path=eval_path,
    )

    # TODO 8
    assert os.path.exists("outputs/report.json")
    with open("outputs/report.json") as f:
        report = json.load(f)
    assert "f1_score" in report
    assert "accuracy" in report


def test_model_file_created(tmp_path):
    train_path, eval_path = _make_temp_data(tmp_path)
    train(
        {"n_estimators": 10, "learning_rate": 0.1, "max_depth": 2},
        data_path=train_path,
        eval_path=eval_path,
    )

    # TODO 9
    assert os.path.exists("models/model.joblib")
```

**Ý nghĩa thiết kế của bộ test:**

- **Dùng dữ liệu ảo trong bộ nhớ** (200 dòng random) thay vì CSV thật → test chạy được trên CI mà **không cần `dvc pull` hay xác thực cloud**. Đây là lý do Job 1 tách riêng khỏi Job 2.
- `tmp_path` là fixture của pytest: thư mục tạm tự xóa sau test, các test không dính bẩn vào nhau.
- `rng.integers(0, 2, ...)`: cận trên kiểu "end-exclusive" — `2` nghĩa là chỉ nhận giá trị {0, 1}. Nhầm thành `3` sẽ tạo nhãn 2 không tồn tại trong bài toán → `f1_score` lỗi.
- Siêu tham số nhỏ (10 cây) → test chạy trong vài giây thay vì vài phút.
- Test kiểm tra **hợp đồng đầu ra** của `train()`: trả về float ∈ [0,1], sinh `report.json` đúng schema, sinh `model.joblib` — đúng những thứ pipeline phía sau phụ thuộc.

Chạy thử cục bộ:

```bash
pytest tests/ -v
```

Ba test phải PASS hết trước khi tiếp tục.

### 5.11 Hoàn thành `.github/workflows/cicd.yml` (2.11) — 8 TODO

Code hoàn chỉnh (chỉ hiển thị các chỗ cần điền, phần còn lại giữ nguyên):

```yaml
name: Income Model CI/CD

on:
  push:
    branches: [main]
    paths:
      - 'data/**.dvc'
      - 'src/**.py'
      - 'params.yaml'
  workflow_dispatch:

jobs:

  unit-test:
    name: Unit Test
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.10"
      - name: Install dependencies
        run: pip install -r requirements.txt
      - name: Run unit tests
        run: pytest tests/ -v                    # TODO 1


  train:
    name: Train
    needs: unit-test
    runs-on: ubuntu-latest
    outputs:
      f1: ${{ steps.read_report.outputs.f1 }}
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.10"
      - name: Install dependencies
        run: pip install -r requirements.txt

      - name: Authenticate to Cloud Storage
        run: |                                   # TODO 2
          echo '${{ secrets.STORAGE_CREDENTIALS }}' > /tmp/sa-key.json
          echo "GOOGLE_APPLICATION_CREDENTIALS=/tmp/sa-key.json" >> $GITHUB_ENV

      - name: Pull data with DVC
        run: dvc pull data/train_batch1.csv data/holdout.csv   # TODO 3

      - name: Train model
        run: python src/train.py

      - name: Read report
        id: read_report
        run: |                                   # TODO 4
          F1=$(python -c "import json; d=json.load(open('outputs/report.json')); print(d['f1_score'])")
          echo "f1=$F1" >> $GITHUB_OUTPUT

      - name: Upload model to Cloud Storage
        run: |                                   # TODO 5
          python - <<'PYEOF'
          import os
          from google.cloud import storage
          client = storage.Client()
          bucket = client.bucket(os.environ["ARTIFACT_BUCKET"])
          blob = bucket.blob("artifacts/current/model.joblib")
          blob.upload_from_filename("models/model.joblib")
          print("Uploaded model to artifacts/current/model.joblib")
          PYEOF

      - name: Save report as artifact
        uses: actions/upload-artifact@v4
        with:
          name: report
          path: outputs/report.json


  quality-gate:
    name: Quality Gate
    needs: train
    runs-on: ubuntu-latest
    steps:
      - name: Check quality gate
        run: |                                   # TODO 6
          python - <<'PYEOF'
          f1 = float("${{ needs.train.outputs.f1 }}")
          if f1 < 0.65:
              raise SystemExit(f"FAILED: f1_score {f1:.4f} < 0.65. Huy trien khai.")
          print(f"PASSED: f1_score {f1:.4f} >= 0.65. Dang trien khai model.")
          PYEOF


  release:
    name: Release
    needs: quality-gate
    runs-on: ubuntu-latest
    steps:
      - name: SSH deploy to VM
        uses: appleboy/ssh-action@v1.0.3
        with:
          host: ${{ secrets.SERVER_HOST }}
          username: ${{ secrets.SERVER_USER }}
          key: ${{ secrets.SERVER_SSH_KEY }}
          script: |                              # TODO 7 + 8
            sudo systemctl restart income-api
            sleep 5
            curl -sf http://localhost:8080/healthz && echo "Health check passed." || exit 1
```

**Giải thích ý nghĩa từng job — đây là trái tim của bài lab:**

#### Job 1 — Unit Test
- Chạy pytest trên dữ liệu ảo → xác minh code logic đúng **trước** khi tốn thời gian/tiền bạc huấn luyện.
- Không cần cloud credentials → fail nhanh nếu code hỏng, không lộ secret không cần thiết.

#### Job 2 — Train
- `needs: unit-test` → chỉ chạy khi Job 1 xanh. Đây là cách YAML diễn đạt **dependency giữa các job**.
- **Authenticate**: ghi secret ra file `/tmp/sa-key.json` rồi export `GOOGLE_APPLICATION_CREDENTIALS` qua `$GITHUB_ENV` — từ bước này mọi tiến trình con (dvc, python) tự động nhận biến này để xác thực.
- **dvc pull**: tải đúng 2 file cần dùng (`train_batch1.csv`, `holdout.csv`) từ bucket — không pull `train_batch2.csv` vì Bước 2 chưa cần.
- **Read report**: đọc f1 từ `report.json` và ghi vào `$GITHUB_OUTPUT` → biến thành **output của job** để job khác đọc được (job khác không thấy file trên runner này vì mỗi job chạy trên máy ảo riêng!).
- **Upload model**: đẩy `model.joblib` lên đúng đường dẫn `artifacts/current/model.joblib` — đường dẫn này khớp với `MODEL_KEY` trong `serve.py`. Đặt tên `current` = "phiên bản đang phục vụ".
- **upload-artifact**: lưu `report.json` vào tab Actions để bạn tải về so sánh Bước 2 vs Bước 3.

#### Job 3 — Quality Gate
- Đọc output `f1` của job Train, so với ngưỡng 0.65.
- `raise SystemExit(...)` → tiến trình thoát mã ≠ 0 → job FAIL → Job 4 không bao giờ chạy.
- ⚠️ **Bug kinh điển**: outputs của GitHub Actions là **chuỗi** — bắt buộc `float()` trước khi so sánh, nếu không `"0.7" < 0.65` sẽ ném TypeError hoặc so sánh sai.

#### Job 4 — Release
- `appleboy/ssh-action` = action cộng đồng giúp SSH vào VM bằng 3 secrets đã tạo.
- Script trên VM: restart service (→ `serve.py` chạy lại → **tự tải model mới nhất** từ storage) → chờ 5 giây → curl healthz.
- `curl -sf`: `-s` im lặng, `-f` trả exit code ≠ 0 nếu HTTP status ≥ 400 → `|| exit 1` khiến job FAIL nếu server không sống dậy được. Deploy thất bại phải lộ diện ngay, không âm thầm.

#### Trigger (`on:`)
```yaml
paths:
  - 'data/**.dvc'    # <- thay doi DU LIEU (Buoc 3)
  - 'src/**.py'      # <- thay doi CODE
  - 'params.yaml'    # <- thay doi SIEU THAM SO
```
Pipeline chỉ chạy khi những file "có ý nghĩa" thay đổi — commit sửa README sẽ không lãng phí tài nguyên huấn luyện. `workflow_dispatch` cho phép bấm chạy tay từ tab Actions (hữu ích khi debug).

### 5.12 Lần chạy pipeline đầu tiên (2.12)

```bash
touch src/__init__.py tests/__init__.py   # neu chua co - giup Python import duoc module

git add .
git commit -m "feat: add CI/CD pipeline, tests, and serving API"
git push origin main
```

Theo dõi tab **Actions**. Khi cả 4 job xanh:

```bash
# Khoi dong service tren VM (lan dau tien):
gcloud compute ssh income-api --zone=us-central1-a \
  --command "sudo systemctl start income-api"

# Thu nghiem API tu may ca nhan:
VM_IP=<YOUR_VM_IP>

curl http://$VM_IP:8080/healthz
# {"status":"ok"}

curl -X POST http://$VM_IP:8080/score \
  -H "Content-Type: application/json" \
  -d '{"features": [60, 2, 5, 2, 4, 0, 1, 0, 0, 45]}'
# {"prediction":0,"label":"thu_nhap_thap"}

curl -X POST http://$VM_IP:8080/score \
  -H "Content-Type: application/json" \
  -d '{"features": [28, 2, 14, 2, 11, 0, 1, 0, 0, 45]}'
# {"prediction":1,"label":"thu_nhap_cao"}
```

**Giải mã payload** (theo bảng encoding alphabetical trong README):
- Mẫu 1: 60 tuổi, Private(2), 5 năm học, Married-civ-spouse(2), Farming-fishing(4), Husband(0), Nam(1), 0 gain, 0 loss, 45 giờ/tuần → thu nhập thấp.
- Mẫu 2: 28 tuổi, Private(2), 14 năm học (thạc sĩ), Married(2), Sales(11), Husband(0), Nam(1) → thu nhập cao. Model đổi nhãn khi học vấn tăng — dấu hiệu model học có nghĩa.

📸 **Chụp 3 ảnh**: `02-actions-buoc-2.png` (4 jobs xanh), `04-curl-api.png` (2 lệnh curl + IP VM), `05-cloud-storage.png` (bucket có `dvc/` + `artifacts/current/model.joblib`).

### 5.13 Checklist Bước 2

- [ ] 4 jobs Actions đều xanh
- [ ] `curl /healthz` → `{"status": "ok"}`
- [ ] `curl /score` → dự đoán hợp lệ
- [ ] Bucket có `dvc/` và `artifacts/current/model.joblib`
- [ ] 3 ảnh chụp màn hình đã lưu đúng tên

---

## 6. BƯỚC 3 - Huấn luyện liên tục khi có dữ liệu mới

> File hướng dẫn gốc: `tasks/buoc-3.md`. Không cần viết code mới — chỉ thao tác dữ liệu.

### 6.1 Cơ chế kích hoạt (hiểu trước khi làm)

Nhìn lại trigger trong `cicd.yml`: pipeline chạy khi `data/**.dvc` thay đổi. Khi bạn ghép thêm batch2 vào batch1, nội dung CSV đổi → hash MD5 đổi → file `train_batch1.csv.dvc` đổi → **commit file .dvc chính là nút bấm kích hoạt pipeline**.

### 6.2 Thực hiện theo đúng thứ tự

```bash
# 1. Ghep du lieu moi: 22361 -> 44722 mau
python append_batch.py

# 2. Bao DVC biet file da doi (cap nhat con tro .dvc)
dvc add data/train_batch1.csv

# 3. Commit CON TRO, khong phai CSV
git add data/train_batch1.csv.dvc
git commit -m "data: bổ sung 22361 mẫu dữ liệu mới (train_batch2)"

# 4. Day du lieu moi len cloud TRUOC
dvc push

# 5. Push git — KICH HOAT pipeline
git push origin main
```

⭐ **Vì sao `dvc push` PHẢI trước `git push`?** Ngay khi `git push` xong, Actions bắt đầu chạy và gọi `dvc pull`. Nếu dữ liệu chưa có trên bucket, pull thất bại → pipeline đỏ oan uổng. Dữ liệu phải đến nơi trước code.

### 6.3 Theo dõi và xác nhận

Tab **Actions** → pipeline tự bật trong vài giây, commit message hiển thị đúng commit dữ liệu của bạn (chứng minh trigger bởi dữ liệu, không phải code). Cả 4 job chạy lại như Bước 2 nhưng lần này Train pull **44.722 mẫu**.

Sau khi xanh:

```bash
curl http://$VM_IP:8080/healthz
curl -X POST http://$VM_IP:8080/score \
  -H "Content-Type: application/json" \
  -d '{"features": [28, 2, 14, 2, 11, 0, 1, 0, 0, 45]}'
```

Model mới đang được phục vụ — **không một thao tác thủ công nào** ngoài `git push`.

📸 **Chụp `03-actions-buoc-3.png`** — phải thấy rõ commit message là commit dữ liệu.

### 6.4 So sánh Bước 2 vs Bước 3 (viết vào báo cáo)

Tải `report.json` từ artifacts của 2 lần chạy, điền bảng:

| | f1_score | accuracy |
|---|---|---|
| Bước 2 (22.361 mẫu) | ? | ? |
| Bước 3 (44.722 mẫu) | ? | ? |

**Kỳ vọng trung thực:** hai nửa dữ liệu chia ngẫu nhiên từ cùng nguồn → cùng phân phối → gấp đôi dữ liệu thường chỉ làm f1 dao động ±0.01, thậm chí giảm nhẹ. Model đã học gần hết từ batch đầu. Câu trả lời "f1 giảm 0.01 vì dữ liệu mới không mang thông tin mới" được chấm điểm CAO HƠN kết luận sai "thêm dữ liệu luôn tốt hơn". Điều được kiểm chứng ở Bước 3 là **quy trình tự động chạy đúng**, không phải chỉ số đẹp hơn.

---

## 7. Nộp bài

Chỉ nộp **một thứ**: URL repo GitHub public trên https://codelabs.vlearn.dev.

Checklist cuối:

- [ ] Repo **public** — thử mở link ở tab ẩn danh
- [ ] `nop-bai/anh-chup-man-hinh/` đủ 5 ảnh đúng tên, đúng thứ tự:

| Ảnh | Nội dung | Rubric |
|---|---|---|
| `01-mlflow-ui.png` | ≥3 run, thấy f1 + accuracy + params | 20đ |
| `02-actions-buoc-2.png` | 4 jobs xanh (Bước 2) | 16đ |
| `03-actions-buoc-3.png` | Run do commit dữ liệu kích hoạt | 12đ |
| `04-curl-api.png` | 2 lệnh curl + IP VM | 12đ |
| `05-cloud-storage.png` | `dvc/` + `artifacts/current/model.joblib` | 12đ |

- [ ] `nop-bai/bao-cao.md` điền đủ 4 mục, ≤ 1 trang A4 (~450–550 từ), xóa hết chú thích HTML
- [ ] **Không ảnh nào lộ** `sa-key.json`, secrets, access key (che trước khi commit)
- [ ] Mỗi ảnh < 1 MB
- [ ] `git push` toàn bộ `nop-bai/`

---

## 8. Bonus (tối đa +20 điểm)

| Bonus | Ý tưởng cốt lõi | Gợi ý triển khai |
|---|---|---|
| 1. DagsHub (4đ) | MLflow tracking trên cloud, xem từ xa | Tạo repo dagshub.com, connect GitHub; set secrets `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME`, `MLFLOW_TRACKING_PASSWORD`; sửa bước Train trong `cicd.yml` export 3 biến này trước `python src/train.py` |
| 2. Ngưỡng quyết định (4đ) | 0.5 hiếm khi tối ưu với dữ liệu lệch | Trong `train.py`: `probs = model.predict_proba(X_eval)[:, 1]`; quét threshold 0.1→0.9 bước 0.05, tính `f1_score(y_eval, (probs >= t).astype(int))`; log `best_threshold` + `best_f1` lên MLflow và `report.json`; so sánh với f1@0.5 |
| 3. Precision/Recall (4đ) | Hiểu model sai ở đâu | Thêm step trong job Train: tính `confusion_matrix`, `precision_score`, `recall_score` per-class → ghi `outputs/detail.txt`; dùng `actions/upload-artifact` lưu kèm report. Nghĩ: bỏ sót người giàu (recall thấp) hay gán nhầm người nghèo (precision thấp) tốn kém hơn? |
| 4. Rollback an toàn (4đ) | Không deploy model tệ hơn model đang chạy | Trước release: tải `report.json` cũ từ bucket (nếu có); so sánh f1 mới vs cũ; chỉ deploy khi mới ≥ cũ; in kết quả so sánh vào log |
| 5. Data drift alert (4đ) | Phát hiện phân phối dữ liệu lệch | Step đầu job Train: tính `df["target"].mean()`; nếu lệch > 5 điểm % so với 24.8% → in cảnh báo to vào log; ghi tỷ lệ vào `report.json` |

Thêm ảnh bonus với tiền tố `06-` trở đi, mô tả 1 dòng trong mục 5 của `bao-cao.md`.

---

## 9. Xử lý sự cố tổng hợp

| Triệu chứng | Nguyên nhân | Cách xử lý |
|---|---|---|
| `dvc push` lỗi xác thực | Sai/thiếu credentialpath | `cat .dvc/config` — thiếu thì chạy `dvc remote modify labstore credentialpath sa-key.json` |
| Actions `dvc pull` fail | Secret `STORAGE_CREDENTIALS` sai/không phải JSON đầy đủ | Mở Settings > Secrets, dán lại toàn bộ nội dung file |
| Quality Gate luôn đỏ dù accuracy cao | f1 thấp thật — model bỏ sót lớp dương | (1) Kiểm tra không lỡ dùng `average="weighted"`; (2) quay lại Bước 1 chọn bộ tham số mạnh hơn (learning_rate/max_depth quá nhỏ → f1 dưới ngưỡng) |
| Release fail dù f1 ổn | Outputs là chuỗi | Phải `float("${{ needs.train.outputs.f1 }}")` trước khi so sánh |
| Service VM không start | Thiếu env/key/model | `sudo journalctl -u income-api -n 50`; kiểm tra ARTIFACT_BUCKET, sa-key.json trên VM, và model đã có trên bucket CHƯA (service chỉ start được sau pipeline đầu tiên) |
| Pipeline Bước 3 không kích hoạt | Commit nhầm CSV thay vì .dvc | `git log --name-only -1` phải thấy `data/train_batch1.csv.dvc`; nếu thấy CSV → thêm vào .gitignore, `dvc add` lại, commit lại |
| `dvc push` Bước 3 lỗi | Mất biến môi trường credentials | `export GOOGLE_APPLICATION_CREDENTIALS=sa-key.json` rồi push lại |
| curl từ máy không tới VM | Firewall chưa mở / service chết | Kiểm tra rule allow tcp:8080 với tag đúng; `systemctl status income-api` trên VM |

---

## Phụ lục: Thứ tự công việc tóm tắt (cheat sheet)

```
NGÀY 1 — Bước 1 (cục bộ, ~1 giờ):
  prepare_data.py → viết train.py → chạy 3 thí nghiệm → MLflow UI →
  chọn params tốt nhất (f1>=0.65) → chụp 01 → điền mục 1 báo cáo

NGÀY 2 — Bước 2 (~2-3 giờ):
  Bucket → SA key → dvc init/add/push → tạo VM + firewall →
  cấu hình VM + systemd → SSH key → 5 Secrets →
  viết serve.py + test_train.py + cicd.yml → pytest local PASS →
  push → 4 jobs xanh → start service → curl OK →
  chụp 02, 04, 05

NGÀY 3 — Bước 3 (~30 phút):
  append_batch.py → dvc add → commit .dvc → dvc push → git push →
  4 jobs xanh → curl OK → chụp 03 → điền mục 4 báo cáo →
  hoàn thiện nop-bai/ → push → nộp link
```

Chúc bạn hoàn thành lab tốt! 🚀
