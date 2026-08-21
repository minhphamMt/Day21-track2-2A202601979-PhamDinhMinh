# Báo cáo nộp bài — Day21-track2-2A202601979-PhamDinhMinh

- Học viên: Phạm Đình Minh
- MSV: 2A202601979

## 1. Siêu tham số và kết quả MLflow

Các lần chạy được ghi trong experiment `wine-quality`:

| `n_estimators` | `max_depth` | `min_samples_split` | `criterion` | Accuracy | F1 weighted |
|---:|---:|---:|---|---:|---:|
| 100 | 5 | 2 | gini | 0.5640 | 0.5534 |
| 50 | 3 | 2 | gini | 0.5580 | 0.5185 |
| 200 | 10 | 5 | gini | 0.6440 | 0.6417 |
| 500 | None | 2 | entropy | 0.6820 | 0.6806 |

Bộ được chọn là `500 / None / 2 / entropy` vì cho kết quả cao nhất trên held-out `eval.csv` mà vẫn dùng `RandomForestClassifier` và `random_state=42` để bảo đảm tái lập.

## 2. Huấn luyện liên tục

| Phiên bản dữ liệu | Accuracy | F1 weighted |
|---|---:|---:|
| 2.998 mẫu (`train_phase1.csv`) | 0.6820 | 0.6806 |
| 5.996 mẫu sau commit dữ liệu | 0.7580 | 0.7571 |

Commit cập nhật `data/train_phase1.csv.dvc` kích hoạt lại workflow. Eval gate dùng ngưỡng `0.70`; phiên bản 5.996 mẫu vượt ngưỡng và được phép deploy.

## 3. Khó khăn và cách xử lý

- MLflow được cấu hình với SQLite local để so sánh các lần chạy.
- DVC chỉ commit file `.dvc`; dữ liệu thật được lưu trên Cloud Storage.
- Workflow chuyển output accuracy thành `float` trước khi kiểm tra eval gate, tránh lỗi so sánh chuỗi với số.
- API FastAPI tải `models/latest/model.pkl` khi khởi động, kiểm tra đủ 12 đặc trưng và cung cấp `/health` cùng `/predict`.

## 4. Bằng chứng cần đính kèm

- URL repo GitHub public: `<điền URL repo>`
- Ảnh MLflow UI có ít nhất 3 runs.
- Ảnh GitHub Actions cho Test → Train → Eval → Deploy.
- Ảnh `/health`, `/predict` và Cloud Storage (`dvc/`, `models/latest/model.pkl`).
