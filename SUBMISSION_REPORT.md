# Báo cáo nộp bài — Day21-track2-2A202601979-PhamDinhMinh

- Học viên: Phạm Đình Minh
- MSV: 2A202601979

## 1. Siêu tham số và kết quả MLflow

Bộ tham số được chọn cho phiên bản hiện tại:

```yaml
n_estimators: 500
max_depth: null
min_samples_split: 2
criterion: entropy
max_features: 1.0
random_state: 42
```

`max_features: 1.0` cho phép Random Forest sử dụng toàn bộ 12 đặc trưng ở mỗi lần tách. Các lần chạy được ghi vào experiment `wine-quality`, đều log `accuracy` và `f1_score`.

| Phiên bản dữ liệu | Accuracy | F1 weighted | Ghi chú |
|---|---:|---:|---|
| 2.998 mẫu | 0.6820 | 0.6806 | Bộ chạy entropy, 500 cây, cấu hình gốc |
| 2.998 mẫu | 0.6860 | 0.6841 | Cấu hình RF tốt nhất đã dò được trong nhóm thử nghiệm |
| 5.996 mẫu | 0.7660 | 0.7653 | Cấu hình hiện tại, vượt eval gate 0.70 |

Kết luận kỹ thuật: phiên bản 5.996 mẫu đạt gate và tạo được artifact cuối. Với đúng bộ dữ liệu 2.998 mẫu hiện có, các cấu hình Random Forest đã kiểm tra chưa đạt 0.70; vì vậy eval gate sẽ chặn deploy ở lần chạy đầu, đúng với cơ chế bảo vệ chất lượng của pipeline.

## 2. Huấn luyện liên tục

`add_new_data.py` ghép thêm 2.998 mẫu vào `train_phase1.csv`, cập nhật con trỏ DVC lên 5.996 mẫu. Workflow theo dõi thay đổi của `data/**/*.dvc`, chạy theo thứ tự Test → Train → Eval → Deploy và chỉ cho phép Deploy khi accuracy đạt tối thiểu 0.70.

Kết quả kiểm tra cục bộ phiên bản 5.996 mẫu:

- Accuracy: `0.7660`
- F1 weighted: `0.7653`
- Eval gate: PASS
- Artifact: `models/model.pkl`, `outputs/metrics.json`

## 3. Khó khăn và cách xử lý

- MLflow dùng SQLite local để ghi và so sánh các lần chạy.
- DVC chỉ theo dõi file `.dvc`; các CSV được loại khỏi Git.
- DVC remote đã được cấu hình tại `gs://day21-track2-2a202601979-pham-dinh-minh/dvc` và `dvc push` đã đồng bộ 3 object dữ liệu.
- Model và metrics đã được upload tại `models/latest/model.pkl` và `models/latest/metrics.json`.
- Workflow chuyển accuracy sang `float` trước khi kiểm tra gate.
- API FastAPI có `/health`, `/predict`, kiểm tra đủ 12 đặc trưng và hỗ trợ tải model local/offline.
- Bộ kiểm tra offline xác nhận DVC status, unit tests, workflow, eval gate và API.

## 4. Trạng thái bằng chứng nộp bài

Đã xác nhận trong workspace:

- Identity và tên dự án.
- URL repo GitHub public: https://github.com/minhphamMt/Day21-track2-2A202601979-PhamDinhMinh
- MLflow local có nhiều hơn 3 runs với siêu tham số khác nhau.
- Ba unit tests passed.
- DVC pointers và kích thước dữ liệu hợp lệ.
- DVC remote và Cloud Storage đã được kiểm tra: `dvc status --cloud` báo `Cache and remote 'myremote' are in sync`.
- GitHub Actions đã chạy thật; Test, Train và Eval đều xanh trong run [32470179060](https://github.com/minhphamMt/Day21-track2-2A202601979-PhamDinhMinh/actions/runs/32470179060).
- Offline `/health` và `/predict` hoạt động.

Cần bổ sung để hoàn tất minh chứng CI/CD:

- Ảnh MLflow UI.
- Ảnh GitHub Actions cho các lần chạy thật.
- Ảnh Cloud Storage với `dvc/` và `models/latest/model.pkl` (đã có object thật, còn thiếu ảnh chụp màn hình).
- Ảnh curl từ VM thật.

Lưu ý: Deploy trong run trên chưa chạy vì project chưa có VM; API đã được kiểm chứng offline. Không tạo VM theo phạm vi thực hiện đã thống nhất.
