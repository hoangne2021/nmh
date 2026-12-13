# Dự án 2 – Phân loại mẫu khối u vú bằng SVM

FastAPI nạp Pipeline gồm StandardScaler và SVC với kernel RBF. Ứng dụng minh họa trên bộ dữ liệu Breast Cancer Wisconsin (Diagnostic) của scikit-learn. Chỉ phục vụ học tập. Không nhập dữ liệu bệnh nhân, không dùng để chẩn đoán hay điều trị.

## Chạy trong thư mục da2-svm

Cần Python 3.12. Trên Mac có thể chạy `bash run_mac.command` hoặc dùng các lệnh dưới đây.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m pytest -q
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Mở http://127.0.0.1:8000/ trong trình duyệt hoặc /docs để xem Swagger UI. API cũng có /health, /metadata, /cases và POST /predict. Mở Terminal thứ hai ở cùng thư mục để kiểm tra.

```bash
source .venv/bin/activate
python scripts/smoke.py http://127.0.0.1:8000
```

## Triển khai riêng trên Render

Kết nối kho hoangne2021/nmh nhánh main và chọn đường dẫn Blueprint `da2-svm/render.yaml`. Khi tạo Web Service thủ công, đặt Root Directory là `da2-svm`, chọn Python, gói Free và Health Check Path là `/health`. Dùng các lệnh sau tương ứng với Build Command và Start Command.

```bash
python -m pip install --no-cache-dir -r requirements.txt
python -m uvicorn app.main:app --host 0.0.0.0 --port $PORT --workers 1
```

Khi dịch vụ báo Live, chạy `python scripts/smoke.py URL_GOC` trong môi trường phát triển với URL gốc Render thực tế. Mở thử URL bằng trình duyệt chưa đăng nhập.

## Tái lập kết quả

Chạy `python scripts/train.py` để huấn luyện lại và ghi đè các tệp mô hình trong artifacts. Phiên bản cung cấp dùng 455 mẫu để chọn 16 cấu hình qua 5 phần kiểm định, giữ 114 mẫu để kiểm tra. Với C = 10 và gamma = 0,01, kết quả đúng 111/114 mẫu, độ nhạy 41/42, độ đặc hiệu 70/72. Dùng `python -m pip install -r requirements-plots.txt` và `python scripts/plots.py` để tạo lại biểu đồ.

Các mẫu #501 và #495 minh họa hai dự đoán đúng. Mẫu #73 là một âm tính giả. Tab Thử API cho phép loại trường mean radius và xem mã 422. Chỉ tải mô hình joblib có nguồn đáng tin cậy.

Dữ liệu do W. Wolberg, W. Street và O. Mangasarian cung cấp qua [UCI](https://doi.org/10.24432/C5DW2B) và [scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html). Các giá trị giới hạn trên giao diện phản ánh phạm vi quan sát của bộ dữ liệu.
