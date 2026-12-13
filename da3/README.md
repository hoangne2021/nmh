# AirScope • DA3

Dự báo nồng độ PM2.5 trước một giờ cho 12 trạm tại Bắc Kinh. [Mở bản demo công khai](https://da3-beijing-air-nmh.kh-ng-gian-l-9174.chatgpt.site). Đây là luồng phát lại lịch sử, không phải số đo ngoài trời hôm nay.

## Chạy FastAPI

Dùng Python 3.12, một tiến trình. Chạy từ thư mục da3 trên macOS hoặc Linux.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Mở http://127.0.0.1:8000/ hoặc http://127.0.0.1:8000/docs. Trên Windows, kích hoạt bằng `.venv\Scripts\Activate.ps1`. Muốn chỉ phát mẫu, đặt OFFLINE=1. Mặc định hệ thống dùng OBSERVATION_HTTP_URL=https://beijing-observation-simulator.onrender.com và OBSERVATION_WS_URL=wss://beijing-observation-simulator.onrender.com. Chỉ đặt URL gốc, không thêm đường dẫn API.

## Huấn luyện và kiểm tra

```bash
python -m pip install -r requirements-train.txt
python -m training.train
python -m training.export
python -m pytest -q
```

Lệnh train tải ZIP UCI và kiểm tra SHA-256 hoặc nhận đường dẫn ZIP gốc sau tên module. Huấn luyện có thể mất nhiều phút và cần nhiều RAM hơn dự báo. Lệnh export cập nhật static/data.js từ 192 giờ gốc, trong đó 24 giờ đầu để tạo đặc trưng. Chạy `python -m training.export ../dist` để tạo bản web độc lập có suy luận JavaScript qua WebSocket. Phục vụ dist ở gốc tên miền. Không cần huấn luyện lại khi chạy server.

- app/features.py định nghĩa 52 cột và cách tạo biến. Mọi độ trễ và thống kê đều lùi ít nhất một giờ. Trung bình mạng tại cùng thời điểm chỉ dùng số đo đã có.
- training/train.py học mức tăng giảm. Hệ thống điền đầu vào theo từng trạm tối đa 3 giờ về trước. Loại hàng thiếu PM2.5 hiện tại, nhãn hoặc đặc trưng còn thiếu. Chia theo thời điểm nhãn.
- Chọn Stacking bằng RMSE kiểm định 14,978. Kiểm thử 49.095 mẫu có MAE 9,810, RMSE 19,267 µg/m³ và R² 0,9623. Sai số từng trạm và từng phương pháp nằm trong artifacts/metrics.json.
- artifacts/model.joblib chứa ba mô hình cơ sở, hồi quy Ridge, danh sách cột và chỉ số mô hình được chọn. Chỉ nạp tệp do chính bạn kiểm soát. SHA-256 kiểm tra tính toàn vẹn, không thay thế kiểm tra nguồn.
- app/main.py lấy bù lịch sử qua HTTP, kết nối WebSocket, loại trùng theo phiên và số thứ tự, xóa chuỗi đứt quãng. Bộ đệm RAM giữ tối đa 76 mốc. Mỗi lần khởi động lại sẽ nạp lại dữ liệu.
- Bản web độc lập nhận WebSocket trực tiếp. Khi chưa đủ 25 mốc, mất mạng hoặc có khoảng trống, giao diện hiển thị mẫu có nhãn rõ ràng. Bản này không cung cấp FastAPI và không lấy bù HTTP.
- MAE 24 giờ trên giao diện chỉ dùng các cặp dự báo và quan trắc đã khớp theo giờ đích. Nếu thiếu số liệu, xem số cặp bên cạnh. Mô phỏng có thể lặp lại giai đoạn huấn luyện, nên dùng tập kiểm thử cố định để đánh giá.

## API

| GET | Nội dung |
| --- | --- |
| /health và /api/v1/status | Tình trạng mô hình, phiên, số bản tin, độ mới, số trạm đủ dữ liệu |
| /api/v1/model | Phiên bản, nguồn, thời gian, chỉ số và kết quả theo trạm |
| /api/v1/forecasts/latest | Các dự báo hợp lệ mới nhất |
| /api/v1/forecasts/Dongsi | Một trạm, thay Dongsi bằng đúng tên trạm |
| /api/v1/observations/latest | Số đo mới nhất tại 12 trạm |
| /api/v1/dashboard | Trạng thái cùng lịch sử 49 mốc để vẽ đồ thị |
| /docs | Swagger UI |

Lịch sử dashboard có values theo thứ tự STATIONS rồi FIELDS trong app/features.py. Mỗi pred thuộc giờ tiếp sau time của dòng. Trên biểu đồ và CSV, dự báo đã được dời đến giờ đích. Một số trạm có thể thiếu số đo, khi đó chỉ trả các dự báo đủ điều kiện. HTTP 200 ở /health cho biết ứng dụng hoạt động. Kiểm tra thêm consumer_connected, last_sequence và buffer_ready_stations để xác nhận luồng.

## Đưa lên Render

Giữ thư mục da3 trong nhánh main của hoangne2021/nmh. Không thay thế các dự án cũ. Ở Render chọn New → Blueprint, chọn repo và đặt Blueprint Path là da3/render.yaml. Kiểm tra gói Free và tên trước khi triển khai. Nếu đã có dịch vụ khác, tạo dịch vụ mới cho DA3.

Nếu tạo thủ công, dùng Web Service, Python 3.12, Root Directory `da3`, Build Command `pip install -r requirements.txt`, Start Command `uvicorn app.main:app --host 0.0.0.0 --port $PORT --workers 1`, Health Check Path `/health`. Nếu da3 là gốc của một repo riêng, bỏ rootDir trong YAML. Sau khi deploy, mở /, /health và /docs. Dịch vụ miễn phí có thể cần khởi động lại sau thời gian không hoạt động.

## Tài liệu và ghi công

- S. Chen (2017), [Beijing Multi-Site Air Quality](https://doi.org/10.24432/C5RK5G), UCI, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Dữ liệu đã sắp xếp, chọn biến, trích mẫu và bổ sung dự báo.
- [Guomao Skyline](https://commons.wikimedia.org/wiki/File:Guomao_Skyline.jpg), 郭友柏, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Tệp gốc giữ nguyên. Phần ảnh hiển thị cắt theo khung và phủ màu cũng theo CC BY-SA 4.0.
- [Beijing Observation Simulator](https://beijing-observation-simulator.onrender.com/docs), [Scikit-learn](https://scikit-learn.org/stable/modules/ensemble.html), [Render FastAPI](https://render.com/docs/deploy-fastapi), [Render Blueprint](https://render.com/docs/blueprint-spec).
