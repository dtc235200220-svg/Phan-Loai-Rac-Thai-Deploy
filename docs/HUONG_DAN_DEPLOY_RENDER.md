# Hướng dẫn triển khai lên Render

Tài liệu ghi lại các bước đã làm để đưa hệ thống Phân Loại Rác Thải lên Render bằng gói Free (0 USD).

- Mã nguồn bản deploy: https://github.com/dtc235200220-svg/Phan-Loai-Rac-Thai-Deploy
- Địa chỉ chạy thật: https://phan-loai-rac-thai.onrender.com
- Mô hình: YOLO11n (`results/figures/PhanLoaiRac_5Class_v2/weights/best.pt`, 5,5 MB)

## 1. Bản deploy khác bản chạy local ở đâu

Repo deploy là bản rút gọn của bản backup, đã giảm tải để chạy trên máy 0,1 CPU, 512 MB RAM của gói Free. Bản local giữ nguyên cấu hình gốc.

| Mục | Local (repo chính) | Render (repo deploy) |
|---|---|---|
| Kích thước ảnh suy luận `imgsz` | 640 | 480 |
| Kích thước khung hình video `video_imgsz` | 640 | 416 |
| Tần suất suy luận video `video_inference_fps` | 15 | 5 |
| Dung lượng video tối đa `video_max_mb` | 100 | 15 |
| PyTorch | bản cài sẵn trên máy | `torch 2.5.1+cpu`, `torchvision 0.20.1+cpu` |
| Python | 3.11 trở lên | 3.11.9 (đặt bằng biến `PYTHON_VERSION`) |
| Tệp loại bỏ | | `tests/`, `run.bat`, `README.md`, `passenger_wsgi.py`, video mẫu |

Các giá trị trên nằm trong `project.yaml`, mục `inference`. Muốn nới giới hạn chỉ cần sửa file này rồi đẩy lên GitHub, Render tự build lại.

## 2. Các bước thực hiện

### Bước 1. Tạo repo deploy trên GitHub

1. Tạo repo công khai `Phan-Loai-Rac-Thai-Deploy` (Public để Render đọc được mà không cần cấp quyền).
2. Đẩy thư mục deploy lên nhánh `main`.

### Bước 2. Tạo Web Service trên Render

1. Vào https://dashboard.render.com/web/new.
2. Chọn tab **Public Git Repository**, dán địa chỉ repo deploy, bấm **Connect**.
3. Điền Name, Language, Branch, Region như ảnh dưới.

![Tạo service](img/b1_tao_service.jpg)

### Bước 3. Điền lệnh build, lệnh chạy và chọn gói Free

- Build Command:

```
pip install --upgrade pip && pip install -r requirements-torch.txt && pip install -r requirements-production.txt
```

- Start Command:

```
uvicorn app.server:app --host 0.0.0.0 --port $PORT --workers 1
```

- Compute: chọn gói **$0 / month** (0,1 CPU, 512 MB RAM).

![Lệnh build và chạy](img/b2_lenh_build_start.jpg)

### Bước 4. Biến môi trường

| Key | Value | Ý nghĩa |
|---|---|---|
| `PYTHON_VERSION` | `3.11.9` | Ép Python 3.11 để khớp với PyTorch 2.5.1 |
| `OMP_NUM_THREADS` | `1` | Giới hạn luồng, tránh tranh CPU trên gói Free |

![Biến môi trường](img/b3_bien_moi_truong.jpg)

### Bước 5. Bấm Deploy web service và theo dõi log

Lần build đầu mất khoảng 2 phút (tải PyTorch CPU 175 MB và các thư viện).

![Đang build](img/b4_dang_build.jpg)

Khi log hiện `Application startup complete` và `Model ready.` thì service đã chạy.

![Deploy thành công](img/b5_deploy_thanh_cong.jpg)

### Bước 6. Mở trang web

Địa chỉ: https://phan-loai-rac-thai.onrender.com

![Trang web đã chạy](img/b6_web_da_chay.jpg)

## 3. Kết quả kiểm thử sau deploy

Kiểm thử bằng cách gọi API trực tiếp vào địa chỉ Render.

| Phép thử | Kết quả |
|---|---|
| Trang chủ | HTTP 200 |
| Ảnh ghép 5 loại rác (`ghep_01.jpg`) | Phát hiện đủ lớp METAL, PLASTIC, BIODEGRADABLE |
| Thời gian xử lý 1 ảnh | khoảng 18 giây khi đã khởi động, khoảng 47 giây lần đầu (nạp mô hình) |
| Video 6 giây, 854x480, 0,3 MB | xử lý xong 180 khung hình, mất khoảng 40 giây |
| Video 4K 60 MB | bị từ chối ngay với thông báo "File video vượt quá 15MB." |

Cùng ảnh đó chạy trên bản local (CPU máy cá nhân) mất khoảng 60 ms, nên chậm hơn rõ rệt do gói Free chỉ có 0,1 CPU.

## 4. Giới hạn của gói Free cần biết

- Service tự ngủ sau khoảng 15 phút không có truy cập. Lần mở đầu tiên sau đó mất khoảng 50 giây để đánh thức, sau đó cần thêm thời gian nạp mô hình.
- Chỉ có 0,1 CPU và 512 MB RAM nên một ảnh mất vài chục giây. Không nên upload video dài.
- Tab **Webcam** không dùng được trên Render. Ứng dụng đọc camera gắn vào máy chủ (OpenCV, chỉ số 0), mà máy chủ Render không có camera. Webcam chỉ chạy ở bản local.
- Thư mục video tải lên và kết quả nằm trên đĩa tạm, bị xóa mỗi lần service khởi động lại hoặc build lại.
- Chỉ mô hình YOLO11n có sẵn. YOLOv5nu và YOLOv8n không có trong repo deploy nên chọn chúng trong danh sách sẽ báo thiếu trọng số.

## 5. Muốn chạy nhanh hơn thì làm gì

- Giảm `imgsz` trong `project.yaml` xuống 320 hoặc 416: nhanh hơn rõ rệt, đổi lại mAP giảm.
- Nâng gói Starter ($7/tháng, 0,5 CPU) hoặc cao hơn: có CPU gấp 5 lần nên dự kiến nhanh hơn rõ rệt (chưa đo thực tế) và không bị ngủ.
- Giữ nguyên Free khi chỉ cần demo vài ảnh.

## 6. Cập nhật phiên bản mới

1. Sửa mã trong thư mục deploy, commit và push lên `main`.
2. Render tự build lại nếu bật Auto-Deploy. Nếu service tạo từ tab Public Git Repository thì không có Auto-Deploy, vào **Manual Deploy > Deploy latest commit** để build lại.
3. Muốn tắt hẳn: Settings > **Delete Web Service**.
