# Câu hỏi có thể gặp khi báo cáo và gợi ý trả lời

Đề tài: Nghiên cứu và xây dựng mô hình phát hiện, phân đoạn và phân loại rác thải thông minh dựa trên học sâu. Các số liệu lấy từ kết quả đo trên tập Test của dự án.

## A. Bài toán và dữ liệu

**1. Bài toán giải quyết điều gì?**
Từ ảnh, video hoặc webcam, hệ thống khoanh vùng từng vật thể rác và gán một trong 5 lớp: BIODEGRADABLE (hữu cơ), GLASS (thủy tinh), METAL (kim loại), PAPER (giấy), PLASTIC (nhựa).

**2. Dữ liệu lấy từ đâu, bao nhiêu ảnh?**
Bộ `PhanLoaiRac_5Class` phiên bản 5 trên Roboflow, giấy phép CC BY 4.0. Train 6678 ảnh, Valid 1919 ảnh, Test 954 ảnh, tổng 33759 nhãn (Test có 3226 nhãn). Số nhãn theo lớp: BIODEGRADABLE 7843, GLASS 7614, METAL 5736, PAPER 6803, PLASTIC 5763.

**3. Dữ liệu có cân bằng không?**
Khá cân bằng, lớp nhiều nhất và ít nhất chênh khoảng 1,4 lần (7843 so với 5736). Tuy vậy PLASTIC có ít nhãn trong tập Train nhất (3986) và cũng có mAP thấp nhất.

**4. Có tự gán nhãn thêm không?**
Có, nhóm bổ sung 16 ảnh gán nhãn thử trên Roboflow. Con số này rất nhỏ so với bộ dữ liệu nên không ảnh hưởng đến kết quả huấn luyện đã báo cáo.

## B. Mô hình

**5. Vì sao chọn YOLO?**
YOLO là mô hình một giai đoạn, dự đoán hộp và lớp trong một lần chạy nên nhanh, phù hợp webcam và video. Mô hình họ YOLO "nano" nhẹ (khoảng 2,6 triệu tham số) chạy được trên laptop.

**6. Vì sao mặc định dùng YOLO11n?**
Trong ba mô hình thử, YOLO11n cho mAP@0.5:0.95 cao nhất (0,581) và độ chính xác Precision cao nhất (0,812), lại ít tham số nhất (2,61 triệu).

**7. Ba mô hình khác nhau thế nào?**

| Mô hình | P | R | mAP@0.5 | mAP@0.5:0.95 | Tham số | Dung lượng | Suy luận (CPU) |
|---|---|---|---|---|---|---|---|
| YOLO11n | 0,812 | 0,656 | 0,755 | 0,581 | 2,61 triệu | 5,25 MB | 77,1 ms |
| YOLOv5nu | 0,799 | 0,654 | 0,751 | 0,567 | 2,64 triệu | 5,27 MB | 56,1 ms |
| YOLOv8n | 0,810 | 0,648 | 0,749 | 0,578 | 3,14 triệu | 6,21 MB | 62,0 ms |

Chênh lệch giữa các mô hình nhỏ: tối đa 0,6 điểm phần trăm ở mAP@0.5 và 1,4 điểm ở mAP@0.5:0.95. Nên không nên kết luận một mô hình vượt trội hẳn, chỉ nói YOLO11n nhỉnh hơn một chút về độ chính xác, còn YOLOv5nu nhanh hơn trên CPU.

**8. Huấn luyện thế nào?**
50 epoch, batch 4, ảnh 640, learning rate ban đầu 0,01. Trình tối ưu chọn "auto" nên Ultralytics tự chọn SGD vì tổng số bước lặp khoảng 83.500, lớn hơn ngưỡng 10.000. Huấn luyện trên laptop RTX 3050 4 GB.

**9. mAP, Precision, Recall nghĩa là gì?**
- Precision: trong các vật thể mô hình báo, bao nhiêu phần đúng.
- Recall: trong các vật thể thật, mô hình tìm ra bao nhiêu phần.
- mAP@0.5: trung bình độ chính xác theo lớp, tính đúng khi IoU từ 0,5.
- mAP@0.5:0.95: như trên nhưng lấy trung bình trên ngưỡng IoU từ 0,5 đến 0,95, khắt khe hơn.

**10. IoU là gì? NMS là gì?**
IoU là tỉ lệ giao trên hợp của hai hộp. NMS loại các hộp trùng nhau trên cùng vật thể, giữ hộp có độ tin cậy cao nhất. Hệ thống dùng IoU 0,50 để lọc.

**11. Lớp nào nhận kém nhất, vì sao?**
PLASTIC có mAP@0.5:0.95 thấp nhất (0,486), METAL thường bị nhầm sang PLASTIC (18%). Nguyên nhân có thể là hình dạng và độ phản chiếu giống nhau, nhưng số lượng ảnh không phải lý do duy nhất vì quan hệ giữa số nhãn và mAP không đơn điệu (ví dụ GLASS 0,663, METAL 0,612, PAPER 0,584, BIODEGRADABLE 0,562).

**12. Ma trận nhầm lẫn cho biết gì?**
Đường chéo từ 0,57 (METAL) đến 0,75 (BIODEGRADABLE). Trong các dự đoán sai lên nền, 30% bị gán BIODEGRADABLE và 25% bị gán PAPER. Điểm F1 cao nhất 0,71 tại ngưỡng tin cậy 0,333.

**13. Có bị quá khớp (overfitting) không?**
Chỉ số báo cáo là trên tập Test, tập mô hình chưa thấy khi huấn luyện, nên số đo phản ánh khả năng tổng quát hóa trên dữ liệu cùng phân phối. Với ảnh ngoài thực tế (nền, ánh sáng khác) độ chính xác có thể thấp hơn, đây là hạn chế đã nêu.

## C. Phân đoạn

**14. Đề bài có "phân đoạn" nhưng mô hình chỉ phát hiện?**
Đúng. Mô hình huấn luyện là phát hiện và phân loại (hộp giới hạn). Phần phân đoạn là bán tự động: lấy hộp từ YOLO rồi dùng thuật toán GrabCut của OpenCV để tách vật thể khỏi nền (`src/segment.py`). Phần này không được đánh giá với nhãn mặt nạ thật nên báo cáo không đưa chỉ số IoU cho phân đoạn.

**15. GrabCut hoạt động thế nào?**
Khởi tạo bằng hộp chữ nhật, xây mô hình Gaussian hỗn hợp cho màu tiền cảnh và hậu cảnh, rồi dùng cắt đồ thị (graph cut) lặp lại để gán từng điểm ảnh. Nhược điểm: chậm hơn mạng phân đoạn và phụ thuộc vào hộp đầu vào.

**16. Vì sao không dùng YOLO-seg?**
Dữ liệu chỉ có nhãn hộp. Huấn luyện YOLO-seg cần nhãn mặt nạ, tốn công gán. Đây là hướng phát triển.

## D. Hệ thống

**17. Kiến trúc hệ thống?**
Trình duyệt (HTML, JavaScript) gọi máy chủ FastAPI. Máy chủ nạp mô hình YOLO bằng Ultralytics, nhận ảnh hoặc video qua API, trả kết quả JSON và ảnh/video đã vẽ hộp.

**18. Các ngưỡng đang dùng?**
Ngưỡng ứng viên 0,25, ngưỡng xác nhận 0,50, ngưỡng webcam mặc định 0,35, IoU 0,50. Số vật thể tối đa: ảnh 100, webcam 5, video 20. Video tối đa 100 MB khi chạy local.

**19. Vì sao webcam chỉ hiện ít FPS?**
Webcam chạy suy luận trên CPU hoặc GPU của máy chủ và mã hóa JPEG chất lượng 82 để gửi về trình duyệt, tối đa 30 khung hình/giây. FPS thực tế phụ thuộc phần cứng, ví dụ ảnh chụp thử ra khoảng 9,7 FPS.

**20. FPS video báo cáo có chính xác không?**
Có hai con số cần phân biệt. `processing_fps` là số khung hình đọc chia thời gian xử lý (Video 1: 8,40 FPS). Suy luận chỉ chạy mỗi vài khung hình (stride) nên tốc độ suy luận thực là số khung hình đã phân tích chia thời gian (Video 1: 313 khung hình trong 74,4 giây, tức 4,21 FPS; Video 2: 302 khung hình trong 87,5 giây, tức 3,45 FPS).

**21. Hệ thống có kiểm thử không?**
Có 18 bài kiểm thử đơn vị bằng `unittest`, chạy bằng `python -m unittest discover -s tests -v`, tất cả đạt.

**22. Vì sao phải khóa (lock) khi suy luận?**
Một mô hình dùng chung cho nhiều yêu cầu cùng lúc, khóa đảm bảo chỉ một luồng chạy suy luận một thời điểm, tránh tranh chấp bộ nhớ và kết quả sai.

## E. Triển khai và vận hành

**23. Hệ thống chạy ở đâu?**
Bản local chạy bằng `run.bat` (cổng 8000). Bản đám mây chạy trên Render gói Free tại https://phan-loai-rac-thai.onrender.com (xem `HUONG_DAN_DEPLOY_RENDER.md`).

**24. Vì sao bản Render chậm và hạn chế?**
Gói Free chỉ có 0,1 CPU và 512 MB RAM, một ảnh mất khoảng 18 giây (so với khoảng 60 ms ở local). Service tự ngủ sau thời gian không dùng. Vì vậy bản deploy giảm kích thước ảnh còn 480, video còn 416, tần suất suy luận video còn 5 FPS và giới hạn video 15 MB. Webcam không dùng được vì máy chủ không có camera.

**25. Muốn chạy nhanh hơn thì sao?**
Nâng gói Render trả phí, giảm `imgsz`, xuất mô hình sang ONNX hoặc OpenVINO, hoặc chạy trên GPU.

**26. Có bảo mật không?**
Giới hạn định dạng tệp (mp4, mov, avi, mkv, webm) và dung lượng, ảnh sai định dạng bị từ chối. Hệ thống chưa có đăng nhập vì là bản demo học phần.

**27. Chuyển sang máy khác thế nào?**
Chép thư mục (khoảng 12 MB nếu bỏ `.venv`, dữ liệu và video), chạy `run.bat` bằng quyền quản trị: lần đầu tự cài Python và thư viện rồi báo thành công, lần thứ hai chạy máy chủ.

## F. Đánh giá và hướng phát triển

**28. Ưu điểm?**
Nhẹ (5,25 MB), chạy được trên CPU, có giao diện web đủ ba chế độ (webcam, ảnh, video), so sánh ba mô hình bằng cùng quy trình đo.

**29. Hạn chế?**
Chỉ 5 lớp, dữ liệu cùng phân phối với tập huấn luyện nên ngoài thực tế có thể giảm; phân đoạn chưa đánh giá định lượng; chưa phân biệt rác nguy hại hay rác tái chế chi tiết.

**30. Hướng phát triển?**
Gán mặt nạ và huấn luyện YOLO-seg; thêm lớp (pin, y tế, rác điện tử); tăng cường dữ liệu ngoài trời; chạy trên thiết bị biên (Raspberry Pi, Jetson); gắn với cơ cấu phân loại cơ học.

**31. Điểm khác biệt so với đề tài khác cùng môn?**
Có thêm phân đoạn bán tự động bằng GrabCut, so sánh 3 mô hình YOLO cùng điều kiện, giao diện web đủ chế độ và quy trình triển khai (local và Render) có tài liệu.

## G. Câu hỏi thực hành khi demo

- "Cho thử một ảnh có đủ 5 loại": dùng bộ ảnh ghép trong `D:\DownLoad\test` (`ghep_01.jpg` đến `ghep_15.jpg`).
- "Thử video": dùng video dưới 100 MB ở bản local, dưới 15 MB ở bản Render.
- "Đổi ngưỡng thì sao": kéo thanh ngưỡng tin cậy, ngưỡng cao ít hộp nhưng chính xác hơn, ngưỡng thấp nhiều hộp hơn nhưng dễ báo nhầm.
- "Đổi mô hình": chọn trong danh sách mô hình, chỉ bản local có đủ YOLOv5nu và YOLOv8n.
