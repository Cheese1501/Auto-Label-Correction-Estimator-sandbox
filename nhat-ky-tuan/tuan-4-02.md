# Nhật ký tuần 4 (báo cáo lần 2) · 30/11 – 06/12/2026

**Lead tuần này:** @Đặng Trung Hiếu
**Dữ liệu / task CVAT:** 10.000 ảnh BDD100K. Đợt đo thời gian gán nhãn gồm 1.000 ảnh, chia cho 5 người; mỗi người làm trên CVAT cài ở máy mình, 50 ảnh mỗi job.

## Thành viên và phân công

| Thành viên | Vị trí | Phân công tuần này |
|---|---|---|
| Đặng Trung Hiếu | Lead, build các phase | Viết code xử lý dữ liệu và công cụ đo thời gian gán nhãn |
| Dương Quốc Huy | Dữ liệu | Kiểm tra lại dữ liệu và cách chia tập |
| Hoàng Kim Chi | Gán nhãn CVAT | Kiểm tra hướng dẫn gán nhãn và công cụ trên CVAT |
| Nguyễn Đức Anh | Mô hình ngôn ngữ - thị giác | Thử chạy các mô hình lớn |
| Lê Quang Khải | Mô hình chính | Chuẩn bị phần trích đặc trưng ảnh |

## Công việc

| # | Nội dung công việc | Người làm | Người review | Hoàn thành | Ghi chú |
|---|---|---|---|---|---|
| 1 | Dựng nền tảng dự án và chuẩn bị dữ liệu BDD100K | Hiếu | Khải, Huy | 🟡 100%, chờ review | Đọc đủ 10.000 ảnh |
| 2 | Chạy YOLO gán nhãn tự động cho 10.000 ảnh, so với nhãn thật để biết mỗi ảnh sai bao nhiêu | Hiếu | Huy | 🟡 100%, chờ review | Trung bình 7,4 box/ảnh |
| 3 | Chia dữ liệu thành các tập train / test và làm mô hình cơ sở để so sánh | Hiếu | Huy | 🟡 100%, chờ review | |
| 4 | Thống nhất hướng dẫn gán nhãn và cách đo thời gian | Cả nhóm | Chi | 🟡 100%, chờ review | Đã chốt với lead |
| 5 | Công cụ đo thời gian gán nhãn trên CVAT: chia ảnh cho từng người, tạo việc trên CVAT, tính thời gian từng ảnh | Hiếu | Chi | 🟡 90% | Còn kiểm tra lại bằng đồng hồ bấm tay |
| 6 | Thử chạy các mô hình lớn và đo tốc độ | Đức Anh, Hiếu | Khải | 🟡 đang làm | |
| 7 | Các thành viên cài đặt, kiểm tra CVAT trên máy mình | Huy, Chi, Đức Anh, Khải | Hiếu | 🟡 đang làm | |

Mức hoàn thành: ✅ xong **và đã qua review** · 🟡 đang làm (ghi %) · ⛔ bị chặn (ghi lý do) · ⬜ chưa bắt đầu

## Tổng kết

**Đã làm**
- Dựng xong nền tảng dự án và chuẩn bị dữ liệu 10.000 ảnh.
- Chạy YOLO gán nhãn tự động và đánh giá mức sai của từng ảnh.
- Chia tập dữ liệu và làm mô hình cơ sở để so sánh.
- Thống nhất hướng dẫn gán nhãn và cách đo thời gian.
- Làm xong công cụ chia ảnh, tạo việc trên CVAT và tính thời gian từng ảnh.

**Đang làm**
- Kiểm tra công cụ tính thời gian bằng đồng hồ bấm tay.
- Các thành viên cài đặt và kiểm tra CVAT trên máy mình.
- Thử chạy các mô hình lớn và đo tốc độ.
- Review lại các phần đã làm.

## Vướng mắc

- Không có.

## Kế hoạch tuần sau

- Kiểm tra xong công cụ đo thời gian; cả nhóm gán thử chung 20 ảnh rồi chốt hướng dẫn gán nhãn.
- Có kết quả thử các mô hình lớn để chọn mô hình dùng tiếp.
- Review xong các phần đã làm và bắt đầu trích đặc trưng ảnh cho mô hình chính.
