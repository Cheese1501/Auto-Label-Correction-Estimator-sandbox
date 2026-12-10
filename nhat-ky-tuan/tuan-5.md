# Nhật ký tuần 5

**Lead tuần này:** @Đặng Trung Hiếu
**Dữ liệu / task CVAT:** Gần 80.000 ảnh BDD100K, trong đó 10.000 ảnh dành riêng để kiểm tra cuối. Chi phí gán nhãn được tính mô phỏng từ nhãn thật.

## Thành viên và phân công

| Thành viên | Vị trí | Phân công tuần này |
|---|---|---|
| Đặng Trung Hiếu | Lead | Ghép toàn hệ thống, viết API, đánh giá kết quả cuối |
| Dương Quốc Huy | Dữ liệu | Chuẩn bị dữ liệu, chia tập, tính số thao tác và chi phí sửa |
| Hoàng Kim Chi | Gán nhãn CVAT | Kết nối hệ thống với CVAT, làm dashboard |
| Nguyễn Đức Anh | Mô hình ngôn ngữ - thị giác | Thử các mô hình lớn, huấn luyện YOLO26s |
| Lê Quang Khải | Mô hình chính | Trích đặc trưng ảnh, huấn luyện mô hình ước lượng công sửa |

## Công việc

| # | Nội dung công việc | Người làm | Người review | Hoàn thành | Ghi chú |
|---|---|---|---|---|---|
| 1 | Chuẩn bị dữ liệu và chia tập, không để trùng ảnh giữa các tập | Huy | Hiếu | ✅ xong | Gần 80.000 ảnh |
| 2 | Thử mô hình lớn và chốt có dùng hay không | Đức Anh | Khải | ✅ xong | Chốt không dùng Qwen3-VL vì không tìm được vật thể bị bỏ sót |
| 3 | Huấn luyện YOLO26s trên BDD100K để gán nhãn tự động | Đức Anh | Huy | ✅ xong | Khoảng 45.000 ảnh, chạy 11 giờ trên Kaggle; mAP50 đạt 0,53 |
| 4 | So nhãn tự động với nhãn thật, tính số thao tác và chi phí sửa mô phỏng | Huy | Hiếu | ✅ xong | 4 loại thao tác: thêm, xóa, chỉnh khung, đổi lớp |
| 5 | Trích đặc trưng ảnh và huấn luyện LightGBM ước lượng công sửa | Khải | Hiếu | ✅ xong | Sai số trung bình 25,8 giây/ảnh (mô phỏng) |
| 6 | Đánh giá trên 10.000 ảnh kiểm tra | Hiếu | Khải | ✅ xong | |
| 7 | Viết API và ghép các phần thành hệ thống hoàn chỉnh | Hiếu | Đức Anh | ✅ xong | |
| 8 | Làm dashboard tiếng Việt và phần kết nối với CVAT | Chi | Hiếu | ✅ xong | |
| 9 | Viết báo cáo và làm slide thuyết trình | Cả nhóm | Hiếu | 🟡 đang làm | |

Mức hoàn thành: ✅ xong **và đã qua review** · 🟡 đang làm (ghi %) · ⛔ bị chặn (ghi lý do) · ⬜ chưa bắt đầu

## Tổng kết

**Đã làm**
- Chuẩn bị dữ liệu gần 80.000 ảnh và huấn luyện YOLO26s để gán nhãn tự động.
- Huấn luyện mô hình ước lượng công sửa nhãn cho từng ảnh.
- Hoàn thành hệ thống từ đầu đến cuối: ảnh → YOLO gán nhãn tự động → ước lượng công sửa → đề xuất sửa nhãn AI hay gán từ đầu → chuyển sang CVAT.
- Hoàn thành API và dashboard tiếng Việt để demo.
- Đánh giá trên 10.000 ảnh: dùng nhãn AI rồi sửa giảm khoảng 34,5% chi phí so với gán từ đầu (chi phí mô phỏng, chưa đo trên người thật).

**Đang làm**
- Viết báo cáo tổng kết.
- Làm slide thuyết trình.

## Vướng mắc

- Không có.

## Kế hoạch tuần sau

- Hoàn thiện báo cáo và slide.
- Chuẩn bị kịch bản demo.
- Tập thuyết trình và chuẩn bị câu trả lời cho các câu hỏi phản biện.
