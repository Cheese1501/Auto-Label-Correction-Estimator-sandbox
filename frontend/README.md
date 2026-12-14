# ALCE V3

Giao diện React tiếng Việt cho bốn trang Tổng quan, Phân tích ảnh, Kho dữ liệu và Kết quả thí nghiệm. Chọn **Sáng** hoặc **Tối** ở góc trên bên phải. Trình duyệt lưu lựa chọn cho lần mở tiếp theo.

Khi FastAPI chạy với `--demo` (policy 3 tuyến B13), giao diện tự chuyển sang ba trang **Lô ảnh**, **Số liệu kiểm chứng** và **Pilot đo giờ**: xem `docs/DEPLOY_HUGGINGFACE.md` (hoặc `docs/DEPLOY_CLOUD_RUN.md`) ở gốc repo.

## Mở web

Ở thư mục gốc của repo, mở terminal cho FastAPI.

```powershell
.venv\Scripts\python -m alce.pipeline serve --web --device cpu
```

Mở terminal khác để chạy Vite. Chạy `npm ci` lần đầu hoặc sau khi thay đổi dependencies.

```powershell
cd frontend
npm ci
npm run dev
```

Mở `http://localhost:5173`. Nếu dùng cổng FastAPI khác, đặt `ALCE_API_TARGET` bằng địa chỉ mới trong `frontend/.env.local` rồi khởi động lại Vite. Khi triển khai `dist/`, cấu hình SPA fallback và chuyển `/api/*` sang FastAPI, bỏ tiền tố `/api`.

FastAPI cần checkpoint detector, estimator và `models/policy/binary_v3.json`. Danh mục và biểu đồ cần ảnh BDD100K và kết quả xuất vào `experiments/v3`. Xem [Báo cáo thực nghiệm](../EXPERIMENT_REPORT_V3.md) để tạo artifact. Khởi động lại FastAPI sau khi xuất lại artifact.

```powershell
npm run typecheck
npm run build
```

## Kho dữ liệu và phân tích ảnh

Chọn **Tất cả**, **AI hỗ trợ** hoặc **Gán từ đầu** để lọc. Ảnh tải lên được lưu trong `data/web_uploads/`. Ảnh BDD100K có thể bật lớp nhãn chuẩn, phân tích lỗi hoặc đối chiếu số thao tác với nhãn chuẩn. Điểm khó theo mật độ dùng số vật thể ước tính và hệ số fit trên tập huấn luyện. Điểm công sửa biểu diễn tổng chi phí kiểm tra và sửa với nhãn AI so với gán từ đầu.

## CVAT và Jev

Cài thêm SDK theo cấu hình dự án và đặt thông tin xác thực CVAT trên máy chủ để bật `--web-cvat`.

```powershell
.venv\Scripts\python -m pip install -e ".[api,cvat]"
.venv\Scripts\python -m alce.pipeline serve --web --web-cvat --device cpu
```

**AI hỗ trợ** chuyển ảnh và khung YOLO để kiểm tra toàn ảnh. **Gán từ đầu** chuyển ảnh trống. CVAT trả task/job và giao diện hiển thị trạng thái đang chờ kiểm tra, sửa nhãn hoặc chờ gán. Nếu gửi dở dang, thử lại cùng nhóm ảnh. Mỗi lượt gửi tối đa 100 ảnh.

Nếu máy chủ có `TYPESAFE_API_KEY`, thêm `--web-jev` để bật nút **Đánh giá thêm bằng Jev**. Khi khoảng chênh lệch chi phí chứa 0, nút nằm ngay dưới cảnh báo “Chưa rõ phương án nào ít tốn công hơn”. Với các ảnh khác, nút nằm ngay dưới phần so sánh chi phí. Mỗi ảnh chỉ có một chỗ gọi Jev và Jev chỉ chạy khi người dùng bấm. Khi người dùng yêu cầu, máy chủ gửi thông tin nhãn YOLO. Cấu hình `send_image` trong `configs/jev.yaml` điều khiển việc đính kèm ảnh. Kết quả Jev dùng để tham khảo, quyết định V3 và dữ liệu đưa vào CVAT lấy từ mô hình đã khóa.
