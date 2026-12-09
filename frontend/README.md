# Auto-Label Correction Estimator

Giao diện tiếng Việt dùng React + TypeScript cho bốn trang Tổng quan, Phân tích ảnh, Kho dữ liệu và Kết quả thí nghiệm. Ứng dụng mặc định mở với giao diện tối và dữ liệu minh họa. Chọn **Sáng** hoặc **Tối** ở góc trên bên phải. Lựa chọn được lưu trong trình duyệt.

## Khởi chạy

Từ thư mục gốc của repo:

```powershell
cd frontend
npm ci
npm run dev
```

Mở địa chỉ Vite in ra, mặc định `http://localhost:5173`. Để xác minh bản production:

```powershell
npm run typecheck
npm run build
npm run preview
```

Khi phục vụ `dist/` bằng web server khác, cấu hình SPA fallback về `index.html` cho các route frontend và reverse proxy `/api/*` sang FastAPI (bỏ tiền tố `/api`). Phục vụ FastAPI và giao diện trên cùng origin qua reverse proxy.

## Chế độ minh họa

- Ảnh và bounding box tham chiếu lấy từ 20 BDD100K fixture của repo. Pre-label, dự đoán, độ trễ, khoảng ước lượng, kết quả Jev và ablation trên UI là kịch bản minh họa. Các chi phí dùng giây mô phỏng.
- Trong **Phân tích ảnh**, mẫu đầu tiên được Jev đánh giá và đổi từ **Gán lại** sang **Sửa nhãn** sau bước hợp nhất. Hai mẫu kế tiếp minh họa **Giữ nguyên** và **Gán lại**. Dùng phím trái/phải hoặc nút chuyển ảnh. **Nhãn chuẩn (GT)**, **Phân tích lỗi** và **Đối chiếu GT** mở các phép kiểm tra ngoại tuyến.
- Tải ảnh lên trong chế độ minh họa để xem trước. Chế độ **Kết nối API** chạy mô hình trên tệp mới. Việc gửi sang CVAT cần cấu hình máy chủ.
- **Kho dữ liệu** lưu bộ lọc vào URL và phiên trình duyệt. Xuất CSV dùng các ảnh đã chọn hoặc toàn bộ kết quả khớp bộ lọc theo từng trang. **Kết quả thí nghiệm** xuất bảng so sánh phương pháp, đánh giá nhóm và các cặp chi phí dự đoán/GT.

## Kết nối API

Trong terminal ở thư mục gốc, kích hoạt môi trường Python của dự án và chạy:

```powershell
pip install -e ".[api]"
alce serve --web --device cpu
```

Dùng `--device cuda` nếu hệ thống đã có GPU và CUDA phù hợp. Backend yêu cầu các artifact detector, estimator và locked policy do pipeline tạo. Xem README ở thư mục gốc để chuẩn bị chúng.

Ở mục **Nguồn dữ liệu** trong thanh bên, chọn **Kết nối API**. Vite chuyển `/api` sang `http://127.0.0.1:8000`. Để đổi đích proxy, tạo `frontend/.env.local`:

```dotenv
ALCE_API_TARGET=http://127.0.0.1:8000
```

Nếu giao diện báo mất kết nối, giữ terminal FastAPI mở và chọn **Thử kết nối lại** sau khi mô hình tải xong. Nút **Dùng dữ liệu minh họa** cho phép tiếp tục xem ứng dụng trong lúc máy chủ dừng hoặc khởi động.

`VITE_API_BASE_URL` có thể đổi base URL của frontend khi dùng reverse proxy khác. API hiện là API nội bộ, phục vụ trên loopback. Live Mode dùng contract hiện có của `/health`, `/predict` và `/metrics?split=final_test`. Cờ `--web` bổ sung endpoint đọc ảnh, phân trang, dữ liệu phân tích offline và lưu dự đoán upload vào `data/web_uploads/`. Chỉ dữ liệu đã được export từ pipeline xuất hiện trên các báo cáo Live. Ô trống biểu thị metric chưa được backend cung cấp.

Độ khó theo mật độ dùng số vật thể ước tính: số khung YOLO + số khung dự kiến thiếu − số khung dự kiến thừa. Điểm là tỷ lệ với mốc mặc định 30 vật thể, giới hạn trong khoảng 0–1. Điều chỉnh mốc và ngưỡng phân nhóm trong `configs/web.yaml` rồi khởi động lại backend. Chế độ minh họa áp dụng công thức với dữ liệu mô phỏng và ngưỡng mặc định. Nhãn chuẩn (GT) dùng để đối chiếu ngoại tuyến bằng Hungarian matching. Endpoint tải ảnh chạy pipeline đã khóa và trả trạng thái phục vụ Jev hiện có. Pipeline này dùng bộ ước lượng cơ sở, còn chế độ minh họa thể hiện tương tác với Jev và bước hợp nhất.

Live Dataset Explorer yêu cầu manifest, ảnh, pre-label shards và decisions của `final_test`. Báo cáo cần chạy `alce evaluate` và `alce sensitivity` theo tài liệu gốc. Khi thiếu artifact, ứng dụng hiển thị lỗi hoặc khoảng trống tương ứng. Tiến trình API cache các bảng offline, nên khởi động lại sau khi xuất lại artifact.

## CVAT

Cài SDK tương thích và đặt địa chỉ, thông tin xác thực CVAT ở backend theo README gốc. Sau đó chạy:

```powershell
pip install -e ".[api,cvat]"
alce serve --web --web-cvat --device cpu
```

**CVAT đã cấu hình** cho biết máy chủ có SDK và thông tin xác thực. **Gửi sang CVAT** chuyển ảnh theo nhóm phân luồng, rồi hiển thị **Đã đồng bộ** sau khi nhận mã task/job từ CVAT. **Giữ nguyên** giữ nhãn AI, **Sửa nhãn** chuyển nhãn AI để kiểm tra, còn **Gán lại** gửi ảnh để gán từ đầu. Sau khi gửi, dùng **Mở trong CVAT** để tiếp tục công việc. Nếu gửi dở dang, thử lại với cùng nhóm ảnh để dùng lại lô đã lưu. Mỗi thao tác hỗ trợ tối đa 100 ảnh.
