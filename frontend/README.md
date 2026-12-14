# ALCE Web Demo

Giao diện React tiếng Việt minh họa hệ thống phân luồng 3 nhánh (**Duyệt nhanh nhãn AI / Sửa nhãn AI / Gán từ đầu**) cho khung nhãn sơ bộ YOLO26s trên ảnh giao thông BDD100K, sử dụng mô hình ước lượng LightGBM **B5c**.

## Các trang trong ứng dụng

1. **Phân tích ảnh (`/`)**: Kéo thả hoặc tải lên ảnh JPEG/PNG (tối đa 25 MB), hoặc chọn ảnh mẫu BDD100K (nếu máy chủ có sẵn). Hiển thị ảnh kèm khung nhãn sơ bộ YOLO, quyết định phân luồng 3 nhánh, lý do chưa duyệt nhanh (theo các ngưỡng kiểm định của chính sách đã khóa), 3 thước đo (`p_bad`, `p_critical_miss`, khối lượng chỉnh sửa `E`), so sánh thời gian mô phỏng kèm khoảng 90%, số thao tác sửa dự kiến, nút chuyển sang CVAT (khi máy chủ có cấu hình) và phần chi tiết kỹ thuật.
2. **Kết quả (`/results`)**: Trình bày số liệu nghiên cứu tĩnh (không cần backend): so sánh chỉ số `B5 → B5c`, bảng so sánh các quy trình làm việc (giây mô phỏng), độ chính xác dự tính và kết quả thử nghiệm mô hình ngôn ngữ–hình ảnh kiểm tra thứ hai (VLM Judge).
3. **Cách hoạt động (`/how-it-works`)**: Mô tả quy trình 5 bước, công thức chi phí và bảng đơn giá thời gian mô phỏng (`base_v1` và `literature_v2`), kiểm chứng công thức công sửa `E` mới, biểu đồ thí nghiệm làm hỏng dần nhãn chuẩn (0–100%), độ độc lập với độ đông ảnh và danh sách tiêu chí nghiệm thu.

## Chế độ demo công khai (`--public-demo`)

Cùng bản build frontend tự động thích ứng khi máy chủ chạy ở chế độ công khai (`alce serve --public-demo`, trả về `public_demo: true` và `cvat: "LocalPackage"` ở `GET /api/health`):

- Hiển thị thanh thông báo bản demo nghiên cứu phi thương mại và liên kết mã nguồn ở mọi trang.
- Ẩn mục ảnh mẫu BDD100K; người dùng tự tải ảnh lên và ảnh không được lưu trên máy chủ (`web_id: null`).
- Thẻ CVAT chuyển sang chế độ tải gói `alce-cvat-*.zip` (`POST /api/web/cvat/package`) kèm hướng dẫn nhập vào CVAT chạy trên máy cá nhân.

## Chế độ ẩn ảnh để chụp màn hình (`?redact=1`)

Thêm `?redact=1` vào địa chỉ bất kỳ trang nào (ví dụ `http://localhost:5173/?redact=1`) để thay toàn bộ điểm ảnh của ảnh chụp bằng nền gradient tối cùng kích thước, đồng thời giữ nguyên khung đối tượng, nhãn lớp và mọi con số.

## Cách chạy

### 1. Khởi động máy chủ backend (cổng 8000)

Đảm bảo gói mô hình (YOLO26s, LightGBM B5c và tệp chính sách đã khóa) đã có sẵn trong repository, sau đó chạy từ thư mục gốc của dự án:

```bash
alce serve --legacy --web --device cpu
```

> Ghi chú: Nếu máy chủ chưa chạy, trang **Kết quả** và **Cách hoạt động** vẫn hoạt động đầy đủ; trang **Phân tích ảnh** sẽ hiển thị thông báo **Không kết nối được máy chủ**.

### 2. Khởi động giao diện frontend (Vite)

```bash
cd frontend
npm ci
npm run dev
```

Mở `http://localhost:5173`. Vite đã cấu hình proxy `/api/*` sang `http://127.0.0.1:8000` (có thể đổi địa chỉ bằng biến môi trường `ALCE_API_TARGET`).

### 3. Kiểm tra kiểu và đóng gói sản xuất

```bash
cd frontend
npm run build
```

> Lưu ý về thời gian: Toàn bộ số giây hiển thị trong ứng dụng đều là **thời gian mô phỏng** từ mô hình chi phí, không phải thời gian đo trực tiếp trên người gán nhãn thật.
