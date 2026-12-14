# Nối ALCE (bản retake) vào một web có sẵn

Trang này dành cho người ghép bản retake (B5c, policy 3 nhánh có duyệt nhanh) vào web demo khác của
nhóm. Ví dụ: web V5 trên `origin/dev`, vốn dùng ba nhánh "Duyệt nhanh / Chỉnh sửa / Gán từ đầu".
Web chỉ cần gọi HTTP tới backend, không cần import code Python.

## 1. Chạy backend

```bash
pip install -e ".[vision,api]"
unzip alce-model-package-B5c_context-quick-review.zip    # ở thư mục gốc repo, xem docs/MODEL_PACKAGE.md
alce check-model-package
alce serve --legacy --device cpu --port 8000              # --device mps (Mac) / cuda
```

- `--legacy` bật policy 3 nhánh trong `models/policy/locked_policy.json`. Thiếu cờ này, máy chủ dùng
  policy V3 hai nhánh cũ.
- Thêm `--web` nếu cần các endpoint `/web/*` (ảnh mẫu, ngưỡng policy, gửi CVAT). Khi có `--web`, máy
  chủ chỉ nghe `127.0.0.1`.
- API không bật CORS. Web khác nên gọi qua proxy của dev server. Ví dụ Vite:
  `server.proxy = { '/alce': { target: 'http://127.0.0.1:8000', rewrite: p => p.replace(/^\/alce/, '') } }`.

## 2. Endpoint

| Endpoint | Dùng để |
|---|---|
| `GET /health` | Kiểm tra máy chủ, phiên bản model và detector |
| `POST /predict` (multipart: `image`, tùy chọn `image_id`, `cost_profile`) | Phân tích một ảnh JPEG/PNG ≤ 25 MB |
| `GET /web/demo/policy` (cần `--web`) | Ngưỡng của policy đã khóa, để web giải thích vì sao chọn nhánh |
| `POST /web/cvat/package` (cần `--web`) | Gói zip để đưa ảnh và khung YOLO vào CVAT trên máy người dùng |

## 3. Kết quả `POST /predict`

| Trường | Ý nghĩa |
|---|---|
| `route` | `ACCEPT` / `CORRECTION` / `MANUAL` |
| `reason` | `LOW_PREDICTED_RISK`, `POSITIVE_EXPECTED_SAVING`, `MANUAL_NOT_MORE_EXPENSIVE`, `HIGH_PREDICTED_EFFORT` |
| `prelabels[]` | Khung YOLO: `class_name`, `confidence`, `box_xyxy` (pixel ảnh gốc) |
| `p_bad` | Xác suất ảnh có lỗi nặng hoặc sót người (đã hiệu chuẩn) |
| `p_critical_miss` | Xác suất sót hoặc nhầm người đi bộ / người lái xe |
| `effort_index` | Chỉ số công sửa E dự đoán, 0 đến 1 |
| `expected_errors` | Số thao tác dự đoán: `add`, `delete`, `resize`, `relabel` |
| `estimated_gt_count` | Số vật ước lượng trong ảnh |
| `proxy_accept_seconds` | Giây mô phỏng của duyệt nhanh (3 s + 0,5 s mỗi khung) |
| `proxy_correction_seconds`, `proxy_manual_seconds` | Giây mô phỏng của sửa và của vẽ lại |
| `proxy_delta_interval_90` | Khoảng 90% của chênh lệch (vẽ lại − sửa) |
| `ood_score` | Độ khác thường so với ảnh train. Ảnh quá lạ không bao giờ được duyệt nhanh |
| `timings_ms`, `model_version`, `detector_version`, `disclaimer` | Thông tin chạy |

Mọi số giây là **giây mô phỏng**, không phải thời gian đo trên người.

## 4. Ghép nhãn với web V5

| ALCE `route` | Nhãn trên web V5 | Ghi chú |
|---|---|---|
| `ACCEPT` | Duyệt nhanh | Người gán nhãn liếc ảnh và khung, xác nhận hoặc chuyển sang sửa |
| `CORRECTION` | Chỉnh sửa | Sửa trên khung YOLO |
| `MANUAL` | Gán từ đầu | Bỏ khung YOLO, vẽ lại |

Hai bản khác nhau ở cách chọn nhánh, nên đừng trộn số liệu của hai bản trong cùng một bảng:

- **V5** chọn theo mục tiêu chất lượng của cả lô (10% / 5% / 2% lỗi có trọng số) và ước lượng lỗi
  theo từng khung, từng vùng.
- **Bản retake** chọn theo từng ảnh. Nó duyệt nhanh khi `p_bad` ≤ 0,30, `p_critical_miss` ≤ 0,10 và
  E dự đoán ở mức Low, với điều kiện trên calibration tỉ lệ ảnh còn lỗi nặng sau duyệt nhanh không
  quá 2% cả lô (cận trên 95%).

Bản retake không trả vùng nghi có vật bị sót như V5. Nó chỉ trả xác suất theo ảnh và số thao tác dự
đoán.

## 5. Số liệu để hiển thị

Số đo trên calibration (3.926 ảnh). Protocol duyệt nhanh chưa chạy trên final_test.

| Cách làm | Giây mô phỏng / ảnh | Duyệt nhanh / Sửa / Vẽ lại |
|---|---|---|
| Luôn vẽ lại | 189,5 | 0 / 0 / 100% |
| Luôn sửa | 106,3 | 0 / 100% / 0 |
| ALCE B5c | 102,1 (−3,9% [3,3; 4,6] so với luôn sửa) | 12,8% / 86,2% / 1,0% |
| Lý tưởng (biết nhãn chuẩn) | 70,4 | 46,1% / 53,8% / 0,1% |

- Lỗi nặng lọt qua duyệt nhanh: 1,4% ảnh cả lô (cận trên 1,7%).
- Thao tác sửa nhẹ bị bỏ lại ở ảnh duyệt nhanh: 5,7% số thao tác của cả lô.
- Ba thông số của duyệt nhanh (3 s, 0,5 s mỗi khung, bắt được 30% lỗi) là giả định.
