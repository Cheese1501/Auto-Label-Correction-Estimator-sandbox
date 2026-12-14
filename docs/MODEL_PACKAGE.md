# Gói model

Model không nằm trong Git. Nhóm chia sẻ riêng một file zip
(`alce-model-package-B5c_context-quick-review.zip`, khoảng 104 MB, 14/12/2026), gồm đúng các file mà
máy chủ demo đọc. Gói này thay gói cũ `alce-model-package-B5c_context.zip` (ACCEPT tắt): B5c train
lại theo định nghĩa lỗi `severe_or_critical`, policy có nhánh duyệt nhanh và giới hạn lỗi lô 2%.

| File trong gói | Là gì |
|---|---|
| `models/detector/yolo26s_bdd/weights/best.pt` | YOLO26s fine-tune trên BDD100K, tạo pre-label |
| `models/estimator/B5c_context/estimator.pkl`, `metrics.json` | Bộ ước lượng LightGBM B5c: `p_bad`, `p_critical_miss`, effort, số thao tác, chi phí mô phỏng |
| `models/policy/locked_policy.json` | Policy 3 nhánh đã khóa: Duyệt nhanh / Sửa / Gán từ đầu (ngưỡng chọn trên estimator_val, giới hạn lô kiểm trên calibration) |
| `models/vlm_judge/main2b_full/` | Adapter LoRA của judge VLM (Qwen3-VL-2B fine-tune). Chỉ dùng cho nghiên cứu, demo chưa gọi |
| `models/model_package.json` | Danh sách file kèm kích thước và SHA-256 |

B5c không dùng DINOv3, nên chạy demo không cần token Hugging Face.

## Cài vào repo

1. Lấy file zip từ nhóm (link riêng, không đăng công khai: model huấn luyện trên BDD100K, giấy phép
   chỉ cho mục đích phi thương mại).
2. Giải nén **ở thư mục gốc của repo**, để các file nằm trong `models/`:

   ```bash
   unzip alce-model-package-B5c_context-quick-review.zip
   alce check-model-package          # kiểm từng file theo SHA-256
   ```

3. Chạy demo theo [README](../README.md).

## Tạo lại gói (người giữ model)

```bash
ALCE_PATH_MODELS=models/v10_quick_review alce export-model-package \
    --output outputs/alce-model-package-B5c_context-quick-review.zip \
    --judge-directory models/vlm_judge/main2b_full
```

Lệnh đọc policy đã khóa, lấy đúng estimator của biến thể ghi trong policy, thêm trọng số detector
và (nếu có) adapter judge, rồi ghi danh sách SHA-256. Muốn dùng judge VLM thì cần thêm model gốc
`Qwen/Qwen3-VL-2B-Instruct` (tải tự động từ Hugging Face khi chấm).
