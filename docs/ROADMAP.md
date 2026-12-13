# ROADMAP — ALCE theo plan v2.1

Lịch 10 tuần theo `PROJECT_PLAN.md` mục 11.1. Cập nhật cột "Trạng thái" khi xong việc.

## Đang ở đâu (08/12/2026)

Đã chuyển sang plan v2. Code của toàn bộ pipeline đã có và chạy thông trên 60 ảnh mẫu (test
đầu-cuối, không GPU). **Chưa chạy trên dữ liệu thật**: cần nhãn + ảnh BDD train (trên Kaggle),
fine-tune YOLO26s, rồi mới có pre-label, target và đặc trưng thật.

Code cũ (Student, VLM teacher, pilot đo thời gian) đã xóa; xem lại bằng tag git `plan-v1-final`.

Plan v2.1 (08/12/2026, `PROJECT_PLAN.md` mục 13.3) đã có trong code:
- `bad` tính theo lỗi nghiêm trọng, giữ thêm `bad_any` để báo cáo.
- Ngưỡng ACCEPT được hiệu chỉnh lại.
- ACCEPT sai bị tính rework × 2.
- Có luật chặn ACCEPT khi `p_critical_miss` > 0,10.
- Có baseline B2b và chỉ số `gap_closed`.
- ACCEPT chỉ bật cho nguồn ước lượng đã qua `calibrate` (`accept_checks.base` / `.fused` trong `locked_policy.json`).
- `critical_miss` tính cả người đi bộ bị gán lớp khác hoặc lệch nặng.
- `evaluate` tách regret theo ACCEPT và CORRECTION/MANUAL, và ghi thêm `correction_manual_near_tie.csv`.
- MANUAL hiếm với bảng chi phí gốc (plan mục 4.3). `sensitivity` chạy thêm kịch bản pre-label nhiễu (`noisy_prelabel_<variant>.csv`) để tìm điểm MANUAL bắt đầu có lợi.

Khi chạy `build-targets` lần đầu, xem tỷ lệ bad nghiêm trọng / bad chặt / sót người đi bộ mà lệnh
in ra. Nếu ACCEPT vẫn gần 0% thì xem lại ngưỡng diện tích trong `configs/matching.yaml`.

| Tuần | Nhiệm vụ | Code | Chạy thật |
|---|---|---|---|
| 1 | Manifest, class mapping, chia tập, smoke test YOLO26/DINOv3/Jev/CVAT | xong | chưa: cần `alce prepare` trên Kaggle, rồi chốt sha256 chia tập |
| 2 | Fine-tune YOLO26s | xong (`train-detector`, notebook) | chưa |
| 3 | Pre-label, Hungarian, cost simulator | xong + test biên | chưa |
| 4 | Đặc trưng thủ công + DINOv3 global | xong (+ dense) | chưa |
| 5 | LightGBM direct / operation-aware, OOF | xong (B3–B7) | chưa |
| 6 | Jev benchmark, dense | adapter xong (theo docs API 08/12/2026); biến thể ảnh / chỉ chữ / không thấy điểm (`--no-send-image`, `--no-include-base-scores`), độ trễ + token vào báo cáo | chưa: cần `TYPESAFE_API_KEY` và kiểm quyền gửi ảnh BDD |
| 7 | Fusion, gate, fallback | xong | chưa |
| 8 | CQR, test cuối | xong | chưa |
| 9 | Độ nhạy, ablation, domain | xong (Monte Carlo, subgroup); ablation ngưỡng IoU qua `build-targets --minimum-iou/--keep-iou` | chưa |
| 10 | Dashboard, CVAT, tài liệu | xong (Streamlit, adapter, `cvat-round-trip`, `cvat-status`, `cvat-export`; thời gian chạy từng lệnh trong `compute_log.jsonl`) | chưa: cần CVAT server |

Mốc: **V1** (tuần 5) YOLO26s + DINOv3 global + proxy + LightGBM + routing · **V2** (tuần 7) Jev + fusion ·
**V3** (tuần 10) gate thích ứng, đánh giá, demo.

## Việc tiếp theo (cần người làm)

1. Kaggle: chạy `kaggle/detector_finetune.ipynb` (cần secret `GITHUB_TOKEN`, input
   `solesensei/solesensei_bdd100k` + `alce-weights`). Lần đầu: đọc `preparation_report.txt`, dán
   sha256 chia tập vào `configs/dataset.yaml`, commit.
2. Xem `detector_validation.csv`, chốt `prelabel_confidence_threshold` trong `configs/detector.yaml`.
3. Kaggle: `kaggle/predict_and_features.ipynb` (thêm `HF_TOKEN`). Nhiều shard thì chạy
   `alce build-targets` sau khi gom đủ các shard.
4. `alce train-estimator` → `tune-gate` → `calibrate` → `evaluate` (CPU là đủ).
5. Jev: tạo key ở TypeSafe console, đặt `TYPESAFE_API_KEY` trong `.env`; kiểm điều khoản gửi ảnh
   BDD100K ra ngoài; thử `alce collect-jev --limit 100` trước.
6. CVAT: dựng server (Docker Compose, bản 2.74.1 khớp SDK), smoke test 20–50 ảnh với
   `alce export-cvat --sandbox`.

## Thứ tự chạy phần Jev (khi có `TYPESAFE_API_KEY`)

Ảnh lấy theo `bdd_images_train/val` của máy đang chạy (đường dẫn Kaggle trong manifest được đổi tự động).

1. `alce collect-jev --limit 100` (thử), rồi `alce collect-jev` (tập phát triển trong estimator_train).
2. `alce collect-jev --split estimator_val --selection all`; tương tự cho `calibration`, `final_test`
   (hoặc `--selection gate` sau khi đã khóa policy, để chỉ gọi ảnh cổng chọn).
3. `alce train-fusion` → `alce tune-gate` → `alce calibrate` → `alce evaluate`.
4. Ablation: lặp bước 1–3 phần collect + fusion với `--no-send-image` và/hoặc `--no-include-base-scores`;
   `evaluate` thêm dòng `B9_fusion_full_call__<biến thể>`.

## Chưa làm (mở rộng của plan)

- TTA (lật/resize, mục 6.3) và detector thứ hai làm đối chứng cho Jev.
- Object-level estimator và head "missing-objectness" học từ patch (mục 6.2, 6.4).
- Gate theo giá trị thông tin (value-of-information, mục 6.5); hiện là gate luật + gate ngẫu nhiên đối chứng.
- API bước 2: `POST /batch`, `GET /jobs/{id}`, gọi Jev và đẩy CVAT qua API, Docker Compose.
  (Bước 1 đã có: `alce serve` với `/health`, `/predict`, `/metrics`; trang "Live demo".)
- AP theo kích thước / domain của detector (hiện có mAP theo lớp và theo ngưỡng).

## Câu hỏi còn mở

- Giới hạn false acceptance rate cho ACCEPT: tạm 5% (cận trên một phía 95%) — plan chưa chốt con số.
- Quy đổi chi phí gọi Jev sang giây mô phỏng: tạm 0 và báo Pareto (mục 6.7).
- Quy mô: full 70k + 10k hay MVP 10–20k (`subset_fraction` trong `configs/dataset.yaml`).
