# Họp P0-T7 — chốt guideline CVAT + giá trị mục 3

> **ĐÃ CHỐT 2026-12-06 (lead).** Toàn bộ đề xuất ở mục 1 và 2 được chấp nhận, trừ 2.1 (vật bị che: box ôm **toàn bộ vật**, đã kiểm BDD) và 2.2 (pickup = **truck**). Mục 3: giữ nguyên các dòng "Giữ"; 3.7–3.9 chờ spike (hạn 13/12); π_max chốt trước P5-T3. Chi tiết: `PROJECT_PLAN.md` mục 13.

> Người đọc: cả nhóm (5 người). Thời lượng gợi ý: 60–75 phút.
> Cách dùng: đọc trước buổi họp. Trong họp, điền cột **Chốt** (để trống = giữ đề xuất). Họp xong, gửi lại file này để cập nhật `PROJECT_PLAN.md` mục 3 và 13 và `docs/cvat_guideline.md`.
> Sau khi chốt, guideline + giao thức đo là **bất biến I9**: đo rồi thì không đổi được nữa.

## 0. Tình hình trước họp (2026-12-06)

| Đã xong | Kết quả chính |
|---|---|
| P0-T1, T2, T3, T5 | Repo + CI; BDD val 10.000 ảnh; S1 (YOLO hooks); S4 (CVAT đo được thời gian **từng ảnh**) |
| P1-T1 → T5 (M1) | `yolo_preds`, matching, `targets`, **`splits.json` đã đóng băng**, A0: Spearman q_proxy 0,81 / t_proxy 0,73 |

| Chưa xong | Ảnh hưởng tới buổi họp |
|---|---|
| P0-T4: S2 (DINOv3), S3 (Qwen3-VL trên T4) — TV3 | Chưa chốt được backbone phụ + VLM → mục 2 bên dưới để "chờ spike" |
| P0-T6: S5 (latency RTX 4050) — TV5 | Chưa chốt được ngân sách ≤ 30 ms |
| Review commit P1-T4 (`splits.json`) — mục 12 | Cần **1 người nhận đọc** trước khi ai dùng splits |

## 1. Giao thức đo pilot (I9) — phải chốt hôm nay

| # | Điểm | Hiện tại / đề xuất | Lựa chọn khác | Chốt |
|---|---|---|---|---|
| 1.1 | Đơn vị đo | **50 ảnh/job**; thời gian từng ảnh tách theo sự kiện chuyển ảnh (S4 đã kiểm: tổng theo ảnh = tổng job) | 100 ảnh/job; 1 ảnh/job | |
| 1.2 | **Tỷ lệ nhánh Correct / Manual** ⚠ plan chưa có | **75% Correct / 25% Manual**: mục tiêu chính là T_sửa; Manual đủ để học T_vẽ_mới (~250 ảnh) | 70/30; 50/50 | |
| 1.3 | Ảnh làm đôi | 15% (đo nhiễu giữa người) | — | |
| 1.4 | Ảnh làm cả 2 nhánh | 10%, người làm Manual **khác** người làm Correct (không nhớ ảnh) | cùng người, cách xa ≥ 1 tuần | |
| 1.5 | Ảnh khởi động không tính | 20 ảnh đầu mỗi người | 10 ảnh | |
| 1.6 | Lọc khoảng nghỉ | Khoảng không có thao tác > 60 s bị loại | 30 s; 120 s | |
| 1.7 | Phiên làm việc | ≤ 60 phút, nghỉ ≥ 10 phút | ≤ 45 phút | |
| 1.8 | Ảnh "bị lướt qua" (bấm F mà không sửa) | Loại nếu < 3 s **và** không có thao tác nào ⚠ kiểm lại ở P3-T4 | chỉ dùng tiêu chí "không thao tác" | |
| 1.9 | Ai làm pilot | 5 người, chia đều | ít nhất 2 người (mất ảnh làm đôi nếu 1 người) | |
| 1.10 | CVAT | Mỗi người 1 CVAT local, **bản 2.74.1 + bật analytics**; mọi người tự kiểm trước P3-T2 | 1 CVAT chung trên máy lead | |

**Khối lượng ước tính** (theo t_proxy prior, chưa đo thật; Manual chậm hơn): 1000 ảnh + 15% làm đôi + 10% cả 2 nhánh ≈ 1.250 lượt đo × 4–5 phút ≈ **85–105 giờ**, tức **17–21 giờ/người** trong ~4 tuần (tuần 4–7). Tối thiểu 600 ảnh nếu thiếu thời gian (thứ tự đo ngẫu nhiên nên dừng sớm vẫn đại diện).

## 2. Quy tắc gán nhãn (guideline) — phải chốt hôm nay

Bản nháp: `docs/cvat_guideline.md`. Các điểm còn mở:

| # | Điểm | Đề xuất | Cần làm trước họp | Chốt |
|---|---|---|---|---|
| 2.1 | Box bao phần nhìn thấy hay toàn bộ vật (kể cả bị che) | Theo **đúng cách BDD đã vẽ** (để T_sửa khớp với GT dùng tính FN) | 1 người mở 20 ảnh fixture `tests/fixtures/bdd/` xem box GT của vật bị che | |
| 2.2 | Pickup / van / SUV là `car` hay `truck` | Theo BDD | cùng người trên, xem ví dụ | |
| 2.3 | Ngưỡng vật nhỏ 10 px (I6) | Giữ 10 px; trong guideline thêm **ảnh ví dụ** vật 10 px ở zoom 100% | chụp 2–3 ví dụ | |
| 2.4 | Khi nào sửa box "lệch" | Sửa khi lệch **nhìn thấy rõ ở zoom vừa khung** (≈ IoU < 0.75); lệch vài px thì để nguyên | chụp 2 ví dụ: cần sửa / không cần | |
| 2.5 | Rider | 2 box: `rider` + `bicycle`/`motorcycle`; đổi lớp box `pedestrian` của YOLO thành `rider` | — | |
| 2.6 | Thuộc tính occluded/truncated | **Không** gán (tốn thời gian, không dùng) | — | |
| 2.7 | Vật nằm trên vùng ignore (< 10 px) mà YOLO đã có box | Để nguyên, không xóa | — | |

## 3. Giá trị mục 3 — xác nhận

| # | Mục | Giá trị hiện tại | Đề xuất | Chốt |
|---|---|---|---|---|
| 3.1 | Detector | YOLO26-s, imgsz 640, rect | Giữ (I4, đã chạy P1-T1) | |
| 3.2 | Lưu box / pre-label | conf ≥ 0.05 / τ_pre = 0.25, head o2o | Giữ (I5) | |
| 3.3 | Matching IoU | khớp ≥ 0.5; lệch nếu < 0.75 | Giữ | |
| 3.4 | Pilot | 1000 ảnh, 1 đợt, ≥ 600; pilot_train/pilot_test 70/30 | Giữ (đã đóng băng trong `splits.json`) | |
| 3.5 | Đo CVAT | 50 ảnh/job | Xem 1.1 | |
| 3.6 | α, π_max | α = 0.02; π_max = 0.10 | Giữ α. **π_max để chốt trước P5-T3**: 26,4% ảnh có ≥ 1 FN pedestrian/rider, nên π_max = 0.10 có thể chặn rất nhiều ảnh khỏi Auto-Accept | |
| 3.7 | Backbone phụ (DINOv3-S) | chờ S2 + license | Hạn: S2 xong trước **13/12**; vướng license thì đổi SigLIP 2 / DINOv2 | |
| 3.8 | VLM teacher | Qwen3-VL-8B 4-bit | Chờ S3 (vLLM hay transformers) | |
| 3.9 | Latency online | ≤ 30 ms (TRT FP16, RTX 4050) | Chờ S5; nếu vượt thì bỏ DINO khỏi đường online | |
| 3.10 | License repo | AGPL-3.0 | Giữ | |

## 4. Câu hỏi mở khác (mục 14) — chỉ cần gán người / hạn

| Câu hỏi | Đề xuất | Người | Hạn |
|---|---|---|---|
| CQR cho T90 fit trên đâu | OOF 5-fold trên pilot_train | TV5 | trước P5-T2 |
| Máy chủ production sau đồ án | Để sau M5 | Lead | — |
| License DINOv3 với repo AGPL + đăng cache lên Kaggle | Đọc trong S2 | TV3 | 13/12 |

## 5. Việc sau họp

- [ ] Điền cột **Chốt**, gửi lại → cập nhật mục 3, 13, guideline (đánh dấu P0-T7 `[x]`)
- [ ] Người nhận review commit P1-T4: ……
- [ ] Người làm 2.1–2.4 (ví dụ ảnh cho guideline): ……
- [ ] Mỗi người kiểm CVAT local: bản 2.74.1 + analytics chạy (`docker ps` có `cvat_clickhouse`, `cvat_vector`)
- [ ] Lead mở PR `dev → main` cho mốc M1
