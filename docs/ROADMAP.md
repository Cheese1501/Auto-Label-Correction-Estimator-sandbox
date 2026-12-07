# ALCE — Lộ trình thực thi (ROADMAP)

> Bổ sung cho `PROJECT_PLAN.md`: file này giữ **lịch theo ngày, phụ thuộc, phân công, ngân sách GPU, cổng go/no-go và rủi ro**.
> Phạm vi, bất biến, định nghĩa và checklist `[ ]` vẫn nằm ở `PROJECT_PLAN.md` (file đó thắng khi mâu thuẫn).
> **Giả định:** Tuần 1 bắt đầu thứ Hai **07/12/2026** → Tuần 12 kết thúc **28/02/2027**. Nếu ngày bắt đầu khác, dịch toàn bộ lịch.

---

## 1. Lịch tuần & mốc

| Tuần | Ngày | Trọng tâm | Mốc |
|---|---|---|---|
| 1 | 07–13/12 | Phase 0 toàn bộ (repo, BDD, spikes S1–S6, họp chốt) | **M0** — CN 13/12 |
| 2 | 14–20/12 | Phase 1: yolo_preds → matching → targets → **splits.json** → A0 | **M1** — CN 20/12 |
| 3 | 21–27/12 | Chốt guideline CVAT (I9) + công cụ pilot; chạy cache Kaggle; VLM bắt đầu | — |
| 4 | 28/12–03/01 | Pilot (một đợt) bắt đầu (Tết dương lịch → lịch đo nhẹ); dataset/model Student | — |
| 5 | 04–10/01 | Pilot tiếp; VLM xong + agreement; train A1–A2 | **M2** — CN 10/01 |
| 6 | 11–17/01 | Pilot tiếp; train A3–A4; API + worker | — |
| 7 | 18–24/01 | Pilot xong (mục tiêu 1000, tối thiểu 600 ảnh); A4 vs A0 | **M3** — CN 24/01 |
| 8 | 25–31/01 | Fit T_proxy (P3-T6); Giai đoạn 2; calib + CRC | — |
| 9 | 01–07/02 | Định tuyến; **xếp hàng ablation lên Kaggle trước Tết** | **M4** — Thứ Ba 02/02 |
| 10 | 08–14/02 | **Tết Nguyên đán** (Mùng 1 = Thứ Bảy 06/02/2027) → tuần đệm, chỉ Kaggle chạy nền | — |
| 11 | 15–21/02 | Đánh giá pilot_test, latency, dispatch CVAT, shadow mode | **M5** — CN 21/02 |
| 12 | 22–28/02 | Báo cáo, demo, model card, hướng dẫn vận hành | **M6** — CN 28/02 |

**Rủi ro lịch lớn nhất:** Tết rơi đúng tuần 9–10 của lộ trình 12 tuần gốc. Vì vậy M4 kéo lên **02/02**, và toàn bộ ablation P6-T1 phải được xếp hàng (notebook sẵn, config sẵn) trước khi nghỉ. Tuần 4 trùng Tết dương lịch: không đặt mục tiêu số ảnh pilot cho tuần này.

---

## 2. Gantt theo việc lớn

`■` = làm chính · `□` = chạy nền / hoàn thiện · cột = tuần. Bước con của mỗi việc lớn: `PROJECT_PLAN.md` mục 9.

| Việc lớn | Bước | Owner | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Nền tảng dự án + dữ liệu BDD · P0-V1 | P0-T1, T2 | Trưởng nhóm, TV1 | ■ | | | | | | | | | | | |
| Thử các mô hình, đo tốc độ · P0-V2 | P0-T3, T4, T6 | TV1, TV3, TV5 | ■ | | | | | | | | | | | |
| Dựng CVAT, chốt hướng dẫn gán nhãn và cách đo · P0-V3 | P0-T5, T7 | TV2, cả nhóm | ■ | | | | | | | | | | | |
| Pre-label YOLO + so với nhãn thật · P1-V1 | P1-T1, T2, T3 | TV1 (T2: trưởng nhóm) | ■ | ■ | | | | | | | | | | |
| Chia tập dữ liệu + mô hình cơ sở · P1-V2 | P1-T4, T5 | TV1 | | ■ | □ | | | | | | | | | |
| Trích sẵn đặc trưng ảnh · P2-V1 | P2-T1 | TV4 | | ■ | ■ | | | | | | | | | |
| Mô hình VLM làm "thầy" · P2-V2 | P2-T2, T3, T4 | TV3 | | ■ | ■ | □ | ■ | | | | | | | |
| Chuẩn bị đo thời gian gán nhãn · P3-V1 | P3-T1, T2, T4 | TV2 | | □ | ■ | □ | | | | | | | | |
| Đo thời gian gán nhãn (cả nhóm) · P3-V2 | P3-T5 | Cả nhóm | | | | ■ | ■ | ■ | ■ | □ | | | | |
| Ước lượng công thức thời gian từ số đo · P3-V3 | P3-T6 | TV2 | | | | | | □ | | ■ | | | | |
| Huấn luyện mô hình chính, giai đoạn 1 · P4-V1 | P4-T1..T4 | TV4 | | | | ■ | ■ | ■ | ■ | | | | | |
| Tinh chỉnh, hiệu chỉnh, định tuyến · P5-V1 | P5-T1, T2, T3 | TV4, TV5 | | | | | | | ■ | ■ | ■ | | | |
| Đánh giá và so sánh biến thể · P6-V1 | P6-T1, T2, T3 | TV5, TV1, TV4 | | | | | | | | | ■ | □ | ■ | |
| Đóng gói mô hình thành dịch vụ · P7-V1 | P7-T1, T2, T3 | TV5 | | | ■ | ■ | | ■ | ■ | | | | | |
| Nối CVAT, giao diện web, chạy thử thật · P7-V2 | P7-T4, T5, T6 | TV2, TV5 | | | | | | | ■ | ■ | ■ | | ■ | □ |
| Báo cáo và bàn giao · P8-V1 | — | Cả nhóm | | | | | | | | | | | □ | ■ |

> Đóng gói dịch vụ tuần 3–4 làm với **mô hình chính giả** (đúng shape) để dò đường export sớm; khi có A4 thì chạy lại.

---

## 3. Đường găng & phụ thuộc

**Đường găng** (trễ ở đây là trễ cả dự án):

```
Thử YOLO ─► Pre-label + so nhãn thật ─► Chia tập dữ liệu
                                              │
Dựng CVAT, chốt cách đo ─► Chuẩn bị đo ─► Đo thời gian gán nhãn (600–1000 ảnh)
                                              │
                    Công thức thời gian ◄─────┘
                              │
 Mô hình chính GĐ1 ─► Tinh chỉnh, hiệu chỉnh, định tuyến ─► Đánh giá trên tập pilot_test
```

**Nhánh song song (có dư thời gian):**
- Thử DINOv3 → Trích sẵn đặc trưng ảnh → Mô hình chính GĐ1 — dư ~1 tuần.
- Thử Qwen3-VL → Mô hình VLM làm "thầy" — dư ~2 tuần; nếu trễ, biến thể dùng VLM bị cắt khỏi so sánh.
- Đo tốc độ → Đóng gói dịch vụ, Nối CVAT + giao diện — không găng, cắt được phạm vi (xem §6).

**Pilot đo người là tài nguyên chậm nhất.** Ước lượng:
- Lấy mẫu 1000 ảnh, đo **một đợt** theo thứ tự ngẫu nhiên; mục tiêu 1000, tối thiểu 600. 10% làm cả 2 nhánh, 15% làm đôi → ≈ 1250 lượt nếu đo đủ 1000.
- Correction ~60 s, Manual ~120 s (⚠ ước lượng) → ≈ 28 giờ người thuần cho 1000 ảnh (≈ 17 giờ cho 600), cộng 20 ảnh khởi động × 5 người.
- Chia 5 người × 4 tuần (tuần 4–7) → **~1,5 giờ/người/tuần** (tổng ~5–6 giờ/người). Không giới hạn cứng độ dài phiên, mệt thì nghỉ (P3-T1).
- Theo dõi hằng tuần: số lượt hợp lệ (sau lọc khoảng nghỉ > 60 s) theo nhánh × tầng.

---

## 4. Phân công & điểm quá tải

| Tuần | TV1 Huy (Dữ liệu) | TV2 Chi (CVAT) | TV3 Đức Anh (VLM) | TV4 Khải (Mô hình chính) | TV5 (Dịch vụ, định tuyến) | Trưởng nhóm Hiếu |
|---|---|---|---|---|---|---|
| 1 | Dữ liệu BDD, thử YOLO ⚠ quá tải | Dựng CVAT, thử log thời gian | Thử DINOv3, Qwen3-VL | hỗ trợ thử YOLO | Đo tốc độ | Nền tảng repo, ghép box với nhãn thật |
| 2 | Pre-label, chia tập ⚠ quá tải | Nháp hướng dẫn gán nhãn | VLM: chuẩn bị prompt | Code trích đặc trưng | review chia tập | review, hỗ trợ chia tập |
| 3 | Hoàn thiện mô hình cơ sở | Chuẩn bị đo ⚠ | VLM: chạy | Chạy trích đặc trưng | Đóng gói dịch vụ | chủ trì khóa hướng dẫn |
| 4–7 | Đo, hỗ trợ | Đo + vận hành đợt đo | VLM, đo | Mô hình chính GĐ1, đo | Dịch vụ, giao diện, đo | đo, theo dõi tiến độ đo |
| 8–9 | So sánh biến thể (cơ sở) | Công thức thời gian | So sánh biến thể (VLM) | Tinh chỉnh GĐ2 | Hiệu chỉnh, định tuyến | xếp hàng so sánh trên Kaggle |
| 11–12 | So sánh biến thể, báo cáo | Nối CVAT | báo cáo | So sánh biến thể | Đánh giá, chạy thử thật | báo cáo, demo |

**Giải tỏa:** trưởng nhóm nhận P0-T1 và P1-T2 (matching thuần logic, test trước, không cần dữ liệu thật) để TV1 tập trung vào BDD + S1 + yolo_preds. TV4 hỗ trợ S1 vì chính TV4 cần shape P3/P4/P5 cho cache.

---

## 5. Ngân sách GPU Kaggle

Sức chứa: 5 tài khoản × ~30 h T4/tuần ≈ **150 h/tuần**. Mọi số dưới đây là ⚠ ước lượng, điền số thật sau S3/S6.

| Việc | Tuần | Ước lượng giờ T4 | Tài khoản |
|---|---|---|---|
| Cache YOLO + DINO, 10k ảnh | 2–3 | 3–5 h | TV4 |
| VLM greedy 10k ảnh (5–10 s/ảnh) | 3–5 | 15–30 h | TV3 + TV2 (chia shard theo image_id) |
| VLM 2 mẫu thêm × 3k ảnh | 5 | 8–17 h | TV3 |
| InternVL3.5 tập con | 5 | 3–5 h | TV1 |
| Stage1 A1–A4 (~3 h/lần) | 5–7 | ~15 h | TV4 + TV5 |
| Stage2 5-fold | 8–9 | ~5 h | TV4 |
| Ablation A0–A9 × 3 seed (~3 h/lần) | 9–11 | ~90 h | chia đều 5 tài khoản |

**Dung lượng cache (S6, ⚠ dựa trên số kênh giả định 128/256/512, fp16):** P3 80×48×128 ≈ 0,98 MB; P4 40×24×256 ≈ 0,49 MB; P5 20×12×512 ≈ 0,25 MB; DINO 880×384 ≈ 0,68 MB → **~2,4 MB/ảnh ≈ 24 GB / 10k ảnh** → tối thiểu 2 shard (mỗi shard ≤ 18 GB, output phiên ≤ 20 GB). Tách `yolo_p3` riêng nếu P3 lớn hơn dự kiến.

**Quy tắc:** mọi job dài phải chạy tiếp được sau khi phiên bị ngắt (checkpoint); notebook chỉ `pip install` theo commit cố định rồi gọi `alce <lệnh>`.

---

## 6. Cổng go/no-go & phương án lùi

| Cổng | Thời điểm | Điều kiện đạt | Nếu không đạt |
|---|---|---|---|
| S1 | 10/12 | Lấy được P3/P4/P5 + đầu ra 2 head | Chỉ dùng o2o + hook neck; ghi mục 13 |
| S2 | 10/12 | License DINOv3 được duyệt, shape (1, 880, 384) | DINOv2-S/14 hoặc SigLIP 2 (mục 3 cho phép) |
| S3 | 11/12 | ≥ 90% JSON hợp lệ, ≤ ~10 s/ảnh | Chỉ chạy VLM trên tập con ~3k; hoặc đổi InternVL |
| S4 | 11/12 | Tạo task + xuất log thời gian bằng script (**đạt** 06/12; tách thời gian từng ảnh bằng `change:frame`) | Bấm giờ phía app (không cần nữa) |
| S5 | 11/12 | YOLO + DINO + Student ≤ 30 ms (TRT FP16) | Bỏ DINO khỏi đường online, giữ trong ablation |
| M1 | 20/12 | `splits.json` commit + `assert_no_leak` có test | **Không** bắt đầu pilot cho tới khi đạt |
| P2-T4 | 10/01 | Thuộc tính VLM khớp thông tin BDD (Spearman ≥ 0.3) | Bỏ thuộc tính không khớp (λ = 0); VLM đã chỉ còn gắn thuộc tính từ 2026-12-07 |
| Pilot giữa kỳ | 17/01 | ≥ 500 ảnh đã đo hợp lệ | Dừng ở 600 ảnh thay vì 1000 |
| M3 | 24/01 | A4 vượt A0 trên tập kiểm tra nội bộ | A0 + routing là kết quả chính; Student là phụ |
| M4 | 02/02 | Bộ ngưỡng routing gắn model_version | Dùng A0 cho routing; ablation giảm còn 1 seed |

**Thứ tự cắt phạm vi nếu trễ:** P7-T6 shadow → P7-T5 web UI (giữ trang Chi tiết ảnh) → InternVL → ablation 3 seed → 1 seed. **Không bao giờ cắt:** I1–I9, test bắt buộc mục 11, P6-T2 trên pilot_test.

---

## 7. Lỗ hổng & mâu thuẫn trong PROJECT_PLAN.md — cần quyết ở P0-T7

Các điểm này đã chép vào mục 14 của `PROJECT_PLAN.md`. Mục 3/7/8 **chưa** bị sửa; nhóm quyết rồi mới sửa và ghi mục 13.

| # | Vấn đề | Đề xuất | Phải quyết trước |
|---|---|---|---|
| 1 | Mục 8 matching trên head **o2m**, nhưng YOLO26 NMS-free: đầu ra mặc định người sửa thấy là **o2o** | Pre-label + matching trên o2o; o2m chỉ làm đặc trưng. ⚠ VERIFY ở S1 | P1-T1 |
| 2 | `splits.json` không có **tập kiểm tra nội bộ** cho A0/A4 (P1-T5, P4-T4) | Thêm `stage1_val_ids` (~10% stage1, phân tầng) — đổi schema → tăng version (I8) | P1-T4 (I1 không cho chia lại) |
| 3 | `MIN_SIDE_PX` chỉ áp cho GT → box dự đoán trùng GT nhỏ thành FP oan | GT nhỏ là vùng "ignore": box khớp với nó không tính TP/FP, GT không tính FN | P1-T2 |
| 4 | Box lớp **unmappable** (`bdd_cls=None`) có nằm trong pre-label không | Không import vào CVAT, loại khỏi matching; vẫn lưu làm đặc trưng | P1-T2, P3-T1 |
| 5 | **Rider** không có lớp COCO → mọi rider phát hiện được đều là `cls`; π_max có thể chặn rất nhiều ảnh | Đo tỷ lệ ảnh có rider ở P1-T3 trước khi chốt π_max | P5-T3 |
| 6 | **CQR cho T90 cần thời gian thật**, `calib_ids` không có đo CVAT | CQR trên OOF 5-fold của pilot_train; CRC (chỉ cần GT) dùng `calib_ids` | P5-T2 |
| 7 | "Tam phân vị mật độ box" ở P1-T4: theo `n_gt` hay số pre-label? | Dùng `n_gt` | P1-T4 |
| 8 | **License DINOv3** có điều khoản riêng: tương thích repo AGPL công khai? được đăng đặc trưng cache lên Kaggle Datasets? | Đọc license ở S2; nếu vướng, đổi backbone (mục 3) | P2-T1 |
| 9 | Ảnh "cả 2 nhánh": người làm Manual có được thấy ảnh trước không (mục 14) | Không — phân người khác; ghi vào guideline | P3-T1 |

---

## 8. Thứ tự phiên Claude Code tuần 1

Mỗi phiên một bước (quy tắc mục 0 của PROJECT_PLAN.md):

1. **P0-T1** — `git init`, cấu trúc repo mục 6, `pyproject.toml`, `ruff`, `pytest`, CI, `alce --help`.
2. **P1-T2** — `matching.py` test trước (sau khi nhóm quyết điểm 3, 4 ở §7; nếu chưa, viết test cho bản hiện hành và đánh dấu).
3. **P0-T2** — `bdd_labels.py` + `tests/fixtures/` 20 ảnh.
4. **P0-T3 / S1** — `spikes/yolo_neck_and_head_hooks.py` + `docs/spikes/yolo_neck_and_head_hooks.md`.
5. **S2, S5** — chạy trên RTX 4050. S3 (Kaggle) và S4 (CVAT) cần người thao tác, Claude Code viết script hỗ trợ.

---

## 9. Theo dõi tiến độ

- Checklist `[ ]` trong `PROJECT_PLAN.md` là nơi đánh dấu xong bước và việc lớn; file này chỉ cập nhật khi lịch/cổng đổi.
- Họp 15 phút thứ Hai: mỗi mốc ở §1 gắn màu xanh / vàng / đỏ; từ tuần 4 thêm số lượt pilot hợp lệ theo nhánh × tầng.
- Cổng ở §6 không đạt → quyết phương án lùi ngay trong buổi họp đó, ghi mục 13.
