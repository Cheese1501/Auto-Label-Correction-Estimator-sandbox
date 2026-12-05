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

## 2. Gantt theo task

`■` = làm chính · `□` = chạy nền / hoàn thiện · cột = tuần.

| Task | Owner | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P0-T1 repo, CI | Trưởng nhóm | ■ | | | | | | | | | | | |
| P0-T2 BDD + fixtures | TV1 | ■ | | | | | | | | | | | |
| P0-T3 S1 yolo hooks | TV1 | ■ | | | | | | | | | | | |
| P0-T4 S2, S3 | TV3 | ■ | | | | | | | | | | | |
| P0-T5 CVAT + S4 | TV2 | ■ | | | | | | | | | | | |
| P0-T6 S5 latency | TV5 | ■ | | | | | | | | | | | |
| P0-T7 họp chốt | Cả nhóm | ■ | | | | | | | | | | | |
| P1-T1 yolo_preds | TV1 | □ | ■ | | | | | | | | | | |
| P1-T2 matching (test trước) | Trưởng nhóm | ■ | | | | | | | | | | | |
| P1-T3 targets | TV1 | | ■ | | | | | | | | | | |
| P1-T4 sample + **splits.json** | TV1 | | ■ | | | | | | | | | | |
| P1-T5 stats + A0 | TV1 | | ■ | □ | | | | | | | | | |
| P2-T1 cache YOLO/DINO | TV4 | | ■ | ■ | | | | | | | | | |
| P2-T2 SoM + prompt | TV3 | | ■ | | | | | | | | | | |
| P2-T3 chạy teacher | TV3 | | | ■ | □ | ■ | | | | | | | |
| P2-T4 agreement | TV3 | | | | | ■ | | | | | | | |
| P3-T1 chốt guideline (I9) | TV2 | | □ | ■ | | | | | | | | | |
| P3-T2 cvat_setup | TV2 | | | ■ | | | | | | | | | |
| ~~P3-T3 next_job_app~~ (bỏ 06/12: job 50 ảnh) | — | | | | | | | | | | | | |
| P3-T4 export_times | TV2 | | | ■ | □ | | | | | | | | |
| P3-T5 đo pilot | Cả nhóm | | | | ■ | ■ | ■ | ■ | □ | | | | |
| P3-T6 normalize + fit_cost | TV2 | | | | | | □ | | ■ | | | | |
| P4-T1 dataset + augment | TV4 | | | | ■ | | | | | | | | |
| P4-T2 student.py | TV4 | | | | ■ | | | | | | | | |
| P4-T3 losses + hungarian | TV4 | | | | ■ | □ | | | | | | | |
| P4-T4 stage1 A1→A4 | TV4 | | | | | ■ | ■ | ■ | | | | | |
| P5-T1 stage2 | TV4 | | | | | | | | ■ | ■ | | | |
| P5-T2 isotonic/CQR/CRC | TV5 | | | | | | | ■ | ■ | | | | |
| P5-T3 routing optimize | TV5 | | | | | | | | ■ | ■ | | | |
| P6-T1 ablation A0–A9 × 3 seed | TV1/TV4/TV5 | | | | | | | | | ■ | □ | ■ | |
| P6-T2 simulate (pilot_test) | TV5 | | | | | | | | | | | ■ | |
| P6-T3 latency E2E | TV5 | | | | | | | | | | | ■ | |
| P7-T1 ONNX → TRT | TV5 | | | ■ | ■ | | | | | | | | |
| P7-T2 FastAPI | TV5 | | | | | | ■ | ■ | | | | | |
| P7-T3 worker, Redis, PG, MinIO | TV5 | | | | | | ■ | ■ | | | | | |
| P7-T4 dispatch CVAT | TV2 | | | | | | | | | ■ | | ■ | |
| P7-T5 web UI | TV5 | | | | | | | ■ | ■ | | | ■ | |
| P7-T6 shadow + Grafana | TV5 | | | | | | | | | | | ■ | □ |
| P8 báo cáo, demo | Cả nhóm | | | | | | | | | | | □ | ■ |

> P7-T1 tuần 3–4 làm với **student giả** (đúng shape) để dò đường export sớm; khi có A4 thì chạy lại.

---

## 3. Đường găng & phụ thuộc

**Đường găng** (trễ ở đây là trễ cả dự án):

```
S1 yolo hooks ─► P1-T1 yolo_preds ─► P1-T3 targets ─► P1-T4 splits.json (I1)
                         ▲                                    │
           P1-T2 matching┘                                    ▼
P0-T5 CVAT + S4 ─► P3-T1 guideline (I9) ─► P3-T2/T3/T4 ─► P3-T5 đo 600–1000 ảnh
                                                              │
                         P3-T6 fit T_proxy ◄──────────────────┘
                                │
     P4-T4 A4 (stage1) ─► P5-T1 stage2 ─► P5-T2 calib ─► P5-T3 routing ─► P6-T2 simulate
```

**Nhánh song song (có dư thời gian):**
- S2 → P2-T1 cache → P4-T1..T4 (Student GĐ1) — dư ~1 tuần.
- S3 → P2-T2 → P2-T3 → P2-T4 (VLM) — dư ~2 tuần; nếu trễ, A-KD bị cắt khỏi ablation.
- S5 → P7-T1..T6 — không găng, cắt được phạm vi (xem §6).

**Pilot đo người là tài nguyên chậm nhất.** Ước lượng:
- Lấy mẫu 1000 ảnh, đo **một đợt** theo thứ tự ngẫu nhiên; mục tiêu 1000, tối thiểu 600. 10% làm cả 2 nhánh, 15% làm đôi → ≈ 1250 lượt nếu đo đủ 1000.
- Correction ~60 s, Manual ~120 s (⚠ ước lượng) → ≈ 28 giờ người thuần cho 1000 ảnh (≈ 17 giờ cho 600), cộng 20 ảnh khởi động × 5 người.
- Chia 5 người × 4 tuần (tuần 4–7) → **~1,5 giờ/người/tuần** (tổng ~5–6 giờ/người). Phiên ≤ 60 phút theo P3-T1.
- Theo dõi hằng tuần: số lượt hợp lệ (sau lọc khoảng nghỉ > 60 s) theo nhánh × tầng.

---

## 4. Phân công & điểm quá tải

| Tuần | TV1 Data&GT | TV2 Pilot | TV3 VLM | TV4 Student | TV5 Routing&Product | Trưởng nhóm |
|---|---|---|---|---|---|---|
| 1 | P0-T2, S1 ⚠ quá tải | CVAT, S4 | S2, S3 | hỗ trợ S1 | S5 | P0-T1, P1-T2 |
| 2 | P1-T1..T5 ⚠ quá tải | nháp guideline | P2-T2 | P2-T1 code | review splits | review P1, hỗ trợ P1-T4 |
| 3 | A0 hoàn thiện | P3-T1..T4 ⚠ | P2-T3 | P2-T1 chạy | P7-T1 | chủ trì chốt guideline |
| 4–7 | đo pilot, hỗ trợ | đo + vận hành pilot | P2-T3/T4, đo | P4, đo | P7-T2/T3/T5, đo | đo, theo dõi tiến độ đo |
| 8–9 | ablation A0 | P3-T6 | ablation KD | P5-T1 | P5-T2/T3 | xếp hàng ablation |
| 11–12 | P6-T1, báo cáo | P7-T4 | báo cáo | P6-T1 | P6-T2/T3, P7-T6 | báo cáo, demo |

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
| P2-T4 | 10/01 | Spearman(VLM missed, FN) ≥ 0.3 | Chỉ dùng thuộc tính ngữ cảnh (quy tắc có sẵn) |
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

Mỗi phiên một task (quy tắc mục 0 của PROJECT_PLAN.md):

1. **P0-T1** — `git init`, cấu trúc repo mục 6, `pyproject.toml`, `ruff`, `pytest`, CI, `alce --help`.
2. **P1-T2** — `matching.py` test trước (sau khi nhóm quyết điểm 3, 4 ở §7; nếu chưa, viết test cho bản hiện hành và đánh dấu).
3. **P0-T2** — `bdd_labels.py` + `tests/fixtures/` 20 ảnh.
4. **P0-T3 / S1** — `spikes/yolo_neck_and_head_hooks.py` + `docs/spikes/yolo_neck_and_head_hooks.md`.
5. **S2, S5** — chạy trên RTX 4050. S3 (Kaggle) và S4 (CVAT) cần người thao tác, Claude Code viết script hỗ trợ.

---

## 9. Theo dõi tiến độ

- Checklist `[ ]` trong `PROJECT_PLAN.md` là nơi đánh dấu xong task; file này chỉ cập nhật khi lịch/cổng đổi.
- Họp 15 phút thứ Hai: mỗi mốc ở §1 gắn màu xanh / vàng / đỏ; từ tuần 4 thêm số lượt pilot hợp lệ theo nhánh × tầng.
- Cổng ở §6 không đạt → quyết phương án lùi ngay trong buổi họp đó, ghi mục 13.
