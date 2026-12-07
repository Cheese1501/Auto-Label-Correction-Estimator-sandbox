# ALCE — Auto-Label Correction Estimator · Project Plan cho Claude Code

> File này là nguồn sự thật duy nhất (single source of truth) để thực thi dự án.
> Tài liệu nghiên cứu đầy đủ (lý do, lý thuyết, tài liệu tham khảo) nằm ở `docs/Ke_hoach_Nghien_cuu_Auto-Label_Correction_Estimator.docx`.
> Khi hai tài liệu mâu thuẫn: **file này thắng** và phải ghi lại ở mục 13 (Nhật ký quyết định).

---

## Đang ở đâu (cập nhật 2026-12-07)

> Mở file là đọc bảng này trước. Xong việc nào thì sửa ô "Trạng thái" của việc đó (và đánh `[x]` ở mục 9).
> Người: trưởng nhóm Hiếu · TV1 Huy · TV2 Chi · TV3 Đức Anh · TV4 Khải. Chi tiết từng việc và các bước con: mục 9.

| # | Việc | Phụ trách | Tuần | Trạng thái | Còn lại |
|---|---|---|---|---|---|
| 1 | Nền tảng dự án + dữ liệu BDD | Hiếu | 1 | ✅ xong | chờ review |
| 2 | Thử các mô hình, đo tốc độ | Đức Anh, Hiếu | 1 | 🟡 đang làm | YOLO xong; DINOv3 xong (đạt, giữ DINOv3); Qwen3-VL: công cụ xong, chờ 1 người chạy notebook Kaggle; tốc độ xong (đạt ≤ 30 ms). Hạn 13/12 |
| 3 | Dựng CVAT, chốt hướng dẫn gán nhãn và cách đo | Chi, cả nhóm | 1 | ✅ xong | chờ review |
| 4 | Pre-label YOLO + so với nhãn thật | Huy | 1–2 | ✅ xong | chờ review |
| 5 | Chia tập dữ liệu + mô hình cơ sở | Huy | 2 | ✅ xong | chờ 1 người đọc lại cách chia tập |
| 6 | Trích sẵn đặc trưng ảnh | Khải | 2–3 | ✅ xong | 2 shard đã chạy trên Kaggle (mỗi shard ~10 GB, kiểm cache đạt), thành 2 dataset riêng tư `alce-feat-v1-shard1`, `alce-feat-v1-shard2` chia sẻ cho cả nhóm |
| 7 | Mô hình VLM làm "thầy" | Đức Anh | 2–5 | ✅ xong (dừng) | đo trên Kaggle (S3): VLM không tìm được box sai / vật sót, và trong 3 thuộc tính ảnh chỉ ánh sáng đúng — mà BDD đã ghi sẵn. Nhóm chốt **không chạy VLM**; Student học thuộc tính ảnh thẳng từ nhãn BDD. Code VLM giữ lại để tham khảo |
| 8 | ~~Chuẩn bị đo thời gian gán nhãn~~ | — | — | ⛔ bỏ | 2026-12-07: không đo thời gian người (mục 13) |
| 9 | ~~Đo thời gian gán nhãn (cả nhóm)~~ | — | — | ⛔ bỏ | như trên |
| 10 | Mô hình chi phí thời gian (bảng đơn giá) + phân tích độ nhạy | Chi | 3–8 | ⬜ chưa bắt đầu | thay việc 8–10 cũ: đơn giá từng thao tác lấy từ tài liệu (mục 8), mỗi mục có khoảng thấp–cao; quét độ nhạy khi đánh giá định tuyến |
| 10a | **Bộ chấm chính LightGBM** | Huy (đề xuất) | 3–6 | ⬜ chưa bắt đầu | mới 2026-12-07: mở rộng A0 đã có → đoán Q + số lỗi từng loại; thời gian = số lỗi × bảng đơn giá; thêm đặc trưng DINOv3 tóm tắt, câu trả lời Jev |
| 10b | **Jev đánh giá chất lượng pre-label** | Đức Anh (đề xuất) | 3–6 | ⬜ chưa bắt đầu | mới 2026-12-07: thử S7 trên ~100 ảnh, chốt bộ câu hỏi, chạy cho 10.000 ảnh → câu trả lời làm đặc trưng cho bộ chấm |
| 11 | Huấn luyện Student (biến thể so sánh) | Khải | 4–7 | 🟡 đang làm | code huấn luyện + notebook Kaggle xong, chạy thử trên máy đạt; còn: bỏ head T P90 (mục 13), tạo dataset `alce-train-inputs`, chạy A1 → A4 trên Kaggle (mỗi bản ~2–3 giờ), so với bộ chấm LightGBM (bộ A1–A4 đã chốt, mục 13) |
| 12 | Hiệu chỉnh, định tuyến | Khải, TV5 | 8–9 | 🟡 đang làm | công thức hiệu chỉnh Q, chọn ngưỡng Auto-Accept (CRC) xong và có test; còn: chọn ngưỡng định tuyến (P5-T3) — cần bộ chấm LightGBM. Tinh chỉnh trên pilot (P5-T1) và nới T90 (CQR) đã bỏ |
| 13 | Đánh giá và so sánh biến thể | TV5, Huy, Khải | 9–11 | ⬜ chưa bắt đầu | thêm 2026-12-07: mốc so sánh ObjectLab, phân tích độ nhạy, (tùy chọn) thí nghiệm active learning |
| 14 | Đóng gói mô hình thành dịch vụ | TV5 | 3–7 | ⬜ chưa bắt đầu | |
| 15 | Nối CVAT, giao diện web, chạy thử thật | Chi, TV5 | 7–12 | ⬜ chưa bắt đầu | |
| 16 | Báo cáo và bàn giao | cả nhóm | 11–12 | ⬜ chưa bắt đầu | |

Mã việc (`P1-V2`) và mã bước (`P1-T4`) vẫn dùng cho commit và khi giao việc cho Claude Code; bảng mã ↔ tên ở mục 9.

---

## 0. Cách dùng file này

**Với người trong nhóm**
1. Đặt file này ở gốc repo. Đặt bản Word vào `docs/`.
2. Công việc chia thành **việc lớn** (`P1-V2`, dùng để lập kế hoạch, phân công, báo cáo), mỗi việc lớn gồm vài **bước** (`P1-T4`). Mỗi phiên Claude Code chỉ làm **một bước**. Mở đầu phiên bằng câu:
   `Đọc PROJECT_PLAN.md, lập plan cho bước P1-T3, chưa code.` Duyệt plan xong mới cho code.
3. Xong bước: đánh dấu `[x]` cho bước, cập nhật bảng "Đang ở đâu" ở đầu file, ghi thay đổi vào mục 13 nếu có. Khi mọi bước đã xong, kiểm điều kiện "Xong khi" của việc lớn rồi đánh `[x]` cho việc lớn.

**Với Claude Code (quy tắc làm việc)**
- Làm đúng phạm vi task được giao; không tự mở rộng sang task khác.
- Logic lõi (matching, Q_proxy, T_proxy, mô hình chi phí, CRC, kiểm tra rò rỉ) phải có **unit test viết trước**.
- Không hard-code đường dẫn; mọi tham số đọc từ `configs/*.yaml`.
- Không được vi phạm mục 2 (Bất biến). Nếu task đòi phá một bất biến, **dừng lại và hỏi**.
- Mọi thứ đánh dấu `⚠ VERIFY` là giả định chưa kiểm chứng: kiểm chứng trước khi dựa vào.
- Khi sửa một quyết định ở mục 3, thêm một dòng vào mục 13.

---

## 1. Mục tiêu (một đoạn)

Với mỗi ảnh BDD100K và bộ box pre-label từ YOLO26 (pre-trained COCO, không fine-tune), dự đoán:
**Q** (chất lượng bộ nhãn, 0–1), **T_sửa** (giây để người sửa xong), **T_vẽ_mới**, và **số lỗi** (FP, FN, lệch, sai lớp).
T_sửa và T_vẽ_mới là thời gian **theo mô hình chi phí mô phỏng** (mục 8), không đo trên người; mọi kết luận về thời gian kèm **phân tích độ nhạy** theo khoảng hệ số (quyết định 2026-12-07, mục 13).
Sau đó định tuyến ảnh vào **Auto-Accept / Human Correction / Manual**, sao cho tổng thời gian người (theo mô hình chi phí) nhỏ nhất, tỷ lệ lỗi tồn dư trong Auto-Accept ≤ α = 2%, và ảnh nghi sót pedestrian/rider không bao giờ vào Auto-Accept.
**Bộ chấm chính** (2026-12-07) là **LightGBM** trên đặc trưng nhiều nguồn: thống kê box YOLO + hình học, chất lượng ảnh (OpenCV), DINOv3 tóm tắt, và **câu trả lời của Jev** (mô hình quyết định của TypeSafe AI, hỏi nhiều câu Noul / Score / Choice về chất lượng pre-label). Bộ chấm đoán Q và số lỗi từng loại; thời gian = số lỗi × **bảng đơn giá** (mục 8).
**Student** (mạng ~5M tham số trên đặc trưng **đóng băng** YOLO26 P3/P4/P5 + DINOv3 ViT-S/16) giữ làm **biến thể so sánh**. VLM không dùng (S3, mục 13).
**Cách đánh giá:** nhãn chuẩn BDD đóng vai **người gán mô phỏng** (simulated oracle) — cách làm chuẩn trong active learning / gán nhãn có người trong vòng lặp (Konyushkova et al. CVPR 2018; Adhikari & Huttunen ICPR 2020); không ai gán tay.

---

## 2. Bất biến — KHÔNG được phá

| # | Bất biến | Lý do |
|---|---|---|
| I1 | `splits.json` tạo **một lần** ở P1-T4, có sha256, commit vào repo. Không ai chia lại. | Chống rò rỉ, kết quả so sánh được |
| I2 | Ảnh `pilot_test_ids` **không xuất hiện** trong bất kỳ bước train, chọn hyperparameter, fit hệ số, calibration hay chọn ngưỡng nào. | Rò rỉ làm kết quả giả |
| I3 | Mọi script train/calib phải gọi `alce.data.splits.assert_no_leak()` trước khi chạy. | Bắt lỗi I2 tự động |
| I4 | YOLO26 **không fine-tune**; trọng số pre-trained COCO cố định một phiên bản (ghi hash). | Đó là mô hình pre-label thật |
| I5 | `τ_pre = 0.25` là ngưỡng conf cho **bộ nhãn người sửa thấy**; đổi = phải chạy lại toàn bộ target. | Target phụ thuộc trực tiếp |
| I6 | Class map COCO→BDD và ngưỡng kích thước tối thiểu (cạnh ngắn ≥ 10 px ảnh gốc) dùng **giống hệt** ở: matching GT, guideline CVAT, đánh giá. | Đếm FN phải nhất quán |
| I7 | VLM **không bao giờ** nằm trong đường online. Jev (API ngoài, 70–500 ms/lần) chạy ở **bước theo lô** trước khi định tuyến, không nằm trong đường ≤ 30 ms/ảnh; hệ thống phải có bản dự phòng **không Jev** khi API lỗi. | Latency |
| I8 | Schema ở mục 7 chỉ đổi qua PR có review + tăng version schema. | 5 người dùng chung dữ liệu |
| I9 | ~~Guideline CVAT + giao thức đo chốt ở P3-T1 **trước** khi đo ảnh đầu tiên được tính.~~ **Bỏ 2026-12-07**: không đo thời gian người (mục 13). Guideline CVAT chỉ còn dùng cho dịch vụ (P7). | — |

---

## 3. Quyết định đã chốt & giá trị mặc định

| Mục | Giá trị | Có thể đổi? |
|---|---|---|
| Detector | YOLO26-s, `imgsz=640`, rect (đầu vào ~640×384) | Chỉ trong ablation phụ |
| Lưu box | conf ≥ 0.05 (làm đặc trưng); pre-label = conf ≥ 0.25 | 0.05 đổi được; 0.25 xem I5 |
| Backbone phụ | DINOv3 ViT-S/16, ảnh 640×352 → 880 patch, đóng băng | Thay SigLIP 2 / DINOv2 nếu license/thời gian buộc |
| VLM teacher | ~~Qwen3-VL-8B-Instruct 4-bit~~ — **không dùng** (S3, mục 13 2026-12-07); thuộc tính ảnh lấy từ nhãn BDD | Có |
| Bộ chấm chính | **LightGBM** (mở rộng A0): Q (cross-entropy) + số lỗi FP / FN / n_loc / n_cls và n_GT (Poisson); Student A1–A4 là biến thể so sánh | Có |
| Jev | TypeSafe AI Jev, gọi qua API, chạy theo lô; câu hỏi Noul / Score / Choice về chất lượng pre-label; đầu vào JSON (box YOLO + thống kê), ảnh chỉ khi S7 cho thấy có ích (đọc ảnh còn thử nghiệm); phiên bản model + bộ câu hỏi ghim trong config | Bộ câu hỏi chốt ở S7 |
| Matching IoU | khớp ≥ 0.5; lệch vị trí nếu 0.5 ≤ IoU < 0.75 | Có (ghi vào mục 13) |
| Pilot | **1000 ảnh** trong `splits.json` giữ nguyên (I1) nhưng **không đo thời gian** (2026-12-07): `pilot_test_ids` (300) = tập kiểm tra cuối, chỉ dùng nhãn BDD; `pilot_train_ids` (700) dùng vào đâu xem mục 14 | Tập ảnh chốt ở P1-T4 (I1) |
| Chi phí thời gian | **Mô hình chi phí mô phỏng** (mục 8): hệ số lấy từ tài liệu đã công bố, mỗi hệ số có giá trị mặc định + khoảng thấp–cao; kết quả thời gian báo kèm phân tích độ nhạy (P3-V4) | Có, qua config |
| Pre-label | head **o2o** (one-to-one, top-k, không NMS) của YOLO26, conf ≥ τ_pre; head o2m chỉ lưu làm đặc trưng | Xem I5 |
| Đo CVAT | ~~50 ảnh/job, thời gian từng ảnh theo `change:frame`~~ — **bỏ 2026-12-07** (mục 13); công cụ đo giữ trong repo để tham khảo | — |
| α, π_max | α = 0.02; π_max = 0.10 cho pedestrian/rider | Có, qua config |
| Huấn luyện | Kaggle T4×2 (~30 h GPU/tuần/tài khoản, phiên ≤ 12 h, output ≤ 20 GB) | — |
| Suy luận/dev | RTX 4050 6 GB, TensorRT FP16 | — |
| Ngôn ngữ | Python 3.11, PyTorch | — |
| License | Repo công khai theo **AGPL-3.0** (do YOLO26) | Đổi chỉ khi có Enterprise License |

---

## 4. Những thứ PHẢI kiểm chứng trước (Phase 0 spikes)

Mỗi spike ra một ghi chú ngắn trong `docs/spikes/<tên>.md` (đã thử gì, kết quả, số đo, quyết định).

| ID | Câu hỏi | Kết quả cần có |
|---|---|---|
| S1 ⚠ | YOLO26-s: index các layer neck xuất P3/P4/P5? Số kênh C3/C4/C5 thật? Lấy được đầu ra **cả hai head** (one-to-one và one-to-many) bằng API nào? | Script `spikes/yolo_neck_and_head_hooks.py` in shape thật trên 5 ảnh; cách lấy 2 head |
| S2 ✅ | DINOv3 ViT-S/16: tên model trên Hugging Face, quy trình chấp nhận license, cách lấy patch token (bỏ CLS + register) | Shape `(1, 880, 384)` cho ảnh 640×352 |
| S3 ⚠ | Qwen3-VL-8B 4-bit trên Kaggle T4: giây/ảnh (2 ảnh/prompt), % JSON hợp lệ trên 20 ảnh, VRAM | Bảng số đo; chọn vLLM hay transformers |
| S4 ⚠ | Bản CVAT nhóm cài: log sự kiện có timestamp theo job không? Xuất bằng API nào? `segment_size=1` + gán assignee bằng `cvat-sdk` chạy được không? | 1 task 10 ảnh tạo bằng script, log thời gian xuất ra CSV |
| S5 ✅ | Latency trên RTX 4050: YOLO26-s và DINOv3-S ở PyTorch FP32 và TensorRT FP16 (warm-up 50 ảnh, đo P50/P95) | Bảng ms + VRAM; xác nhận ngân sách ≤ 30 ms |
| S6 ✅ | Dung lượng cache thật / ảnh (theo C3–C5 thật) → số shard Kaggle cần | Con số GB cho 10.000 ảnh |
| S7 ⚠ | Jev (thêm 2026-12-07): câu trả lời có khớp lỗi thật (nhãn BDD) không, và có thêm gì so với 64 thống kê? Gửi JSON hay cả ảnh? Giây/ảnh, chi phí 10.000 ảnh; điều khoản BDD100K có cho gửi ảnh lên API ngoài không | ~100 ảnh ngoài pilot_test: Spearman từng câu với FN / FP / q_proxy; LightGBM có / không Jev trên cùng tập; `docs/spikes/jev_quality_questions.md` |

---

## 5. Môi trường

- **Local (RTX 4050):** Python 3.11, CUDA theo driver; `uv` hoặc `conda`. Docker + NVIDIA Container Toolkit cho phần service.
- **Kaggle:** notebook mỏng, chỉ `pip install` repo (từ GitHub) rồi gọi CLI. **Không viết logic trong notebook.**
- Phụ thuộc chính (pin version thật sau S1–S5): `torch`, `torchvision`, `ultralytics`, `transformers`, `accelerate`, `bitsandbytes` hoặc `vllm`, `scipy`, `numpy`, `pandas`, `pyarrow`, `zarr`, `lightgbm`, `scikit-learn`, `mlflow`, `cvat-sdk`, `onnx`, `onnxruntime-gpu`, `tensorrt`, `fastapi`, `uvicorn`, `redis`, `rq` (hoặc `celery`), `psycopg`, `pydantic`, `pytest`, `ruff`.
- Seed: mọi script nhận `--seed`; mặc định 0; ablation chạy seeds {0, 1, 2}.

---

## 6. Cấu trúc repo

```
alce/
├── PROJECT_PLAN.md                # file này
├── README.md
├── LICENSE                        # AGPL-3.0
├── pyproject.toml
├── configs/
│   ├── paths.yaml                 # local / kaggle / server
│   ├── data.yaml                  # τ_pre, IoU, class map, min size
│   ├── student.yaml               # kiến trúc + loss weights
│   ├── train_stage1.yaml
│   ├── train_stage2.yaml
│   └── routing.yaml               # α, π_max, κ, lưới τ
├── src/alce/
│   ├── data/
│   │   ├── bdd_labels.py          # đọc nhãn BDD, thuộc tính
│   │   ├── class_mapping.py       # COCO→BDD (I6)
│   │   ├── yolo_inference.py      # chạy YOLO26, 2 head, hooks
│   │   ├── matching.py            # Hungarian + phân loại lỗi
│   │   ├── targets.py             # Q_proxy, T_proxy, fn_boxes
│   │   ├── splits.py              # tạo splits + assert_no_leak (I1–I3)
│   │   └── schemas.py             # pydantic/pyarrow schema (mục 7)
│   ├── features/
│   │   ├── cache_yolo.py          # P3/P4/P5 → zarr shard
│   │   ├── cache_dino.py
│   │   ├── box_tokens.py          # F_box, RoIAlign
│   │   ├── heatmap.py             # 12 kênh
│   │   └── image_statistics.py    # 64 thống kê
│   ├── vlm/
│   │   ├── prompt.py              # prompt + JSON schema
│   │   ├── run_teacher.py         # có checkpoint, chạy tiếp được
│   ├── pilot/
│   │   ├── sample.py              # lấy mẫu phân tầng → pilot_manifest.csv
│   │   ├── cvat_setup.py          # tạo task 50 ảnh/job, import nhãn, gán job
│   │   └── export_times.py        # log sự kiện → active_seconds (không dùng từ 2026-12-07)
│   ├── cost_model/                # (P3-V4) bảng đơn giá + phân tích độ nhạy
│   ├── jev/                       # (P2-V3) câu hỏi Jev, gọi API theo lô, có checkpoint
│   ├── baseline/
│   │   └── a0_lightgbm.py
│   ├── model/
│   │   ├── student.py             # 4 khối fusion + heads
│   │   ├── fn_queries.py
│   │   ├── losses.py
│   │   └── hungarian_set.py       # matching FN-query ↔ FN GT
│   ├── train/
│   │   ├── dataset.py             # đọc cache + augment nhãn
│   │   ├── stage1.py
│   │   └── stage2.py
│   ├── calibration/
│   │   ├── isotonic.py
│   │   ├── cqr.py                 # không dùng từ 2026-12-07 (bỏ T P90)
│   │   └── crc.py
│   ├── routing/
│   │   ├── policy.py
│   │   └── optimize.py            # chọn τ_manual
│   ├── evaluation/
│   │   ├── metrics.py
│   │   ├── bootstrap.py
│   │   └── simulate_routing.py
│   ├── export/
│   │   ├── to_onnx.py
│   │   └── build_trt.py
│   └── command_line.py            # `alce <lệnh>`
├── service/                       # production (Phase 7)
│   ├── api/  worker/  routing/  web/
│   └── docker-compose.yml
├── kaggle/                        # notebook mỏng, mỗi job một file
├── spikes/                        # code thử nghiệm Phase 0
├── tests/
│   ├── fixtures/                  # 20 ảnh + nhãn nhỏ để test nhanh
│   └── test_*.py
└── docs/
    ├── Ke_hoach_Nghien_cuu_...docx
    ├── spikes/
    └── cvat_guideline.md
```

---

## 7. Hợp đồng dữ liệu (schema v1)

Khóa chính chung: `image_id` (str, tên file BDD không đuôi). Lưu Parquet; ghi `schema_version` vào metadata file.

**images.parquet** — `image_id`, `width:int`, `height:int`, `timeofday:str`, `weather:str`, `scene:str`, `n_gt:int`, `stratum:str`

**yolo_preds.parquet** — `image_id`, `box_id:int`, `head:str{o2m,o2o}`, `cx,cy,w,h:float` (chuẩn hóa 0–1), `conf:float`, `coco_cls:int`, `bdd_cls:str|null`, `top2_margin:float` (p lớp chọn − p lớp khác cao nhất), `cls_entropy:float` (nats, trên 80 xác suất lớp chuẩn hóa), `is_prelabel:bool` (head o2o **và** conf ≥ τ_pre **và** bdd_cls khác null). `box_id` duy nhất trong ảnh: o2o trước rồi o2m, mỗi head xếp theo conf giảm dần. Metadata: `model_sha256`, `n_images`, `image_ids_sha256` (ảnh không có box nào thì không có dòng)

**targets.parquet** — `image_id`, `tp,fp,fn,n_loc,n_cls,n_dup:int` (`tp` gồm loc+cls, `fp` gồm dup), `n_ignored:int` (box trên GT nhỏ), `n_gt:int` (GT trừ vùng ignore; dùng cho ℓ_i), `q_proxy:float`, `t_proxy:float|null` (theo mô hình chi phí mục 8; trước P3-T7 là prior), `t_proxy_version:str`, `fn_boxes:str(JSON list [cx,cy,w,h,bdd_cls])`, `box_labels:str(JSON: box_id → tp|fp|loc|cls|dup|ignore, iou)`

**splits.json** (`configs/splits.json`) — `{stage1_ids, stage1_val_ids, pilot_train_ids, pilot_test_ids, calib_ids, created_at, sha256}`; 5 tập rời nhau, hợp lại = mọi ảnh có nhãn; `sha256` tính trên các danh sách id đã sắp xếp (không gồm `created_at`), giá trị đóng băng ghi ở `configs/data.yaml` → `splits.expected_sha256`

**pilot_manifest.csv** và **cvat_times.parquet** — không dùng từ 2026-12-07 (bỏ đo thời gian, mục 13); định nghĩa giữ lại để tham khảo.

**pilot_manifest.csv** (`configs/pilot_manifest.csv`, ghi một lần, sha256 đóng băng ở `configs/data.yaml` → `pilot.expected_sha256`) — `image_id, branch{correct,manual}, annotator, order:int, is_double:bool, is_both_branch:bool, split{pilot_train,pilot_test,warmup}`; một dòng = một lượt đo; `order` = vị trí trong task (annotator × warmup/correct/manual), job = khối 50 liên tiếp

**cvat_times.parquet** — `image_id, annotator, branch, job_id, active_seconds:float, n_events:int, n_actions:int, n_visits:int, start_ts, end_ts (timestamp ms UTC), excluded:bool, exclude_reason:str|null{warmup,in_progress,skimmed}, s_hat:float|null, t_norm:float|null` (null tới P3-T6); khóa `(image_id, annotator, branch)`; `excluded` ⇔ có `exclude_reason`

**jev_answers.parquet** (thêm 2026-12-07, định nghĩa chốt ở S7) — `image_id, jev_model_version:str, question_set_version:str, question_id:str, answer_kind:str{noul,score,choice}, answer_value:str|null, probability:float|null, error:str|null`; khóa `(image_id, question_id)`; chạy lại bỏ qua cặp đã có

**vlm_labels.jsonl** (không dùng) — mỗi dòng: `image_id, teacher, sample_idx, valid_json:bool, verdict:{occlusion_level, scene_difficulty, lighting}, agree_score:float|null`

**predictions.parquet** — `image_id, model_version, fold:int|null, q_hat, q_cal, t50, t_manual, n_fp_hat, n_fn_hat, n_loc_hat, n_cls_hat, p_fn_person, route:str` (bỏ `t90`, `t90_cqr` ngày 2026-12-07; file chưa từng được ghi)

**Feature cache** — zarr, một store mỗi shard: `yolo_p3`, `yolo_p45`, `dino`; mảng fp16 index theo `image_id`; kèm `manifest.json` (shape, dtype, model hash, ngày tạo).

---

## 8. Định nghĩa lõi (viết thành code đúng như dưới)

**Class map (I6)**
```python
COCO_TO_BDD = {"person": "pedestrian", "bicycle": "bicycle", "car": "car",
               "motorcycle": "motorcycle", "bus": "bus", "train": "train",
               "truck": "truck", "traffic light": "traffic light",
               "stop sign": "traffic sign"}
# lớp COCO khác → bdd_cls = None (vẫn lưu, cờ unmappable)
BDD_CLASSES = ["pedestrian","rider","car","truck","bus","train",
               "motorcycle","bicycle","traffic light","traffic sign"]
MIN_SIDE_PX = 10   # cạnh ngắn trên ảnh gốc 1280x720; GT nhỏ hơn bị bỏ qua khi đếm FN
```

**Matching & phân loại lỗi** (chỉ trên box `is_prelabel`, head **o2o**)
0. Đầu vào chỉ gồm box người sửa thấy: box lớp unmappable (`bdd_cls=None`) **bị loại** khỏi pre-label (không vào CVAT, không vào matching).
1. Cost = 1 − IoU, ma trận (box × GT), **không xét lớp**; `scipy.optimize.linear_sum_assignment`. Cặp IoU < 0.5 nhận cost cấm (> tổng mọi cost hợp lệ) để solver ưu tiên **số cặp hợp lệ** trước, IoU sau.
2. Cặp khớp có IoU < 0.5 → hủy cặp (box thành FP, GT thành FN).
3. Cặp IoU ≥ 0.5: khác lớp → `cls`; cùng lớp và IoU < 0.75 → `loc`; còn lại → TP. **Cả ba tính vào `tp`**; `n_cls`, `n_loc` là cờ con trong tp.
4. Box không khớp: nếu IoU ≥ 0.5 với một GT đã khớp → `dup` (**tính vào `fp`**, cờ con `n_dup`); nếu IoU ≥ 0.5 với GT nhỏ → `ignore`; ngược lại → FP.
5. GT không khớp → FN (lưu tọa độ vào `fn_boxes`). GT có cạnh ngắn < `MIN_SIDE_PX` là **vùng ignore**: không bao giờ là FN, không tham gia ghép, box nằm trên nó không tính TP/FP.

**Q_proxy**
```
q_proxy = 2*TP / (2*TP + FP + FN + 0.5*n_loc + 0.5*n_cls)   # 0 box & 0 GT → 1.0
```

**T_proxy**
```
t_proxy = t0 + a*FP + b*n_loc + c*n_cls + d*FN + e*TP
```
**Không fit từ số đo** (bỏ đo thời gian, 2026-12-07). **Bảng đơn giá** (giây; mặc định = prior hiện tại; P3-T7 chốt và ghi vào `configs/` kèm nguồn):

| Hệ số | Thao tác | Mặc định | Khoảng [thấp, cao] | Nguồn |
|---|---|---|---|---|
| `d` | vẽ thêm một vật bị sót (FN) | 25 | 7 – 34,5 | 7 s extreme clicking; 34,5 s = 25,5 vẽ + 9 kiểm (Papadopoulos et al. ICCV 2017, CVPR 2017) |
| `e` | xem qua một box đúng (TP) | 2 | 1 – 4,5 | 4,5 s xác nhận một box (Papadopoulos et al. ICCV 2017, bảng 2) ⚠ VERIFY |
| `a` | xóa một box thừa (FP) | 3 | 2 – 5 | ⚠ chưa có nguồn — P3-T7 tìm |
| `b` | chỉnh một box lệch | 6 | 4 – 10 | ⚠ chưa có nguồn |
| `c` | đổi lớp sai | 4 | 2 – 6 | ⚠ chưa có nguồn |
| `t0` | mở + nhìn tổng thể ảnh | 10 | 5 – 15 | ⚠ chưa có nguồn |

Số lỗi lúc chạy là số **dự đoán** của bộ chấm; lúc đánh giá là số **thật** từ nhãn BDD (người gán mô phỏng).

**T_manual (vẽ mới từ đầu)**
```
t_manual = m0 + m1*n_GT
```
Mặc định `m0 = t0`, `m1 = d` (vẽ mỗi vật như vẽ một vật bị sót), cùng khoảng; chốt ở P3-T7.

**Phân tích độ nhạy** — mọi kết quả thời gian (%TS so với B0/B1, τ_manual) tính lại trên nhiều bộ hệ số lấy trong khoảng [thấp, cao]; báo trung vị + khoảng, và kiểm thứ hạng các chính sách có giữ nguyên không. Lỗi tồn dư Auto-Accept (CRC) không phụ thuộc hệ số.

~~**Chuẩn hóa annotator**~~ — bỏ 2026-12-07 (không có số đo người).

**Lỗi tồn dư một ảnh (cho CRC)**
```
ℓ_i = (FP + FN + n_loc + n_cls) / max(1, n_GT + FP)        ∈ [0, 1]
```

**CRC chọn τ_accept**
```
R̂(τ) = (1/n) Σ_i 1[q_cal_i ≥ τ] · ℓ_i
τ_accept = min{ τ : (n/(n+1))·R̂(τ) + 1/(n+1) ≤ α }
```

**Định tuyến**
```
if p_fn_person > π_max:            không được Auto-Accept
if q_cal ≥ τ_accept (và được phép): AUTO_ACCEPT
elif t_sửa / t_manual ≥ τ_manual:   MANUAL
else:                               CORRECTION
```

---

## 9. Các phase và việc lớn

Ký hiệu tuần theo lộ trình 12 tuần. Owner: TV1 Data&GT · TV2 Pilot CVAT · TV3 VLM · TV4 Student · TV5 Routing&Product.

**Việc lớn và bước** (gộp ngày 2026-12-07, xem mục 13):
- **Việc lớn** (tên dễ hiểu đứng trước, mã `P1-V2` đứng sau) là đơn vị lập kế hoạch, phân công và báo cáo tiến độ. Mỗi việc có một owner chính và một điều kiện **Xong khi**. Việc được đánh `[x]` khi mọi bước con đã `[x]`.
- **Bước** (`P1-T4`…, mã cũ giữ nguyên) là đơn vị của **một phiên Claude Code và một commit**. Mã bước vẫn dùng trong commit message và mục 13.

### Khởi động, dữ liệu, thử mô hình · Phase 0 (Tuần 1) · Mốc M0

- [x] **Nền tảng dự án + dữ liệu BDD** · `P0-V1` (TV4, TV1). **Xong khi:** `pytest` và `alce --help` chạy; đọc được 10.000 ảnh BDD, số GT theo lớp khớp thống kê chính thức (±0).
  - [x] **P0-T1** Dựng repo theo mục 6, `pyproject`, `ruff`, `pytest`, CI chạy test.
  - [x] **P0-T2** Tải BDD100K val, viết `bdd_labels.py`, tạo `tests/fixtures/` 20 ảnh + nhãn.
- [ ] **Thử các mô hình, đo tốc độ** · `P0-V2` (TV1, TV3, TV5). **Xong khi:** mỗi spike có ghi chú trong `docs/spikes/` với số đo thật (mục 4), và DINOv3 / VLM / ngân sách latency được chốt hoặc chọn phương án lùi (ROADMAP §6).
  - [x] **P0-T3** Spike S1: `docs/spikes/yolo_neck_and_head_hooks.md` có shape thật + cách lấy 2 head.
  - [ ] **P0-T4** Spike S2 (DINOv3), S3 (Qwen3-VL trên Kaggle T4). — S3: script + notebook `kaggle/spike_s3_qwen3_vl.ipynb` xong, pipeline chạy thử bằng Qwen3-VL-2B trên RTX 4050 (`docs/spikes/qwen3_vl_on_kaggle_t4.md`); 8B trên T4 đo với prompt v2 (2026-12-07): JSON 100%, 4-bit batch 4 = 14,5 s/ảnh, nhưng chép câu trả lời mẫu → prompt v3; **còn chờ** đo lại cấu hình B với v3. S2 **xong** 2026-12-07: `(1, 880, 384)`, 0,645 MiB/ảnh fp16, 12 ms PyTorch fp16 (`docs/spikes/dinov3_patch_tokens.md`).
  - [x] **P0-T6** Spike S5 (latency RTX 4050). — 2026-12-07: chuỗi TensorRT FP16 YOLO → DINO → Student (bản thay thế 5,2 M) P50 15,6 ms / P95 18,3 ms ≤ 30 ms; DINO fp16 cần LayerNorm + attention ở fp32 (`docs/spikes/latency_rtx4050.md`).
- [x] **Dựng CVAT, chốt hướng dẫn gán nhãn và cách đo** · `P0-V3` (TV2, cả nhóm). **Xong khi:** S4 tạo task + xuất log thời gian bằng script; quy tắc vẽ và giao thức đo được chốt, ghi mục 13.
  - [x] **P0-T5** Dựng CVAT, spike S4, viết bản nháp `docs/cvat_guideline.md`.
  - [x] **P0-T7** Họp chốt guideline + giá trị mục 3 — chốt với lead 2026-12-06 (biên bản họp đã gộp vào mục 13 và `docs/cvat_guideline.md`); DINOv3 / VLM / latency / π_max chờ S2, S3, S5.

### Nhãn mục tiêu, chia tập, mô hình cơ sở · Phase 1 (Tuần 1–2) · Mốc M1

- [x] **Pre-label YOLO + so với nhãn thật** · `P1-V1` (TV1). **Xong khi:** `yolo_preds.parquet` và `targets.parquet` validate theo schema, chạy lại giống hệt; phân phối q_proxy và FN theo lớp được in ra.
  - [x] **P1-T1** `class_mapping.py`, `yolo_inference.py`: chạy YOLO26-s trên 10.000 ảnh → `yolo_preds.parquet`. Đếm box hợp lý.
  - [x] **P1-T2** `matching.py` **test trước**: case tham lam-sai (P₁: 0.70/0.60, P₂: 0.65/0.00 → phải ra 2 TP), dup, cls, loc, ảnh rỗng.
  - [x] **P1-T3** `targets.py` → `targets.parquet` (t_proxy theo prior); traffic sign có FN cao (kỳ vọng do I6).
- [x] **Chia tập dữ liệu + mô hình cơ sở** · `P1-V2` (TV1). **Xong khi:** `splits.json` commit kèm sha256 (I1), `assert_no_leak` có test, phân phối tầng của pilot ≈ toàn tập; có Spearman/MAE của A0 trên tập kiểm tra nội bộ (không đụng pilot_test).
  - [x] **P1-T4** `pilot/sample.py` + `splits.py`: chọn pilot phân tầng (timeofday × weather × tam phân vị mật độ box), chia 70/30, chọn `calib_ids` (≥ 2.000 ảnh ngoài pilot). Tạo `splits.json` + sha256, **commit (I1)**.
  - [x] **P1-T5** `features/image_statistics.py` (64 thống kê) + `baseline/a0_lightgbm.py` dự đoán q_proxy và t_proxy.

### Đặc trưng ảnh và mô hình thầy · Phase 2 (Tuần 2–5) · Mốc M2

- [x] **Trích sẵn đặc trưng ảnh** · `P2-V1` (TV4). **Xong khi:** đọc ngẫu nhiên 100 ảnh từ cache khớp với tính lại trực tiếp (sai số fp16).
  - [x] **P2-T1** `cache_yolo.py`, `cache_dino.py`, chạy trên Kaggle, chia shard theo S6 (mỗi shard ≤ 18 GB) → Kaggle Datasets `alce-feat-<loại>-v1`. — code xong 2026-12-07 (`alce features cache --shard i/N`, `alce features verify-cache`, notebook `kaggle/feature_cache.ipynb`; YOLO dùng lại `YoloRunner` nên không tách `cache_yolo.py`). Chạy thử 300 ảnh trên RTX 4050: 13,8 ảnh/s (10k ảnh ≈ 12 phút), ~2 MB/ảnh, kiểm 100 ảnh **đạt**; Chạy đủ 2 shard trên Kaggle T4 2026-12-07 (~10 GB/shard, `verify-cache` đạt) → dataset riêng tư `alce-feat-v1-shard1`, `alce-feat-v1-shard2` (kèm `DINOv3_LICENSE.md`), chia sẻ 5 thành viên.
- [x] **Mô hình VLM làm "thầy"** · `P2-V2` (TV3). **Đóng 2026-12-07 — không dùng VLM** (S3 + mục 13): VLM không tìm được lỗi box / vật sót; thuộc tính ảnh chỉ ánh sáng đúng, mà BDD có sẵn. Student học thuộc tính từ nhãn BDD (`alce.data.scene_attributes`).
  - [x] **P2-T2** `prompt.py` (JSON schema cố định). — prompt v1→v4 thử ở S3 (`docs/spikes/qwen3_vl_on_kaggle_t4.md`); dừng 2026-12-07, không cần duyệt thêm.
  - [x] **P2-T3** `run_teacher.py` có checkpoint JSONL, chạy tiếp sau khi phiên Kaggle bị ngắt. — code xong 2026-12-07 (`alce vlm run-teacher`, `alce vlm merge-teacher`, `kaggle/vlm_teacher.ipynb`); **không chạy thật** (quyết định mục 13).
  - [x] **P2-T4** Độ khớp VLM — thay bằng phép so của S3 v4 (60 ảnh, thuộc tính VLM vs thông tin BDD: ánh sáng tốt, che khuất Spearman 0,23, độ khó ~0); không viết `agreement.py`.
- [ ] **Jev đánh giá chất lượng pre-label** · `P2-V3` (TV3, thêm 2026-12-07). **Xong khi:** S7 có ghi chú + bộ câu hỏi chốt; `jev_answers.parquet` đủ 10.000 ảnh (hoặc tập con chốt ở S7) validate theo schema mục 7.
  - [ ] **P2-T5** Spike S7: `jev/questions.py` (bộ câu hỏi có phiên bản, vd "có sót người đi bộ / xe không" Noul, "chất lượng bộ box" Score, "loại lỗi nhiều nhất" Choice), gọi Jev trên ~100 ảnh `stage1_ids`, so với lỗi thật; kiểm điều khoản BDD100K trước khi gửi ảnh. API key đọc từ `.env`, không commit.
  - [ ] **P2-T6** `jev/run_questions.py`: chạy theo lô, ghi sau mỗi lô, chạy lại bỏ qua cặp đã có, `--shard i/N`, `--time-limit-hours`, thử lại khi API lỗi → `jev_answers.parquet`; `alce jev run` / `alce jev merge`.

### Mô hình chi phí thời gian · Phase 3 (Tuần 3–8)

> **2026-12-07: bỏ hẳn đo thời gian người** (mục 13). P3-V1, P3-V2, P3-V3 đóng; code đã viết (`cvat_setup`, `export_times`, `merge-times`, gói pilot) giữ trong repo, không chạy.

- [x] ~~**Chuẩn bị đo thời gian gán nhãn** · `P3-V1`~~ — **bỏ**. P3-T2 (tạo task CVAT) và code P3-T4 (xuất thời gian) đã xong trước khi bỏ; P3-T1 (khóa giao thức) không làm.
- [x] ~~**Đo thời gian gán nhãn (cả nhóm)** · `P3-V2`~~ (P3-T5) — **bỏ**.
- [x] ~~**Ước lượng công thức thời gian từ số đo** · `P3-V3`~~ (P3-T6 `normalize.py` + `fit_cost.py`) — **bỏ**.
- [ ] **Mô hình chi phí thời gian + phân tích độ nhạy** · `P3-V4` (TV2). **Xong khi:** mỗi hệ số của T_proxy và T_manual (mục 8) có giá trị mặc định + khoảng [thấp, cao] kèm nguồn; `targets.parquet` tính lại theo giá trị mặc định, `t_proxy_version` tăng; hàm quét độ nhạy có test và được P6-T2 dùng.
  - [ ] **P3-T7** Chốt hệ số từ tài liệu đã công bố về thời gian vẽ / sửa box (gợi ý tra: Papadopoulos et al. 2017 "extreme clicking"; Su et al. 2012 — kiểm lại số liệu khi viết), ghi vào config kèm nguồn; tính lại `t_proxy` và thêm T_manual. Đổi cột `targets.parquet` thì theo I8 (tăng `SCHEMA_VERSION`).
  - [ ] **P3-T8** `cost_model/sensitivity.py`: nhận bộ hệ số (mặc định hoặc lấy mẫu trong khoảng), tính lại thời gian từ số lỗi, trả kết quả định tuyến theo từng bộ. Test: hệ số cố định → khớp công thức; khoảng rỗng → đúng giá trị mặc định.

### Huấn luyện mô hình chính · Phase 4 (Tuần 4–7) · Mốc M3

- [ ] **Bộ chấm chính LightGBM** · `P4-V2` (TV1, thêm 2026-12-07). **Xong khi:** trên `stage1_val_ids` có Spearman/MAE cho Q, từng loại lỗi, và thời gian (cách "số lỗi × đơn giá" so với cách đoán thẳng t_proxy); bảng biến thể L0–L3; mô hình lưu kèm phiên bản đặc trưng.
  - [ ] **P4-T6** Mở rộng `baseline/a0_lightgbm.py` thành bộ chấm: thêm mục tiêu `fp, fn, n_loc, n_cls, n_gt` (Poisson) và `has_fn_person` (≥ 1 FN pedestrian/rider, cross-entropy → `p_fn_person`); thời gian sửa / vẽ lại = số lỗi dự đoán × bảng đơn giá (dùng `cost_model`). Biến thể **L0** = A0 hiện có, **L1** = L0 + mục tiêu số lỗi. Test trước cho phần đổi số lỗi → giây.
  - [ ] **P4-T7** Biến thể **L2** = L1 + DINOv3 tóm tắt (CLS 384 chiều từ cache, tùy chọn giảm chiều PCA fit trên train).
  - [ ] **P4-T8** Biến thể **L3** = L2 + câu trả lời Jev (cần P2-T6). Ảnh thiếu câu trả lời → giá trị trống (LightGBM xử lý được); báo cả L3 trên ảnh có Jev đầy đủ.
- [ ] **Huấn luyện Student (biến thể so sánh)** · `P4-V1` (TV4). **Xong khi:** A1–A4 chạy xong trên Kaggle, có Spearman/MAE trên cùng tập với bộ chấm LightGBM (Student vượt hay không đều là kết quả).
  - [x] **P4-T1** `train/dataset.py`: đọc cache + box tokens + heatmap + stats; augment nhãn (xóa box → FN giả, jitter → loc, đổi lớp, chèn box giả) và **tính lại target từ GT**. Test: xóa 1 TP thì fn tăng 1. — 2026-12-07: `train/dataset.py` (`StudentDataset`, `collate_student_batch` → đầu vào Student + `StudentTargets`), `train/augment.py`, `features/box_tokens.py` (F_box 24), `features/heatmap.py` (12 kênh trên lưới P3). Không augment: target + 64 thống kê tính lại **khớp hệt** `targets.parquet` / `image_statistics.parquet` trên cả 10.000 ảnh. ~10 ms/mẫu (chưa tính đọc cache). `tests/test_augment.py` + `tests/test_training_dataset.py` (18 test, 1 slow).
  - [x] **P4-T2** `model/student.py` theo mục 10; forward chạy với batch giả, đếm tham số trong khoảng 3–5M. — 2026-12-07: **4,86 M** tham số (`attention.py`, `fn_queries.py`, `token_geometry.py`, `student.py`; `tests/test_student_shapes.py` 14 test: shape mọi head, ảnh không box, đổi thứ tự box, thêm ô đệm, gradient tới mọi tham số, RoIAlign khớp torchvision, ONNX không cần plugin). TensorRT fp16 trên RTX 4050 (trọng số ngẫu nhiên): P50 3,3 / P95 4,7 ms, không NaN, cosine 0,9996.
  - [x] **P4-T3** `losses.py` + `hungarian_set.py`, có test cho pinball, RankNet, Poisson. — 2026-12-07: `StudentLoss` cộng 8 thành phần mục 10 theo λ trong `train_stage*.yaml`; mỗi nhóm nhãn tùy chọn + mặt nạ theo ảnh (NaN = thiếu); `tests/test_losses.py` 16 test (giá trị tính tay, cực tiểu pinball = phân vị 0,9, RankNet theo biên/nhóm, Poisson, KL, GIoU, Hungarian, loss FN ≈ 0 khi đoán đúng, gradient hữu hạn).
  - [ ] **P4-T4** `stage1.py` + MLflow; huấn luyện A1 → A2 → A3 → A4 trên Kaggle. — code xong 2026-12-07: `train/stage1.py`, lệnh `alce train stage1 --variant A1..A4`, notebook `kaggle/train_stage1.ipynb`, `tests/test_stage1.py` (7 test: biến thể, lịch lr, metric, tìm store, huấn luyện + chạy tiếp, giới hạn giờ). Chạy thử trên RTX 4050 với cache 600 ảnh (381 train / 37 val): A1, A4 chạy hết, chạy tiếp từ checkpoint đúng, MLflow ghi đủ; ~28 ms/ảnh đọc + dựng mẫu. **Còn chờ** chạy A1–A4 trên Kaggle.
  - [ ] **P4-T5** Bỏ T P90 khỏi Student (head `time_p90`, loss pinball 0,9) và khỏi metric / tóm tắt của `stage1.py`; cập nhật test. Làm **trước** khi chạy A1–A4 trên Kaggle (quyết định 2026-12-07, mục 13).

### Tinh chỉnh, hiệu chỉnh, định tuyến · Phase 5 (Tuần 8–9) · Mốc M4

- [ ] **Tinh chỉnh, hiệu chỉnh, định tuyến** · `P5-V1` (TV4, TV5). **Xong khi:** có bộ ngưỡng routing (τ_accept, τ_manual) gắn với model_version.
  - [x] ~~**P5-T1** `stage2.py`: tinh chỉnh trên thời gian đo ở pilot_train~~ — **bỏ** 2026-12-07 (không có số đo người, mục 13).
  - [x] **P5-T2** `calibration/isotonic.py`, `cqr.py`, `crc.py` (test: R̂(τ) không tăng theo τ). — 2026-12-07: isotonic (PAV numpy, nội suy tuyến tính, lưu/đọc JSON), CQR một phía trên log1p giây, CRC chọn τ_accept theo đúng mục 8 (+ mặt nạ ảnh không được Auto-Accept); `split_calibration_ids` chia calib 50/50 cho isotonic / CRC. `tests/test_crc.py` (8 test: công thức ℓ_i, R̂ không tăng, τ thỏa bất đẳng thức và nhỏ nhất, bảo đảm trên ảnh mới qua 200 lần rút, n quá nhỏ → không nhận ảnh nào, mặt nạ người đi bộ) + `tests/test_calibration.py` (7 test). CQR (T90) không dùng nữa từ 2026-12-07.
  - [ ] **P5-T3** `routing/optimize.py`: τ_accept từ CRC, quét τ_manual 0.6→1.6 bước 0.05 trên dữ liệu calib. Lưu bộ ngưỡng gắn với model_version. Bộ chấm mặc định: LightGBM tốt nhất trong L0–L3; nếu dùng L3 thì lưu thêm bộ ngưỡng của bản không Jev (dự phòng, I7).

### Đánh giá · Phase 6 (Tuần 10–11) · Mốc M5

- [ ] **Đánh giá và so sánh biến thể** · `P6-V1` (TV5, TV1, TV4). **Xong khi:** có bảng A0–A9 × 3 seed, kết quả định tuyến trên pilot_test có bootstrap **và phân tích độ nhạy theo hệ số chi phí**, latency end-to-end.
  - [ ] **P6-T1** Chạy A0–A9 × 3 seed theo bảng ablation ở Chương 7.3 bản Word.
  - [ ] **P6-T2** `simulate_routing.py` trên **pilot_test**: %TS so với B0/B1 (thời gian theo mô hình chi phí, quét độ nhạy bằng P3-T8: trung vị + khoảng, thứ hạng chính sách có giữ không), lỗi tồn dư Auto-Accept, mAP bộ nhãn cuối; bootstrap 1.000 lần.
  - [ ] **P6-T3** Đo latency end-to-end TensorRT FP16 trên RTX 4050 (P50/P95, VRAM); thời gian chạy Jev theo lô đo riêng.
  - [ ] **P6-T4** Mốc so sánh **ObjectLab** (Tkachenko et al. 2023, thư viện cleanlab): điểm chất lượng nhãn từng ảnh từ box YOLO + xác suất lớp, so Spearman với q_proxy và kết quả định tuyến khi dùng điểm này thay Q.
  - [ ] **P6-T5** (tùy chọn) **Active learning cho bộ chấm**: đường "chất lượng bộ chấm theo số ảnh có nhãn chuẩn" (vd 250 → 6.300 ảnh stage1), chọn ảnh ngẫu nhiên vs chọn ảnh bộ chấm phân vân nhất; mô phỏng hoàn toàn trên BDD.

### Sản phẩm chạy thật · Phase 7 (Tuần 5–11, song song)

- [ ] **Đóng gói mô hình thành dịch vụ** · `P7-V1` (TV5). **Xong khi:** docker-compose chạy được trên RTX 4050, `POST /v1/predict` trả kết quả từ TensorRT; sai lệch Q giữa PyTorch và TRT < 0.01 trên 100 ảnh.
  - [ ] **P7-T1** Export ONNX → TensorRT (`build_trt.py` chạy **trên máy đích**), so 100 ảnh PyTorch vs TRT.
  - [ ] **P7-T2** FastAPI: `POST /v1/predict`, `POST /v1/batches`, `GET /v1/batches/{id}`, `POST /v1/batches/{id}/dispatch`, `GET/PUT /v1/policies`, `POST /v1/cvat/webhook`, `/healthz`, `/metrics`.
  - [ ] **P7-T3** Worker GPU + Redis queue; Postgres + MinIO.
- [ ] **Nối CVAT, giao diện web, chạy thử thật** · `P7-V2` (TV2, TV5). **Xong khi:** shadow mode chạy ≥ 300 ảnh, có dashboard theo dõi.
  - [ ] **P7-T4** Dispatch sang CVAT (task Correction / Manual / Audit 3%).
  - [ ] **P7-T5** Web UI: Tổng quan, Lô, Chi tiết ảnh (overlay điểm FN nghi ngờ), Chính sách (what-if), Model.
  - [ ] **P7-T6** Shadow mode ≥ 300 ảnh; Prometheus + Grafana.

### Báo cáo và bàn giao · Phase 8 (Tuần 12) · Mốc M6

- [ ] **Báo cáo và bàn giao** · `P8-V1` (cả nhóm). **Xong khi:** có báo cáo kết quả, demo, model card, hướng dẫn vận hành.

---

## 10. Tham chiếu kiến trúc Student (tóm tắt để code)

- d = 256, 8 head attention, mọi khối 2 tầng.
- **Đầu vào:** P4+P5 → Conv1×1 → token (B×1200×256) + level embedding; P3 → RoIAlign và "bản đồ lệch pha"; DINOv3 patch → Linear 384→256 (B×880×256) + CLS; box tokens B×100×F_box (+ mask) → MLP→256; heatmap B×12×48×80 ghép P3 chiếu → Conv3×3 → B×256×48×80; stats B×64 → MLP→256.
- **Khối ①** cross-attn box→(DINO + P4/P5), bias `−β·(1 − M_k)` với M_k = vùng box mở rộng ×1.5; head per-box: p_TP, IoU_hat, p_swapped.
- **Khối ②** self-attn giữa box, không positional encoding thứ tự, có key padding mask.
- **Khối ③** 24 FN-query cross-attn lên patch, bias `−γ·coverage`; mỗi query: p_obj, lớp (11), box (cx,cy,w,h); `n_fn_hat = Σ p_obj`.
- **Khối ④** attention-pool → z_img, z_box, z_fn, z_stat; `g = sigmoid(W_g[z...])`; `z = Σ g_k ⊙ z_k` → MLP 256→256→256.
- **Heads:** Q (logit), log T (P50; P90 bỏ 2026-12-07, P4-T5), T_manual, đếm Poisson (4), ngữ cảnh từ nhãn BDD: thời điểm (3 lớp), thời tiết (6), loại đường (6), tỉ lệ vật bị che (1 logit). (Head distill VLM đã bỏ 2026-12-07, mục 13.)
- **Loss:** `L = λ_T·Huber_δ=0.3(log1p) + λ_R·RankNet(m=0.05) + λ_Q·BCE + λ_C·Poisson + λ_B·(BCE+SmoothL1+BCE) + λ_F·(Focal+CE+L1+GIoU, Hungarian) + λ_A·(CE thời điểm/thời tiết/loại đường + BCE tỉ lệ che)`.
- **λ Giai đoạn 1:** T 1, R 0.5, Q 0.5, C 0.5, B 0.5, F 1, A 0.2. (Giai đoạn 2 bỏ 2026-12-07.)
- **Optim:** AdamW lr 3e-4 cosine, 30–50 epoch, batch 64.

---

## 11. Kiểm thử bắt buộc

| Test | Nội dung |
|---|---|
| `test_matching.py` | case tham lam-sai, dup, cls, loc, IoU < 0.5, ảnh 0 box, ảnh 0 GT |
| `test_targets.py` | q_proxy các ca biên; t_proxy với hệ số đã biết |
| `test_splits.py` | `assert_no_leak` ném lỗi khi giao khác rỗng; sha256 khớp |
| `test_cost_model.py` | hệ số cố định → khớp công thức mục 8; quét độ nhạy với khoảng rỗng → đúng giá trị mặc định |
| `test_crc.py` | R̂(τ) không tăng; τ chọn ra thỏa bất đẳng thức |
| `test_augment.py` | xóa 1 TP → fn +1; jitter → loc tăng hoặc TP→FP+FN |
| `test_student_shapes.py` | forward với batch giả, shape mọi head, số tham số |
| `test_schemas.py` | mọi file mục 7 validate được |
| Smoke | `alce smoke` chạy toàn pipeline trên 20 ảnh fixture < 5 phút trên CPU/GPU nhỏ |

---

## 12. Quy ước làm việc

- Nhánh: chỉ hai nhánh.
  - `dev`: mọi người commit thẳng hằng ngày. Trước khi push: `git pull --rebase`, chạy `ruff check .` và `pytest`. CI chạy trên mỗi push.
  - `main`: chỉ nhận `dev` qua PR khi đạt mốc (M0…M6), CI xanh; luôn chạy được, dùng cho demo/nộp.
  - Task chạm bất biến (P1-T4 splits, schema mục 7, class map): báo cả nhóm và nhờ 1 người đọc commit trước khi dùng kết quả.
- Commit message: `P1-T2: Hungarian matching + tests`.
- Đặt tên: tên file, hàm, biến, lệnh CLI và khóa config viết **đầy đủ, nói rõ làm gì** (`load_bdd_labels`, `compute_q_proxy`, `ground_truth_boxes`), không viết tắt (`cfg`, `gt`, `img`, `cls`, `infer`, `stats`…). Được giữ: thuật ngữ chuẩn (TP/FP/FN, IoU, BDD, YOLO, VLM, NMS, COCO, JSON, CVAT, ONNX, CRC, CQR, o2o/o2m), tên cột schema mục 7 (`tp`, `n_loc`, `bdd_cls`, `cx`, `conf`…) và ký hiệu trong plan (`tau_pre`, `q_proxy`, `t_proxy`).
- Mọi thí nghiệm log MLflow: config, git commit, version dataset/cache, seed, metric.
- Kaggle Dataset tên `alce-<loại>-v<số>`; mỗi tài khoản dùng cho việc của chính người đó.
- Notebook Kaggle chỉ: cài repo theo commit cố định → gọi `alce <lệnh>` → lưu output.
- Không commit dữ liệu BDD, trọng số, cache vào Git. Ngoại lệ duy nhất: `tests/fixtures/bdd/` (20 ảnh + nhãn, ~1,2 MB) cho test và `alce smoke`.

### "Sai đâu sửa đó" — áp dụng thế nào

| Sửa thoải mái khi phát hiện sai | Phải chốt đúng từ đầu (sửa rất đắt) |
|---|---|
| Kiến trúc Student, số tầng, d, λ, lr | `splits.json` (I1–I3) |
| Prompt VLM, số mẫu VLM; hệ số mô hình chi phí (luôn kèm phân tích độ nhạy) | — |
| Đặc trưng thống kê, augment | Class map + ngưỡng kích thước (I6) — đổi là phải tính lại toàn bộ target |
| Giao diện web, API | τ_pre (I5) |
| Lưới τ, α, π_max | Schema dữ liệu (I8) — 5 người đang dùng |

---

## 13. Nhật ký quyết định

| Ngày | Task | Quyết định / thay đổi | Lý do | Người |
|---|---|---|---|---|
| 2026-12-06 | — | Khởi tạo plan v1 | — | — |
| 2026-12-06 | — | Thêm `docs/ROADMAP.md`: lịch theo ngày (T1 = 07/12/2026), Gantt, đường găng, ngân sách GPU, cổng go/no-go; M4 kéo lên 02/02 vì Tết (06/02/2027) | Plan v1 thiếu lịch + phụ thuộc | Trưởng nhóm |
| 2026-12-06 | P0-T1 | Môi trường: dùng Python có sẵn (local 3.13) + `venv`/`pip`, không bắt buộc `uv`/`conda`; mã giữ cú pháp py311, CI chạy 3.11 và 3.13. Config đóng gói vào wheel (`alce/_configs`) để Kaggle cài không-editable vẫn đọc được. CLI dùng `typer`. | Mục 3/5 chỉ là đề xuất môi trường; Kaggle cần 3.11 | Trưởng nhóm |
| 2026-12-06 | P1-T2 | GT nhỏ hơn MIN_SIDE_PX = **vùng ignore** (box trùng lên không thành FP); nhãn box mới `ignore` trong `box_labels` | Không phạt oan detector khi bắt đúng vật nhỏ | Trưởng nhóm |
| 2026-12-06 | P1-T2 | Box lớp unmappable **loại khỏi pre-label** (không CVAT, không matching; vẫn lưu ở yolo_preds) | Người sửa không thấy thì không tốn thời gian | Trưởng nhóm |
| 2026-12-06 | P1-T2 | Hungarian dùng cost cấm cho cặp IoU < 0.5 (thay vì hủy sau) | 1−IoU thuần có thể đổi 1 cặp hợp lệ lấy 1 cặp bị hủy (vd P₁ 0.99/0.50, P₂ 0.50/0.40 → 1 TP thay vì 2) | Claude Code (P1-T2) |
| 2026-12-06 | P1-T2 | `tp` gồm cả `loc` và `cls`; `fp` gồm cả `dup` | Mục 8 không nói rõ; nếu `cls` không phải TP thì 1 box sai lớp cho Q_proxy = 0, nặng như bỏ sót hoàn toàn, trái với trọng số 0.5 | Claude Code (P1-T2) — **cần nhóm xác nhận** |
| 2026-12-06 | P0-T2 | Dùng **nhãn BDD100K 2018** (`bdd100k_labels_images_val.json`, từ Kaggle `solesensei/solesensei_bdd100k`) thay cho Detection 2020; `bdd_labels.py` đổi tên `person→pedestrian`, `bike→bicycle`, `motor→motorcycle` lúc đọc. Val: 10.000 ảnh, 185.526 box. | Máy chủ chính thức (dl.cv.ethz.ch) không truy cập được; nhóm chỉ cần dùng nhất quán một bản nhãn | Trưởng nhóm |
| 2026-12-06 | P0-T2 | `paths.yaml`: thay `bdd_root` bằng `bdd_images` + `bdd_labels` (layout local và Kaggle khác nhau) | Kaggle mount dataset theo cấu trúc riêng | Claude Code (P0-T2) |
| 2026-12-06 | P0-T3 | Pre-label = head **o2o** (top-k, không NMS); mục 8 sửa "head o2m" → "head o2o"; o2m chỉ lưu làm đặc trưng | Đúng thiết kế end-to-end của YOLO26, TensorRT đơn giản; S1 cho thấy `predict()` mặc định là o2m+NMS nên phải chọn rõ | Trưởng nhóm |
| 2026-12-06 | P1-T1 | `yolo_preds.parquet`: định nghĩa `is_prelabel`, `box_id`, `top2_margin`, `cls_entropy` và metadata như mục 7; o2m NMS IoU 0.7; `ultralytics==8.4.227` pin. Kết quả 10.000 ảnh: 73.900 box pre-label (TB 7,39/ảnh, 349 ảnh không có box nào), 2 lần chạy giống hệt | Mục 7 chưa định nghĩa đủ các trường | Claude Code (P1-T1) |
| 2026-12-06 | P1-T3 | `targets.parquet` thêm `n_ignored`, `n_gt` (schema v1 lần đầu ghi). Kết quả: q_proxy TB 0,446 (trung vị 0,465); FN rate traffic sign 98,7%, car 54% — FN chủ yếu ở vật nhỏ (car 10–20 px sót 92%, ≥ 80 px sót 8%) vì ảnh vào YOLO giảm 1/2; IoU khớp trung vị 0,846. t_proxy prior: trung vị 279 s | ℓ_i cần n_GT sau khi bỏ vùng ignore | Claude Code (P1-T3) |
| 2026-12-06 | — | Pilot: lấy mẫu 1000 ảnh, đo một đợt (tối thiểu 600) thay cho 600 ảnh/2 đợt | Nhóm muốn gán một lần; thứ tự ngẫu nhiên nên dừng sớm vẫn là mẫu đại diện | Trưởng nhóm |
| 2026-12-06 | — | Git chỉ dùng `main` + `dev` (bỏ nhánh `feat/` cho từng task) | Ít nhánh, dễ theo dõi cho nhóm 5 người | Trưởng nhóm |
| 2026-12-06 | — | Quy tắc đặt tên không viết tắt (mục 12); đổi tên toàn bộ code đã có: `cli.py→command_line.py`, `config.py→configuration.py`, `bdd.py→bdd_labels.py`, `classmap.py→class_mapping.py`, `yolo_infer.py→yolo_inference.py`, `spikes/yolo_hooks.py→yolo_neck_and_head_hooks.py`; khóa config viết đầy đủ; lệnh CLI `alce bdd statistics`, `alce yolo inference`, `alce yolo statistics`. Tên cột schema mục 7 giữ nguyên (không đổi `SCHEMA_VERSION`) | Code dễ đọc cho cả nhóm | Trưởng nhóm |
| 2026-12-06 | P1-T4 | `splits.json` thêm `stage1_val_ids` (10% phần stage1, phân tầng) làm tập kiểm tra nội bộ cho A0/A4; giữ `SCHEMA_VERSION = 1` vì file chưa từng được ghi (như tiền lệ P1-T3) | Tập kiểm tra nội bộ phải cố định từ đầu (I1) | Trưởng nhóm |
| 2026-12-06 | P1-T4 | Tầng = timeofday × weather × tam phân vị `n_gt` (từ targets.parquet). Lấy mẫu phân tầng tỷ lệ (largest remainder), seed 0, theo thứ tự: pilot 1000 → pilot_test 300 / pilot_train 700 → calib 2000 → stage1_val 700 / stage1 6300. 5 tập rời nhau, đủ 10.000 ảnh. Pilot so với toàn tập: lệch lớn nhất 0,22 điểm % (timeofday), TVD theo tầng đầy đủ 0,007. sha256 `2aa87f7a…c68d7` | Chốt I1; `n_gt` không phụ thuộc detector | Claude Code (P1-T4) — **cần 1 người đọc commit (mục 12)** |
| 2026-12-06 | P1-T4 | `splits.json` đặt ở `configs/` (đi kèm wheel → Kaggle đọc được); `alce splits create` từ chối ghi đè; `load_splits`/`assert_no_leak` kiểm sha256 với `splits.expected_sha256`. `pilot_manifest.csv` (nhánh, annotator, làm đôi) để P3-T2; thứ tự đo ngẫu nhiên = `alce.pilot.sample.pilot_measurement_order` (sắp theo sha256(seed:image_id), không phụ thuộc phiên bản thư viện) | Annotator + quy tắc "cả 2 nhánh" chưa chốt (P3-T1) | Trưởng nhóm |
| 2026-12-06 | P1-T5 | 64 thống kê (`image_statistics` v1) chỉ dùng thứ có lúc online: **44 từ box YOLO** (pre-label: conf, top2_margin, entropy, kích thước, chồng lấn, vị trí, độ phủ, đếm theo 9 lớp; box o2o dưới τ_pre; so o2o↔o2m: box o2m không có pre-label khớp = ứng viên FN) + **20 từ pixel** (ảnh thu 320×180: độ sáng, màu, độ nét Laplacian, mật độ cạnh, nhiễu). **Không** dùng GT, thuộc tính BDD (timeofday/weather) hay VLM. Lưu `outputs/image_statistics.parquet` (không thuộc mục 7, có `image_statistics_version`) | Mục 8/10 chỉ ghi "64 thống kê", chưa định nghĩa; Student cũng nhận đúng vector này | Claude Code (P1-T5) |
| 2026-12-06 | P1-T5 | A0 = LightGBM, q_proxy dùng objective cross-entropy, t_proxy dùng L2 trên log1p(giây); fit trên `stage1_ids` (early stopping trên 10% stage1 tách theo seed), báo trên `stage1_val_ids`; `assert_no_leak` cấm pilot_test, calib, stage1_val. Kết quả (700 ảnh stage1_val): **q_proxy Spearman 0,814, MAE 0,079** (hằng số 0,156); **t_proxy Spearman 0,733, MAE 87,5 s** (hằng số 136,5 s, t_proxy prior). Chạy lại giống hệt. MLflow tự log nếu đã cài `.[train]` | Mốc so sánh cho A4 (M3) | Claude Code (P1-T5) |
| 2026-12-06 | P0-T5 | Mỗi thành viên chạy **CVAT local riêng** (Docker, bản **2.74.1**, bật analytics); `cvat-sdk==2.74.1`. Lead chia việc bằng `pilot_manifest.csv`, mỗi người tự tạo task trên máy mình (P3-T2) và tự xuất thời gian, lead gộp (P3-T4/T6). Thông tin đăng nhập CVAT đọc từ `.env` (gitignore), dùng access token **không** read-only | Nhóm đã có sẵn 5 CVAT local | Trưởng nhóm |
| 2026-12-06 | P0-T5 | S4: `segment_size=1`, import pre-label, gán assignee bằng `cvat-sdk` đều chạy; log sự kiện theo job xuất được, và CVAT tự tính `working_time`. 4 job thử: 3 cách đo lệch nhau 1–15 s (chủ yếu sau khi bấm Finish). Bỏ phương án dự phòng "bấm giờ bằng next_job_app" | `docs/spikes/cvat_time_logging.md` | Claude Code (P0-T5) |
| 2026-12-06 | P0-T5 | **Giao thức đo đổi từ 1 ảnh/job sang 50 ảnh/job.** Thời gian từng ảnh = tổng khoảng giữa các sự kiện client khi ảnh đó đang hiện (ranh giới ảnh lấy từ `change:frame` {from, to}), bỏ khoảng > 60 s, quay lại ảnh thì cộng dồn. Thử 1 job 10 ảnh: tổng theo ảnh = tổng job = `working_time` CVAT (501,6 s). **Bỏ P3-T3** (`next_job_app`). Mục tiêu đo không đổi: số giây làm việc thật cho **từng ảnh** | 1 ảnh/job thao tác phiền (Save → Finish → mở job mới mỗi ảnh) và cộng thêm thời gian thao tác công cụ vào ảnh; làm liên tục nhiều ảnh giống gán nhãn thật hơn | Trưởng nhóm |
| 2026-12-06 | P0-T7 | **Giao thức đo (I9)**: 50 ảnh/job; nhánh Correct 75% / Manual 25%; 15% làm đôi; 10% cả 2 nhánh, Manual do người khác; 5 người đo chia đều; bỏ khoảng không thao tác > 60 s; phiên ≤ 60 phút nghỉ ≥ 10 phút; loại ảnh < 3 s và không thao tác; 20 ảnh khởi động **giống nhau cho cả 5 người, lấy ngoài pilot (stage1_ids)**, làm vòng gán thử chung, không tính | Plan chưa có tỷ lệ nhánh; khởi động chung giúp thống nhất cách làm trước khi khóa guideline | Trưởng nhóm |
| 2026-12-06 | P0-T7 | **Quy tắc vẽ**: box ôm **toàn bộ vật kể cả phần bị che** (đã kiểm trên ảnh fixture: BDD vẽ như vậy); pickup = `truck`; không gán occluded/truncated; chỉ sửa box lệch thấy rõ ở zoom vừa khung (≈ IoU < 0.75); vật < 10 px bỏ qua, box YOLO trên đó để nguyên. Mục 3 giữ nguyên (YOLO26-s, τ_pre 0.25, o2o, IoU 0.5/0.75, α 0.02, AGPL); DINOv3, VLM, latency chờ S2/S3/S5 (hạn 13/12); π_max chốt trước P5-T3 | Guideline phải khớp cách BDD vẽ GT, nếu không người sửa sẽ "sửa" box đúng | Trưởng nhóm |
| 2026-12-06 | P3-T2 | `pilot_manifest.csv` tạo + đóng băng (sha256 `2383faaa…06ac`): 1000 ảnh, **1.250 lượt đo** (nhánh chính 750 Correct / 250 Manual, tỷ lệ giữ riêng trong pilot_train và pilot_test; 150 ảnh làm đôi cùng nhánh; 100 ảnh Correct đo thêm Manual bởi người khác); 5 người × ~250 lượt (171–172 Correct + 78–79 Manual = 6 job); 20 ảnh khởi động chung lấy từ `stage1_ids` có 5–25 GT. Schema: thêm giá trị `split = warmup` (lần đầu ghi file, không tăng `SCHEMA_VERSION`). Code ở `pilot/manifest.py` (thay vì `sample.py`) | Thực thi quyết định P0-T7 | Claude Code (P3-T2) |
| 2026-12-06 | P3-T2 | Thành viên **không cần** BDD hay `yolo_preds`: lead chạy `alce pilot package` → mỗi người một zip (~15 MB: ảnh đặt tên `<order>_<image_id>.jpg` + `prelabels.json`); thành viên chạy `alce cvat check` / `alce cvat setup --package` / `alce cvat delete` trên CVAT local. Kiểm tra trên CVAT lead: thứ tự ảnh khớp manifest, số box từng ảnh khớp pre-label, xóa task thử sạch. Hướng dẫn: `docs/pilot_member_guide.md` | Nhóm làm từ xa, không gặp mặt | Claude Code (P3-T2) |
| 2026-12-06 | P3-T2 | **Không** giới hạn số phiên mỗi ngày (ai xong sớm nghỉ sớm), chỉ giữ phiên ≤ 60 phút + nghỉ ≥ 10 phút. Dừng giữa job: xong ảnh đang mở → Ctrl+S → khi quay lại nhảy thẳng tới ảnh còn dở; P3-T4 phải bỏ qua các lần lướt ngắn qua ảnh đã làm ngay sau khi mở lại job | Linh hoạt cho nhóm làm từ xa | Trưởng nhóm |
| 2026-12-06 | P3-T4 | Tách thời gian theo ảnh (`pilot/export_times.py`, tham số `pilot_time_measurement` trong `data.yaml`): mỗi `load:job` mở một lượt xem, ảnh đang hiện xác định bằng `from` của `change:frame` kế tiếp; lượt **xem lại** < 3 s không thao tác = lướt qua (không cộng giờ, không tính lượt); bỏ sự kiện sau khi job `completed` tới lần mở lại. "Thao tác" = sự kiện client sửa nhãn (`draw/drag/resize/delete/paste/copy:object`, `change:label`, undo/redo…), **không** gồm zoom/lưu/chuyển ảnh. `excluded`: `warmup` (luôn), `in_progress` (ảnh đang mở của job chưa Finish lúc xuất), `skimmed` (< 3 s **và** không thao tác — giữ ngưỡng P0-T7). Schema `cvat_times` thêm `n_actions`, `n_visits` (lần đầu ghi file, không tăng `SCHEMA_VERSION`). Thành viên xuất `cvat_times_<tên>.parquet` (không email), lead gộp bằng `alce pilot merge-times` (kiểm sha256 manifest, từ chối file từ task `-test`) | Log spike S4: tổng theo ảnh 500,1 s vs `working_time` 501,6 s (−0,3%) | Claude Code (P3-T4) |
| 2026-12-07 | — | Mục 9 gộp ~40 task thành **16 việc lớn** (`P<phase>-V<n>`), mỗi việc có owner + điều kiện "Xong khi"; task cũ thành **bước** con, **giữ nguyên mã** (`P1-T4`…) để commit và mục 13 vẫn tra được. Một phiên Claude Code = một bước. ROADMAP (Gantt, đường găng, phân công) chuyển sang việc lớn | Kế hoạch và báo cáo mentor bị lẻ tẻ việc nhỏ | Trưởng nhóm |
| 2026-12-07 | P2-T2 | **Đầu vào VLM**: 2 ảnh/prompt — (1) ảnh gốc + lưới 3×3 có nhãn "row r / column c", (2) cùng ảnh + mọi box pre-label (o2o, conf ≥ τ_pre, lớp map được) viền theo màu lớp, đánh số 1..K theo `box_id`, tag số tránh đè nhau. Prompt `v1` nhắc lại quy tắc guideline (10 lớp, < 10 px bỏ qua, rider/pedestrian, box ôm cả phần bị che). `verdict.boxes[]` = `{mark, verdict ∈ {correct, wrong_class, loose_box, duplicate, false_positive}, new_class}` (prompt `v2`: đổi tên từ `correct_class` vì model chép lớp đang hiện vào trường này) — ánh xạ 1–1 sang nhãn matching tp/cls/loc/dup/fp (box trên GT nhỏ ⇒ `correct`); `missed_per_cell[hàng][cột]` đếm theo tâm vật; `occlusion_level` none/partial/heavy, `scene_difficulty` easy/medium/hard, `lighting` good/dim/dark/glare. Hợp lệ khi đúng schema **và** mỗi mark trả lời đúng một lần, `wrong_class` phải nêu lớp khác lớp đang hiện; câu không hợp lệ được phân loại `no_json` / `schema` (tính cho cổng S3) / `consistency` (tự mâu thuẫn). Mục 7 chưa định nghĩa phần tử `boxes[]` nên đây là lần đầu ghi, không tăng `SCHEMA_VERSION`. Tham số vẽ ở `configs/vlm.yaml` | Phán quyết khớp nhãn matching thì P2-T4 đo độ khớp trực tiếp được | Claude Code (P2-T2), chờ duyệt |
| 2026-12-07 | P2-T2 | **Prompt `v3`**: mẫu định dạng câu trả lời chỉ còn chỗ trống `<...>` (v2 có mẫu điền sẵn "correct" / sót 0 / none / easy / good và Qwen3-VL-8B chép nguyên cho 20/20 ảnh ở S3); model liệt kê từng vật bị sót `missed_objects[] = {category, row, column}` (hàng/cột 1–3 như nhãn trên lưới), code đếm thành `missed_per_cell` → `verdict` lưu trong `vlm_labels.jsonl` giữ nguyên mục 7, không tăng `SCHEMA_VERSION`; thêm câu nhắc pre-label tự động hay sai và hay sót vật nhỏ/xa/tối/bị che. vLLM ràng buộc theo schema câu trả lời (`answer_json_schema`) | Đếm theo ô dễ trả 0 cho xong; liệt kê từng vật buộc model nhìn ảnh, và danh sách có lớp từng vật | Claude Code (P2-T2), chờ đo lại S3 |
| 2026-12-07 | P2-T2 | **VLM chỉ còn gắn 3 thuộc tính ảnh (prompt `v4`)**. S3 với prompt v3 (Qwen3-VL-8B 4-bit, 20 ảnh): hết chép mẫu, thuộc tính thay đổi theo ảnh, nhưng **vật bị sót 0/167** và 113/123 box "correct" (GT: 60) → không dùng được cho box / vật sót. Chốt: VLM nhìn **1 ảnh gốc** (bỏ lưới + box đánh số, bỏ `render_som.py` và `alce vlm render-samples`), trả `{occlusion_level, scene_difficulty, lighting}`; `vlm_labels.jsonl` `verdict` chỉ còn 3 trường này (mục 7 sửa; **không tăng `SCHEMA_VERSION`** vì phiên bản này gắn với file parquet và chưa có file `vlm_labels` nào được tạo). Student bỏ head + loss distill (phán quyết box, `missed_per_cell`; λ_KD); box sai và vật sót học từ target GT của mọi ảnh như trước. Thuộc tính vẫn là nhãn mềm (trung bình các mẫu), giữ cả khi tăng cường nhãn (ảnh không đổi). P2-T4 đổi thành so thuộc tính với thông tin BDD (`timeofday`, cờ `occluded`, số box). Đã cân nhắc dùng VLM làm máy phát hiện vật để tìm vật sót: chậm (~60–80 h/10k ảnh, ước), dễ sót đúng chỗ YOLO sót, và GT đã có cho mọi ảnh → không làm | VLM 8B không tìm được lỗi box / vật sót; quy tắc dự phòng của P2-T4 | Trưởng nhóm (Hiếu) |
| 2026-12-07 | P2-V2 | **Không dùng VLM; thuộc tính ảnh lấy từ nhãn BDD** (lựa chọn A). S3 prompt v4 (Qwen3-VL-8B 4-bit, T4, 60 ảnh ngày/đêm/chạng vạng): 3,3 s/ảnh, JSON 100% (cổng S3 đạt), nhưng chỉ ánh sáng đúng (đêm → dark 18/20, ngày → dark 0/20) — trùng `timeofday` của BDD; che khuất vs tỉ lệ box `occluded` Spearman 0,23 (< 0,3); độ khó vs số box / FN / t_proxy 0,06 / 0,19 / 0,17, thực chất "đêm = khó". Student học head ngữ cảnh thẳng từ BDD (`alce.data.scene_attributes`): `time_of_day` (daytime/night/dawn-dusk), `weather` (6), `scene` (6) bằng CE, `undefined` bỏ qua; `occluded_fraction` = tỉ lệ box GT ≥ 10 px có cờ `occluded`, BCE, ảnh không có box bỏ qua; λ_A 0,2 giữ nguyên. Chỉ là target huấn luyện, online không cần. Code VLM (prompt v4, `run-teacher`, notebook) giữ lại, không chạy; `vlm_labels.jsonl` không được tạo. Phân việc TV3 (Đức Anh) cần sắp lại | Thuộc tính VLM không thêm gì so với nhãn BDD có sẵn; tiết kiệm ~9 h GPU + công ghép file | Trưởng nhóm (Hiếu) |
| 2026-12-07 | P2-T3 | **Chạy VLM thầy**: `--shard i/N` (đánh số từ 1) chia vòng tròn danh sách `image_id` đã sắp; mỗi yêu cầu = (`image_id`, `sample_idx`): `sample_idx` 0 = greedy cho mọi ảnh, 1..2 = lấy mẫu (T 0.7, top-p 0.9) cho **3.000 ảnh cố định theo seed trên toàn bộ ảnh** (không phụ thuộc cách chia shard); greedy chạy hết trước. Ghi JSONL sau mỗi batch (flush + fsync); chạy lại bỏ qua cặp đã có; `--resume-from` chép file phiên Kaggle trước vào; `--time-limit-hours` dừng gọn; **từ chối** file có teacher/prompt khác. Dòng `vlm_labels` thêm `prompt_version`, và `error`, `error_kind`, `raw_text` chỉ khi không hợp lệ (lần đầu ghi file, không tăng `SCHEMA_VERSION`). Tham số ở `configs/vlm.yaml` → `teacher` | Phiên Kaggle ≤ 12 h và hay bị ngắt; greedy trước để hết giờ vẫn đủ mỗi ảnh một câu | Claude Code (P2-T3) |
| 2026-12-07 | P0-T4 | **S2 đạt → giữ DINOv3 ViT-S/16** (`facebook/dinov3-vits16-pretrain-lvd1689m`, revision `114c1379…`, sha256 trọng số ghi ở `configs/data.yaml` → `dino`). Tiền xử lý: resize thẳng 640×352 (không letterbox), chuẩn hóa ImageNet; patch token = `last_hidden_state[:, 5:]` (bỏ CLS + 4 register) → `(880, 384)`, lưới 22×40; cache lưu CLS + 880 patch fp16 = 0,645 MiB/ảnh. Cache tổng (YOLO + DINO) ≈ 23,7 GB/10k ảnh → 2 shard (S6). Cache và dịch vụ online dùng **cùng một** hàm tiền xử lý | Số đo thật S2 | Claude Code (P0-T4) |
| 2026-12-07 | P0-T6 | **S5 đạt → giữ DINO trong đường online.** TensorRT 11.5 (chỉ mạng định kiểu chặt): engine fp16 dựng từ ONNX của mô hình `.half()`; **DINOv3 phải giữ LayerNorm và khối attention ở fp32** (kích hoạt ~1.700 làm tràn fp16 → NaN); chuỗi YOLO → DINO → Student P95 18,3 ms. So khớp engine phải đếm NaN/Inf. Tiền xử lý CPU ~12 ms ngoài ngân sách mạng → dịch vụ chạy tiền xử lý song song với GPU (P7) | Số đo thật S5 | Claude Code (P0-T6) |
| 2026-12-07 | P2-T1 | **Feature cache**: một store zarr v3 cho mỗi shard (`features_shard<i>of<N>.zarr`, chia vòng tròn như VLM); mảng fp16 `yolo_p3` (128×48×80), **`yolo_p4` (256×24×40), `yolo_p5` (512×12×20) tách riêng** (mục 7 ghi `yolo_p45` nhưng P4/P5 khác số kênh nên không gộp được; lần đầu ghi, không tăng `SCHEMA_VERSION`), `dino` (881×384 = CLS + 880 patch), `written` (cờ khối). Mỗi file zarr shard chứa 256 ảnh, ghi trọn khối → ~20 file/5.000 ảnh (hợp Kaggle Datasets), chạy tiếp theo khối. Tính fp32, lưu fp16; YOLO qua `YoloRunner` (cùng đường với `yolo_preds`), DINO qua `DinoRunner` (ghim revision + sha256); đọc ảnh một lần bằng OpenCV cho cả hai. Kiểm "Xong khi": `verify-cache` so 100 ảnh với tính lại từng ảnh, `allclose(rtol=2e-3, atol=2e-3)`. Biến môi trường `ALCE_PATH_<KHÓA>` ghi đè `paths.yaml` (dataset Kaggle gắn ở đường dẫn tùy chủ sở hữu) | Thiết kế S2/S6 + giới hạn Kaggle | Claude Code (P2-T1) |
| 2026-12-07 | P2-T1 | **License DINOv3 cho cache trên Kaggle**: dataset đặc trưng `alce-feat-v1-shard<i>` để **Private**, chỉ chia sẻ 5 thành viên nhóm, kèm bản DINOv3 License trong dataset; không công khai đặc trưng DINO. Repo AGPL không chứa trọng số DINOv3 (chỉ tải về khi chạy) | License DINOv3 không nói rõ việc phát tán đặc trưng trích ra | Trưởng nhóm |
| 2026-12-07 | P4-T2 | **Student**: (1) ngoài F_box, model nhận riêng `box_geometry` (cx, cy, w, h chuẩn hóa theo ảnh gốc) để tự tính RoIAlign, M_k và coverage; F_box tạm 24 chiều (`box_feature_count`, P4-T1 chốt). (2) Mọi token lưới (DINO, P4, P5, heatmap) cộng mã vị trí sin-cos 2D cố định theo ô trên ảnh gốc, tính cả letterbox YOLO (pad 12 px trên/dưới); CLS DINO luôn nhìn thấy ở khối ①. (3) "Bản đồ lệch pha" hiểu là RoIAlign P3 (chiếu 48 kênh, 3×3) trên box và trên box ×1,5, đưa vào [trong, ngữ cảnh − trong] → dấu hiệu box lỏng. RoIAlign viết bằng `grid_sample` (ONNX GridSample, TensorRT chạy sẵn) vì op RoiAlign cần plugin mà TensorRT Windows thiếu; khớp torchvision (test). (4) β (khối ①) và γ (khối ③) học riêng từng head, softplus ≥ 0, khởi tạo 2 và 1. (5) Khối ③ theo bố cục decoder DETR (self-attn giữa query → cross-attn → 1 FFN) để query không tranh cùng vật. (6) Khối ④: attention-pool một điểm số/token (pool box có token "rỗng" học được cho ảnh không box); cổng W_g hạng thấp 1024→64→1024 cho vừa ngân sách. (7) Head: T90 = T50 + softplus (không bao giờ thấp hơn T50); đếm Poisson (n_fp, n_fn, n_loc, n_cls); ngữ cảnh = 3 thuộc tính VLM (che khuất, độ khó, ánh sáng); distill = phán quyết từng box (5 lớp) + `missed_per_cell` 3×3; `p_fn_person` = 1 − Π(1 − p_obj·p(người đi bộ/người lái)). (8) Che bằng −1e4 (không −inf) để ảnh không box vẫn hữu hạn và vừa fp16. (9) Xuất ONNX bằng exporter TorchScript (`dynamo=False`, opset 17): exporter dynamo lỗi khi tách SDPA có mask — P7-T1 dùng đường này. Tổng 4,86 M tham số | Mục 10 chưa nói các chi tiết này | Claude Code (P4-T2) |
| 2026-12-07 | P4-T3 | **Hàm mất mát Student**: (1) đầu thời gian dự đoán **log1p(giây)** (đổi tên `time_*_log1p`, tóm tắt dùng `expm1`) cho khớp Huber trên log1p ở mục 10; Huber cho P50, pinball 0,9 cho P90, Huber cho T_manual. (2) RankNet trên điểm P50: chỉ cặp có nhãn chênh > m = 0,05 và cùng nhóm (`time_group` = người gán ở GĐ2; GĐ1 cả batch một nhóm). (3) Q: BCE với nhãn mềm q_proxy. Đếm lỗi: Poisson NLL trên (n_fp, n_fn, n_loc, n_cls). (4) Từng box: BCE p_TP trên box thật không `ignore`; SmoothL1(β 0,1) của sigmoid IoU và BCE p_swapped chỉ trên box đã khớp GT (tp/loc/cls). (5) FN query: ghép Hungarian kiểu DETR, chi phí −p_obj·p(lớp) + 5·L1 + 2·(−GIoU); loss = focal objectness (α 0,25, γ 2) + CE 11 lớp (query không ghép → lớp "không vật" trọng số 0,1) + 5·L1 + 2·(1 − GIoU), chia số cặp; ảnh nhiều FN hơn 24 query thì phần dư không phạt. (6) Thuộc tính: CE với phân phối mềm (trung bình các mẫu VLM). Distill: KL(teacher ‖ student) cho phán quyết từng box + KL Poisson cho `missed_per_cell`, nhân w_i, chỉ tính ảnh có câu trả lời của teacher. (7) Nhãn thiếu ghi NaN được thay bằng 0 trước khi tính (gradient của NaN nhân 0 vẫn là NaN); mặt nạ quyết định ô nào tính. (8) GĐ2: khóa `auxiliary` đặt chung λ cho Q, đếm lỗi, từng box, FN, thuộc tính | Mục 10 chưa nói các chi tiết này | Claude Code (P4-T3) |
| 2026-12-07 | P4-T1 | **Dữ liệu huấn luyện Student**: (1) **F_box v1** 24 chiều/box: conf, top2_margin, entropy lớp, one-hot 10 lớp, log rộng/cao (px), cờ nhỏ (< 32 px), IoU lớn nhất với pre-label khác, số pre-label chồng (IoU > 0,3), IoU + conf + cùng lớp của box o2m khớp nhất, số box o2m đỡ (IoU ≥ 0,5), khoảng cách tới mép ảnh, hạng conf trong ảnh. (2) **Heatmap v1** 12 kênh trên lưới P3 48×80 (letterbox, khớp token heatmap của Student): 9 kênh về pre-label (phủ, conf, số chồng, entropy, biên lớp thấp, người / xe / biển-đèn, tâm box nhỏ) + 3 kênh ứng viên FN (o2o dưới τ_pre, o2m không pre-label nào phủ, các ứng viên đó thuộc lớp người). Cả hai chỉ dùng đầu ra YOLO (dùng được online). (3) **Augment nhãn** (50% ảnh): xóa box 10%, lệch box 15% (nhiễu 0,15), đổi lớp 5%, thêm 0–2 box bằng cách **nâng ứng viên o2o thật dưới τ_pre** (conf ≥ 0,1) thành pre-label thay vì dán box ngẫu nhiên (box giả sẽ lộ qua đặc trưng). Target tính lại bằng đúng matching mục 8. (4) Khi bộ pre-label đổi, **F_box, heatmap và 44 thống kê box đều tính lại** (giữ 20 thống kê pixel và đặc trưng cache): nếu không, chỗ lệch giữa chúng tự để lộ ảnh đã bị augment và lộ luôn nhãn. (5) VLM: dấu k = pre-label thứ k theo `box_id`; nhãn mềm = trung bình các mẫu hợp lệ. Ảnh đã augment giữ thuộc tính ngữ cảnh nhưng **tắt distill** (VLM đã nhìn bộ box cũ). (6) 64 thống kê chuẩn hóa z-score theo tập train, kẹp ±10 (`StatisticsNormalizer`, lưu cùng model ở P4-T4). Lô đệm box và ô FN theo ảnh lớn nhất trong lô (pre-label tối đa 29/ảnh) | Mục 6/10 chưa định nghĩa F_box, heatmap, cách augment | Claude Code (P4-T1) |

| 2026-12-07 | P3-T1 | **Bỏ giới hạn cứng "phiên ≤ 60 phút, nghỉ ≥ 10 phút"** (thay quyết định P0-T7 và P3-T2 về phiên): thấy mệt hoặc mất tập trung thì nghỉ, làm xong ảnh đang mở trước. Các quy tắc khác giữ nguyên (không làm việc khác khi mở job, bỏ khoảng không thao tác > 60 s). Đổi trước khi khóa giao thức (I9), chưa có ảnh nào được đo | Quy tắc không kiểm được bằng code và gò bó với nhóm làm từ xa | Trưởng nhóm |
| 2026-12-07 | P4-T4 | **Bậc ablation A1 → A4 (không VLM)**, chỉ khác cấu hình (`variants` trong `train_stage1.yaml`): **A1** = chỉ head chính (T Huber + pinball, RankNet, Q); **A2** = + đếm lỗi Poisson + head từng box; **A3** = + FN query (Hungarian) + ngữ cảnh cảnh từ BDD; **A4** = A3 + augment nhãn (bản đầy đủ). Mọi biến thể cùng kiến trúc, cùng seed; các bậc bỏ đầu vào (không DINO, không YOLO…) để dành A5–A9 ở P6-T1 | Bảng Word chương 7.3 có biến thể dùng VLM / distill, đã bỏ | Claude Code (P4-T4), trưởng nhóm duyệt 2026-12-07 |
| 2026-12-07 | P4-T4 | **Vòng huấn luyện GĐ1**: fit `stage1_ids`, chọn epoch tốt nhất theo trung bình Spearman q_proxy và t_proxy trên `stage1_val_ids` (cùng metric với A0), `assert_no_leak` cấm pilot_test/calib/stage1_val; thống kê chuẩn hóa theo ảnh train. AdamW (weight decay 0,01), warm-up 1 epoch rồi cosine theo bước, cắt gradient 1,0, fp16 autocast trên CUDA (T4 không có bf16), loss tính fp32; lô có loss không hữu hạn bị bỏ qua và đếm. Sau mỗi epoch ghi `checkpoint_last.pt` (model, optimizer, lịch, scaler, lịch sử) → `--resume-from`; `--time-limit-hours` dừng giữa hai epoch. `model_best.pt` chứa cấu hình Student + bộ chuẩn hóa + sha256 YOLO/DINO + phiên bản cache/thống kê + sha256 splits + git commit. **MLflow ghi vào SQLite** `mlruns/mlflow.db` (MLflow 3 bỏ kho thư mục; A0 cũng chuyển), artifact không gồm checkpoint. Kaggle: store đặc trưng tìm tự động dưới `/kaggle/input` (không đi vào store, sâu tối đa 6 cấp để khỏi duyệt ảnh BDD); ảnh trùng ở 2 store (gắn nhầm một shard hai lần) → cảnh báo, thiếu ảnh → báo lỗi | Mục 10 chỉ ghi optimizer + số epoch | Claude Code (P4-T4) |
| 2026-12-07 | P5-T2 | **Hiệu chỉnh**: (1) q_cal = hàm isotonic không giảm của q_hat, fit bằng PAV (numpy, không cần scikit-learn ở dịch vụ), dự đoán trùng nhau gộp trước, giữa các điểm nội suy tuyến tính, ngoài thì giữ phẳng, kẹp [0, 1]; lưu dạng 2 danh sách số. (2) **calib_ids chia 50/50 theo seed** (`routing.yaml` → `calibration`): nửa fit isotonic, nửa chọn τ_accept bằng CRC — fit isotonic trên chính ảnh CRC làm mất bảo đảm. (3) CRC đúng công thức mục 8; τ tìm trên các điểm q_cal quan sát được (τ giữa hai điểm nhận cùng tập ảnh), trả về điểm hợp lệ nhỏ nhất; không điểm nào hợp lệ (n quá nhỏ so với α) → τ = +∞, không Auto-Accept ảnh nào; ảnh có p_fn_person > π_max truyền vào dạng "không đủ điều kiện", không bao giờ tính là được nhận (vẫn giữ bảo đảm, ngưỡng bớt khắt khe). (4) CQR một phía cho T90 trên log1p(giây): điểm s = log1p(t) − log1p(t90), độ lệch = điểm nhỏ thứ ⌈(n+1)·0,9⌉, t90_cqr = expm1(log1p(t90) + độ lệch) — có thể thu hẹp nếu t90 quá rộng. Dữ liệu fit CQR vẫn để mở (mục 14) | Mục 8 chưa nói cách tách dữ liệu isotonic/CRC và cách tìm τ | Claude Code (P5-T2) |
| 2026-12-07 | P3 | **Bỏ hẳn đo thời gian người (gán nhãn tay trên CVAT)**; thay bằng **mô hình chi phí mô phỏng + phân tích độ nhạy**. (1) Bỏ bất biến I9, việc P3-V1/V2/V3 (P3-T1, T5, T6), bước P5-T1 (tinh chỉnh GĐ2 trên pilot), chuẩn hóa annotator. (2) Hệ số T_proxy và T_manual (mục 8) lấy từ tài liệu đã công bố, mỗi hệ số có mặc định + khoảng [thấp, cao] (P3-T7); mọi kết quả thời gian báo trung vị + khoảng qua quét độ nhạy (P3-T8, P6-T2). (3) **Bỏ T P90**: head + loss pinball (P4-T5, trước khi chạy A1–A4), CQR, cột `t90`/`t90_cqr` của `predictions.parquet` (chưa từng ghi file, chưa có trong `schemas.py` → không tăng `SCHEMA_VERSION`). (4) `splits.json` giữ nguyên (I1): `pilot_test_ids` thành tập kiểm tra cuối chỉ dùng nhãn BDD (I2 vẫn áp dụng); `pilot_train_ids` để mở (mục 14). (5) Code đo đã viết (`cvat_setup`, `export_times`, `merge-times`, `pilot package`, `pilot_manifest.csv`) giữ trong repo, không chạy; CVAT vẫn dùng ở dịch vụ (P7-T4). Hệ quả cần nói rõ trong báo cáo: T là thời gian mô phỏng từ số lỗi, %TS là kết quả có điều kiện theo khoảng hệ số; Q, số lỗi và bảo đảm lỗi tồn dư Auto-Accept (CRC) không bị ảnh hưởng vì chỉ dựa vào nhãn BDD | GT của đề tài nằm ở nhãn BDD trên 10.000 ảnh; đo tay tốn ~5–6 giờ/người và chưa ảnh nào được đo | Trưởng nhóm |
| 2026-12-07 | — | **Hướng hệ thống mới.** (1) **Bộ chấm chính = LightGBM** (mở rộng A0): đoán Q + số lỗi từng loại + `p_fn_person`; thời gian sửa / vẽ lại = số lỗi × **bảng đơn giá** (mục 8) — giải thích được (vì sao lâu), đổi đơn giá không phải huấn luyện lại; mô hình đoán thẳng t_proxy giữ để so. Biến thể L0 (A0) → L1 (+ số lỗi) → L2 (+ DINOv3 CLS) → L3 (+ Jev) (P4-V2). (2) **Student giữ làm biến thể so sánh** (P4-V1), "Xong khi" đổi từ "A4 vượt A0" thành "có kết quả trên cùng tập". (3) **Đưa Jev (TypeSafe AI) vào đề tài**: hỏi nhiều câu Noul / Score / Choice về chất lượng pre-label, câu trả lời làm đặc trưng cho bộ chấm; chạy theo lô ngoài đường ≤ 30 ms (I7 bổ sung), có bản dự phòng không Jev; spike S7 trước khi chạy hết (P2-V3, đề xuất giao TV3). (4) **Đánh giá bằng người gán mô phỏng** (nhãn BDD) — dẫn Konyushkova et al. CVPR 2018 (chọn xác nhận hay vẽ tay để ít thời gian nhất) và Adhikari & Huttunen ICPR 2020 (mô phỏng người sửa pre-label bằng GT); đơn giá lấy từ Papadopoulos et al. ICCV/CVPR 2017. (5) Thêm mốc so sánh **ObjectLab** (P6-T4) và thí nghiệm **active learning** cho bộ chấm (P6-T5, tùy chọn). (6) Schema mới `jev_answers.parquet` (lần đầu ghi, không tăng `SCHEMA_VERSION`; định nghĩa có thể chỉnh ở S7) | Bộ chấm cây quyết định đã có kết quả (q_proxy Spearman 0,814); Jev là hướng nhóm muốn đưa vào đề tài; mô phỏng bằng GT là cách làm chuẩn trong tài liệu | Trưởng nhóm (Hiếu) |

## 14. Câu hỏi còn mở

- [x] Tên + số kênh layer neck YOLO26-s (S1): layer 16/19/22, kênh 128/256/512 — `docs/spikes/yolo_neck_and_head_hooks.md`
- [x] CVAT bản nào, log thời gian theo job lấy thế nào (S4): **2.74.1** + analytics; `POST /api/events/export` → CSV có `job_id` + timestamp; CVAT tự tính `send:working_time` — `docs/spikes/cvat_time_logging.md`
- [x] Ngưỡng loại ảnh "bị lướt qua" — chốt ở P0-T7: < 3 s **và** không có thao tác; kiểm lại ở P3-T4
- [x] Qwen3-VL qua vLLM hay transformers trên T4 (S3) — không cần nữa: không dùng VLM (mục 13, 2026-12-07)
- [ ] Bảng ablation A0–A9 (Chương 7.3 bản Word): biến thể nào dùng VLM / distill phải bỏ hoặc đổi. A1–A4 đã chốt (mục 13, P4-T4); A5–A9 chốt trước P6-T1; bảng chính của báo cáo giờ là L0–L3 (LightGBM) + A1–A4 (Student) + ObjectLab. Đức Anh (TV3): đề xuất nhận Jev (P2-V3), Huy (TV1) nhận bộ chấm LightGBM (P4-V2) — trưởng nhóm xác nhận
- [ ] Jev: tài khoản / API key của ai, ngân sách bao nhiêu; điều khoản BDD100K có cho gửi ảnh lên API bên ngoài không (nếu không: chỉ gửi JSON box + thống kê) — chốt ở S7
- [ ] ObjectLab cần xác suất lớp đầy đủ cho từng box; `yolo_preds` chỉ lưu conf, top2_margin, entropy — kiểm ở P6-T4 có cần chạy lại YOLO để lưu thêm không
- [x] Ảnh đo "cả 2 nhánh": người làm Manual có được thấy ảnh trước đó không — chốt **không** (người khác làm) ở P0-T7
- [ ] Máy chủ production sau giai đoạn đồ án

Các điểm dưới đây phát hiện khi lập `docs/ROADMAP.md` (chi tiết + đề xuất ở §7 của file đó), quyết ở P0-T7:
- [x] (chốt: **o2o**) Pre-label + matching dùng head o2o hay o2m (mục 8 ghi o2m; YOLO26 NMS-free xuất o2o) — trước P1-T1. S1: `predict()` mặc định của ultralytics 8.4.227 là o2m+NMS, `nms=False` mới là o2o; đề xuất o2o
- [x] Thêm `stage1_val_ids` vào `splits.json` làm tập kiểm tra nội bộ cho A0/A4 — chốt **có** ở P1-T4 (700 ảnh)
- [x] GT nhỏ hơn MIN_SIDE_PX: coi là vùng "ignore" để box dự đoán khớp không thành FP — chốt ở P1-T2
- [x] Box lớp unmappable có import vào CVAT / tham gia matching không — chốt **không** ở P1-T2
- [x] Xác nhận `tp` gồm `loc`+`cls`, `fp` gồm `dup` — nhóm đồng ý ở P1-T3
- [ ] π_max cho pedestrian/rider: 26,4% ảnh có ≥ 1 FN pedestrian/rider; rider luôn thành `cls` (263/619 rider được khớp) — chốt trước P5-T3
- [ ] Rider luôn thành `cls` (COCO không có rider): đo tỷ lệ ở P1-T3 trước khi chốt π_max
- [x] CQR cho T90 fit trên đâu khi `calib_ids` không có thời gian thật — không cần nữa: bỏ T P90 (mục 13, 2026-12-07)
- [ ] `pilot_train_ids` (700 ảnh) dùng vào đâu khi không đo thời gian: thêm vào huấn luyện, thêm vào calib, hay để làm tập chọn τ_manual — chốt trước P4-T4 chạy trên Kaggle (`splits.json` không đổi, I1)
- [ ] Nguồn và khoảng hệ số mô hình chi phí (P3-T7): bảng hệ số cần trưởng nhóm duyệt trước khi tính lại `targets.parquet`
- [x] Tam phân vị mật độ box ở P1-T4 tính theo `n_gt` hay số pre-label — chốt `n_gt` ở P1-T4
- [x] License DINOv3 có tương thích repo AGPL và đăng cache lên Kaggle Datasets không (S2) — repo AGPL: **được** (chỉ tải trọng số, không phát tán). Cache trên Kaggle: chốt dataset **Private**, chỉ chia sẻ 5 thành viên, kèm bản license (2026-12-07, mục 13)
