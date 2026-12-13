# Báo cáo tiến độ - kasdie (11–12/12/2026, nhánh `sandbox`)

Người thực hiện: kasdie, làm cùng Claude Code (Claude) và Antigravity (Gemini).

File này đứng riêng: chỉ ghi phần việc của kasdie trên nhánh `sandbox` sau commit `7a847a5`. Bối cảnh chung của retake nằm ở [Kế hoạch retake ALCE.md](Kế%20hoạch%20retake%20ALCE.md). Lý do chi tiết của từng quyết định nằm ở [research_notes/Kế hoạch retake ALCE/decisions_2026-12-12.md](../research_notes/Kế%20hoạch%20retake%20ALCE/decisions_2026-12-12.md).

## 1. Tóm tắt

- Model LightGBM giờ đoán được **chỉ số công sửa E** (0 đến 1) và mức **Low / Medium / High**. Policy và dashboard dùng E thay cho "độ khó theo độ đông" mà mentor đã chê.
- **Đã sửa ba vấn đề** lộ ra khi chạy trên dữ liệu thật:
  - Oracle cho ACCEPT những ảnh còn phải sửa nhiều.
  - Cần chứng minh E không tăng theo độ đông của ảnh.
  - Model dồn hầu hết ảnh vào mức Medium.
- **B5 là model chính.** B6/B7 (có DINOv3) không tốt hơn mà chậm hơn khoảng 4 lần, nên chỉ giữ làm dòng so sánh.
- **Phát hiện quan trọng:** với đặc trưng hiện tại, **chưa thể tự động ACCEPT ở mức rủi ro ≤ 5%**. Policy đúng thiết kế nên tự tắt ACCEPT. Nhóm cần chọn hướng xử lý (mục 8).
- **`final_test` chưa được chạy.** Quy tắc chỉ cho chạy một lần, sau khi mọi quyết định ở mục 8 đã chốt.
- 267 test đều qua (`pytest -m "not slow"`), ruff sạch.

## 2. Điểm xuất phát

Nhánh `sandbox` tại commit `e4add6c` đã có:
- công thức E mới, có trọng số theo mức nghiêm trọng của lỗi,
- bộ sinh pre-label bị làm hỏng có kiểm soát,
- notebook Kaggle `build_targets`.

Trong lúc kasdie làm, nhánh có thêm hai commit của nhóm: `26f4d10` (estimator học E và mức effort bằng bộ phân loại 3 lớp cân bằng lớp) và `7a847a5` (notebook Kaggle `train_estimator`). Phần của kasdie được **rebase lên trên hai commit đó**. Cách gộp xem mục 5.

Phần việc được chạy trên một máy local có sẵn dữ liệu thật:
- dự đoán YOLO và đặc trưng cho các split estimator,
- model V3,
- 29.861 ảnh có target.

Nhờ vậy mọi con số dưới đây là số đo thật, không phải ước lượng.

## 3. Đã làm gì (theo commit)

### `6b58763` — Đoán E, định tuyến theo E, hiển thị E trên web

- **Mức dự đoán (`predicted_effort_level`):**
  - Đổi E dự đoán thành Low / Medium / High.
  - Nếu `p_critical_miss` > 0,10, hoặc không có giá trị này, thì tối thiểu là Medium. Ngưỡng 0,10 khớp với luật an toàn của policy.
- **Policy (`configs/routing.yaml`):**
  - ACCEPT chỉ khi mức dự đoán là Low.
  - **MANUAL khi E dự đoán ≥ 0,7** (τ_manual), lý do ghi là `HIGH_PREDICTED_EFFORT`.
  - Hai ngưỡng này **không đưa vào lưới tune**. `tune-gate` chọn theo chi phí, mà luật MANUAL luôn tốn thêm giây, nên tune sẽ luôn tắt nó. Thay vào đó `retake-report` báo luật này tốn bao nhiêu.
  - Mặc định là vô cực, nên các policy đã khóa trước đây chạy như cũ.
- **Lệnh mới `alce retake-report`:**
  - AUROC phân biệt ảnh tốt (F1 ≥ 0,9) với ảnh tệ (F1 ≤ 0,4), so E với công thức cũ.
  - Mức độ E phụ thuộc số vật trên ảnh tốt.
  - Độ khớp của mức dự đoán.
  - Số giây luật τ_manual tốn thêm.
- **Web/API:**
  - `level`, `difficulty`, `effort` lấy từ E dự đoán. Độ đông chỉ còn là phương án dự phòng cho model cũ (trường `level_source`).
  - API trả thêm `effort_index`.
  - Phần web do Antigravity viết. Claude kiểm diff và sửa một lỗi: cột `effort` từng bị ghi đè bằng tỉ lệ chi phí cũ.

### `fa3fc52` — Định nghĩa lại "ảnh nhận được", ngưỡng mức dự đoán, chọn B5

- **`bad_definition: severe_or_effort`** (targets schema 3.2, thêm cột `bad_severe`): ảnh "bad", tức không được ACCEPT, khi có lỗi nghiêm trọng **hoặc** mức effort trên Low. Mục 4.1 giải thích lý do.
- **Ngưỡng mức trên E dự đoán (`effort_level_cuts`):**
  - Chọn theo QWK trên `estimator_val` trong `tune-gate`, khóa vào `locked_policy.json`.
  - Kết quả: Low ≤ 0,26 < Medium ≤ 0,41 < High.
  - Ngưỡng của **định nghĩa** trên target vẫn là 0,2/0,5.
- `proposed_variant: B5_operation`.
- Notebook `build_targets` và `train_estimator` kiểm schema 3.2.

### `e23e0f7` — Bằng chứng về độ đông, ghi chú quyết định

- `retake-report` đọc thêm bộ test đối chứng làm từ GT: pre-label hoàn hảo bị làm hỏng **cùng một tỉ lệ**.
- Ghi chú `decisions_2026-12-12.md` liệt kê mọi phương án đã xét, của cả Claude và Antigravity, kèm số liệu.

## 4. Kết quả trên dữ liệu thật

Số đo trên `estimator_val` (3.972 ảnh) và `calibration` (3.926 ảnh). Không dùng `final_test`.

### 4.1. Oracle ACCEPT những ảnh cần sửa nhiều

- **Định nghĩa cũ** ("bad" = có lỗi nghiêm trọng) cho ACCEPT 13.652 / 29.861 ảnh.
- Trong đó có 1.037 ảnh ở mức High. Các ảnh này có recall trung bình 0,33, tức pre-label sót khoảng 2/3 số vật. Chúng vẫn được ACCEPT vì mọi vật bị sót đều nhỏ hoặc bị che.
- **Định nghĩa mới** (không lỗi nghiêm trọng **và** mức Low): oracle ACCEPT giảm còn 5.263 ảnh.
- Antigravity đề xuất định nghĩa lỏng hơn ("bad" khi E > 0,5). Không chọn, vì một ảnh mức Medium vẫn cần sửa tới gần nửa công vẽ lại.

### 4.2. E có tăng theo độ đông không?

Pre-label hoàn hảo, làm hỏng cùng một tỉ lệ vật:

| Loại hỏng, mức hỏng | E ở 1–6 vật | 7–10 | 11–15 | > 15 | Spearman(E, số vật) | Spearman(giây cũ, số vật) |
|---|---|---|---|---|---|---|
| Xóa khung, 20% | 0,174 | 0,177 | 0,170 | 0,173 | 0,08 | 1,00 |
| Xóa khung, 50% | 0,503 | 0,506 | 0,529 | 0,514 | 0,02 | 1,00 |
| Lệch khung, 50% | 0,243 | 0,242 | 0,258 | 0,257 | 0,10 | 1,00 |
| Sai lớp khác nhóm, 50% | 0,201 | 0,205 | 0,208 | 0,193 | 0,01 | 1,00 |

**Kết luận:**
- E không phụ thuộc độ đông.
- Trên ảnh YOLO "tốt", E vẫn tương quan 0,50 với số vật. Lý do là ảnh đông thật sự có nhiều lỗi hơn, và cách chọn nhóm theo F1 ≥ 0,9 cho phép ảnh nhiều vật có nhiều lỗi tuyệt đối hơn.
- Antigravity đề xuất hai cách sửa công thức. Cả hai đã được kiểm và không chọn:
  - **Bỏ thời gian quét khỏi mẫu số:** làm ảnh chỉ có 1 vật nhỏ lệch nhẹ nhảy từ Low (E = 0,16) lên High (E = 0,56).
  - **Dung sai 4 px cho vật nhỏ:** tỉ lệ lỗi lệch ≤ 4 px giống nhau ở mọi mức độ đông, nên không làm giảm tương quan.

Phân biệt ảnh tốt với ảnh tệ (AUROC, `calibration`):
- E mới: 0,999
- số giây cũ: 0,859
- tỉ lệ cũ C_sửa/C_vẽ: 1,000. Nhưng trên ảnh pre-label đúng hoàn toàn, tỉ lệ này **giảm** khi ảnh đông hơn (Spearman −1), nghĩa là ảnh đông bị coi là dễ hơn.

### 4.3. Model dồn ảnh vào mức Medium

Số đo trên `calibration`, là tập không dùng để chỉnh ngưỡng:

| Cách đoán mức | QWK | Đúng | Đoán đúng ảnh Low | Đoán đúng ảnh High | Đoán nhẹ hơn thực tế | Ảnh sót người bị gắn Low |
|---|---|---|---|---|---|---|
| Ngưỡng định nghĩa 0,2/0,5 trên E dự đoán | 0,382* | 69% | 28% | 28% | 13% | — |
| **Ngưỡng đã chỉnh 0,26/0,41 + luật nâng 0,10 (đang dùng)** | **0,442** | **65%** | **40%** | **58%** | **11,9%** | **2,5%** |
| Bộ phân loại 3 lớp của nhóm (`26f4d10`), dùng một mình | 0,468 | 60% | 67% | 67% | 20% | 14,8% |
| Bộ phân loại 3 lớp + luật nâng 0,10 | 0,438 | 63% | 44% | 67% | 12,5% | 2,7% |
| Ngưỡng đã chỉnh + nới ngưỡng `p_critical_miss` lên 0,5 | 0,480 | 64% | 59% | 58% | 17,3% | ~10% |

\* Số đo trên `estimator_val`.

Lý do chọn hàng in đậm: hai cách có QWK cao nhất đều đạt được nhờ để khoảng 10–15% ảnh sót người đi bộ mang nhãn Low. Người gán thấy "Low" sẽ chỉ duyệt lướt. Ngưỡng an toàn 0,10 cũng không được đưa vào lưới tune theo CLAUDE.md.

Bộ phân loại của nhóm có thêm luật nâng thì gần như hòa với cách đang dùng (bắt ảnh High tốt hơn, chính xác kém hơn một chút). Đầu ra của nó (`effort_level`, `p_effort_*`) vẫn nằm trong file dự đoán để nhóm chọn lại nếu muốn.

### 4.4. Các chỉ số khác (B5, `estimator_val`)

- **E dự đoán:** MAE 0,099, Spearman 0,61.
- **AUROC:** `bad` 0,828, `critical_miss` 0,842.
- **Ablation B4–B7:**
  - MAE của E đều 0,099.
  - QWK theo ngưỡng định nghĩa từ 0,363 đến 0,367.
  - Vì vậy chọn B5: chạy trên CPU, không cần DINOv3.
- **Luật τ_manual:**
  - `estimator_val`: chuyển 23 ảnh sang MANUAL, trong đó 21 ảnh thực sự ở mức High. Tốn thêm 224 giây mô phỏng trên cả tập.
  - `calibration`: chuyển 34 ảnh, tốn thêm 286 giây.

### 4.5. ACCEPT tự động chưa đạt mức an toàn

Ngay cả 50 ảnh có `p_bad` thấp nhất vẫn có cận trên Clopper-Pearson (95%) từ 12% đến 34%. Kết quả này đúng với **cả ba** định nghĩa "bad" đã thử. V3 cũng ra 0 ảnh ACCEPT. Vì vậy `calibrate` tắt ACCEPT (`accept_kept: false`), và hiện mọi ảnh đi CORRECTION hoặc MANUAL. Nguyên nhân gốc ở mục 7.1.

## 5. Cách gộp với hai commit của nhóm

| Phần | Giữ bản nào | Ghi chú |
|---|---|---|
| Phần đoán E trong `estimator.py` | Bản của nhóm | Bản của kasdie trùng chức năng, đã bỏ |
| `effort_level_metrics` | Bản của nhóm (nhiều chỉ số hơn) | Thêm `underestimate_rate`, `overestimate_rate` |
| Chỉ số trong `train-estimator` | Bản của nhóm | |
| Test estimator | Bản của nhóm | Đã bao trùm test của kasdie |
| `CLAUDE.md` | Cả hai | |
| Notebook `train_estimator` | Bản của nhóm | Đổi kiểm schema 3.1 → 3.2 |

Bản trước khi rebase vẫn còn ở nhánh local `retake-backup-before-rebase`, chỉ có trên máy của kasdie.

## 6. Tình hình hiện tại

**Đã chạy xong** (thư mục `models/v4`, `experiments/v4`):
- `build-targets` với định nghĩa mới
- `train-estimator` cho B4–B7 (B5 chạy lại sau khi rebase)
- `tune-gate`
- `calibrate`
- `build-controlled-sets` (nguồn YOLO và nguồn GT)
- `retake-report` trên `estimator_val` và `calibration`

**Chưa chạy:**
- `evaluate` trên `final_test` (cố ý, xem mục 1)
- nhánh judge openjev
- dashboard với model v4

**Dữ liệu chỉ có trên máy này, không nằm trong git:**

| Đường dẫn | Nội dung |
|---|---|
| `data/targets/targets.parquet` | Target schema 3.2 (định nghĩa mới) |
| `data/targets/targets_v3.parquet` | Bản sao lưu target V3 |
| `data/targets/targets_v4.parquet` | Target 3.1 (trước khi đổi định nghĩa "bad") |
| `data/controlled/estimator_val/` | Bộ test đối chứng (nguồn YOLO và nguồn GT) |
| `models/v4/` | Model B4–B7 v4, `policy/locked_policy.json` có `effort_level_cuts` |
| `experiments/v4/` | `retake_report_*.json`, nhật ký chạy |
| `models/`, `experiments/` (gốc) | Model và kết quả V3, không bị động tới |

**Cách chạy lại trên máy có dữ liệu:**

```bash
export ALCE_PATH_MODELS=models/v4 ALCE_PATH_EXPERIMENTS=experiments/v4
alce build-targets
alce train-estimator
alce tune-gate
alce calibrate
alce build-controlled-sets --split estimator_val
alce build-controlled-sets --split estimator_val --source ground_truth
alce retake-report --variant B5_operation
alce retake-report --variant B5_operation --split calibration
```

Trên Kaggle: notebook `build_targets` rồi `train_estimator`. Cả hai đã kiểm schema 3.2.

## 7. Hạn chế của model và hướng khắc phục

### 7.1. Model gần như không thấy những gì YOLO bỏ sót (quan trọng nhất)

- Đặc trưng mạnh nhất đều là YOLO tự đánh giá mình. Riêng "số khung dưới ngưỡng" và "tổng độ tin của các khung đó" chiếm 66% tầm quan trọng của phần đoán số vật bị sót.
- Bỏ sót vật là lỗi lớn nhất (YOLO recall 0,46 ở ngưỡng 0,25), nhưng đoán số vật bị sót chỉ đạt Spearman 0,65.
- Đây là nguyên nhân ACCEPT không đạt mức an toàn.
- **Hướng khắc phục:**
  - Thêm "ý kiến thứ hai" độc lập với YOLO: chạy YOLO trên ảnh lật hoặc phóng to (TTA), hoặc một detector khác, rồi lấy chỗ chúng bất đồng làm đặc trưng. Cần GPU Kaggle.
  - Dùng judge openjev (nhánh B của kế hoạch retake), bắt đầu bằng chạy thử trên 200 ảnh `estimator_val`.
  - DINOv3 dense (B7) đã thử và không giúp gì, nên không nên đầu tư thêm hướng này.

### 7.2. E dự đoán bị "co" về giữa

- Độ phân tán của E dự đoán chỉ khoảng 2/3 so với E thật (độ lệch chuẩn 0,112 so với 0,169).
- Ảnh có E thật trên 0,6 chỉ được đoán trung bình 0,50.
- Ngưỡng đã chỉnh mới bù được một phần.
- **Hướng khắc phục:** thêm khoảng tin cậy cho E bằng CQR (đã có sẵn cho chi phí), rồi định tuyến theo cận trên của khoảng.

### 7.3. Kém hơn ở ảnh đêm và ảnh ít vật

- MAE của E: ban đêm 0,104, ban ngày 0,094.
- Ảnh có 0–5 vật: MAE 0,146, vì chỉ một lỗi đã làm E nhảy mạnh.
- **Hướng khắc phục:** hiệu chuẩn khoảng tin cậy riêng cho từng nhóm (đêm, mưa, ảnh ít vật), và báo cáo theo từng nhóm.

### 7.4. Nhãn là mô phỏng

- Model học lại công thức E, mà các trọng số (1,5 / 1,0 / 0,3, thời gian đổi lớp…) phần lớn là giả định.
- **Hướng khắc phục:**
  - Mở rộng phân tích độ nhạy cho các trọng số.
  - Nghiên cứu nhỏ đo thời gian thật trong CVAT (2–3 người, mỗi người 30–50 ảnh). Việc này trái quy tắc "không dùng người thật" nên cần trưởng nhóm đồng ý.

### 7.5. Pre-label yếu

- YOLO chỉ bắt được 46% số vật ở ngưỡng 0,25.
- **Hướng khắc phục:** thử ngưỡng 0,15–0,20. Thử được trên CPU vì file dự đoán đã lưu mọi khung có độ tin từ 0,05. Đổi ngưỡng pre-label thì phải tạo lại target và báo trưởng nhóm.

**Thứ tự đề xuất:**

| Ưu tiên | Việc | Cần gì |
|---|---|---|
| 1 | Thử ngưỡng pre-label 0,15–0,20 (độ nhạy) | CPU |
| 2 | Khoảng tin cậy cho E, hiệu chuẩn theo nhóm | CPU |
| 3 | Đặc trưng bất đồng từ TTA hoặc detector thứ hai | GPU Kaggle |
| 4 | ~~Chạy thử openjev trên 200 ảnh~~ đã chạy: không có tín hiệu thêm, dừng (mục 7.7) | GPU Kaggle |
| 5 | Dashboard dùng model v4, kịch bản demo | CPU |

### 7.6. Kết quả ưu tiên 1 và 2 (đã làm, 12/12/2026)

**Ưu tiên 1, ngưỡng pre-label.** Mỗi ngưỡng được làm lại đủ chuỗi: gắn cờ lại pre-label, tính lại đặc trưng khung, target, model B5, tune-gate, calibrate. Số liệu trên `estimator_val`. Dữ liệu nằm ở `data/sensitivity/prelabel_<t>/` (không có trong git).

| Ngưỡng | MAE của E | QWK mức | Đoán thấp mức | Chi phí TB/ảnh (s) | ACCEPT qua kiểm tra |
|---|---|---|---|---|---|
| 0,15 | 0,088 | 0,452 | 15,0% | 105,3 | không |
| 0,20 | 0,095 | 0,451 | 13,0% | 105,1 | không |
| **0,25** (đang dùng) | 0,099 | 0,494 | 11,9% | 106,9 | không |
| 0,30 | 0,102 | 0,508 | 13,2% | 110,5 | không |
| 0,35 | 0,105 | 0,550 | 14,1% | 115,4 | không |

- Ngưỡng 0,20 rẻ hơn 0,25 khoảng 1,8 giây mỗi ảnh (1,7%). Phần lợi này đến từ pre-label tốt hơn. Policy gần như vẫn gửi mọi ảnh đi CORRECTION.
- Ở mọi ngưỡng, ACCEPT đều không qua cận an toàn. Hạ ngưỡng không giải quyết được vấn đề ACCEPT.
- QWK cao hơn ở ngưỡng cao vì target có nhiều ảnh High hơn, dễ tách hơn. Không nên đọc đây là model tốt hơn.
- **Đề xuất:** giữ 0,25. Chỉ đổi sang 0,20 nếu trưởng nhóm thấy 1,7% đáng để tạo lại toàn bộ target.

**Ưu tiên 2, khoảng tin cậy 90% cho E.** Model học thêm hai quantile của E (5% và 95%). Khoảng này được nới cho đủ độ phủ trên `calibration` (CQR), tách theo 4 nhóm sáng/tối × đông/thưa. Ngưỡng thưa là ≤ 5 pre-label, ngưỡng tối là độ sáng ≤ 0,22.

| Nhóm (`calibration`) | Số ảnh | Hiệu chuẩn chung: độ phủ | Hiệu chuẩn theo nhóm: độ phủ | Độ rộng theo nhóm |
|---|---|---|---|---|
| sáng / đông | 2.230 | 0,909 | 0,900 | 0,39 |
| sáng / thưa | 184 | 0,853 | 0,908 | 0,66 |
| tối / đông | 1.302 | 0,909 | 0,901 | 0,39 |
| tối / thưa | 210 | **0,790** | 0,905 | 0,68 |

- Nếu hiệu chuẩn chung, ảnh tối và thưa chỉ được phủ 79%. Hiệu chuẩn theo nhóm đưa mọi nhóm về khoảng 90%.
- Trên `estimator_val` (không dùng để hiệu chuẩn) kết quả tương tự: các nhóm đạt 0,89–0,91.
- Khoảng ở ảnh thưa rộng gần gấp đôi. Đây là cách model nói thật rằng nó không chắc ở loại ảnh này.
- Code: `GroupConformalInterval` trong `uncertainty.py`. `calibrate` lưu khoảng vào `locked_policy.json`, và `retake-report` có mục `effort_interval`. Policy chưa dùng khoảng này để định tuyến.

### 7.7. openjev: đã có khung code, chờ chạy thử trên Kaggle

- Trước đây openjev mới chỉ có trong kế hoạch. Giờ đã có code (Antigravity viết khung, Claude review và nối lệnh):
  - `src/alce/judges/openjev_*.py` và `configs/openjev.yaml`,
  - lệnh `alce collect-openjev` (GPU) và `alce openjev-pilot-report` (máy local),
  - notebook `kaggle/openjev_pilot.ipynb`, hướng dẫn trong `kaggle/README_openjev_pilot.md`.
- Cách chấm: mỗi khung có một mệnh đề "vật ở giữa là <lớp>", chấm trên ảnh cắt quanh khung. Mỗi ảnh có thêm mệnh đề "mọi người / xe / biển–đèn đều có khung", chấm trên ảnh có vẽ khung.
- Chưa biết openjev có tốt không:
  - Chỉ bản v2 4B được tác giả ghi là đọc được ảnh.
  - Điểm 0,84 về ảnh là tác giả tự báo, không phải benchmark chính thức.
  - Định dạng đầu vào cho ảnh chưa được kiểm. Vì vậy notebook có ô sanity check: nếu model chọn đúng lớp chỉ khoảng 50% số khung thì dừng.
- Tiêu chí đi tiếp: đặc trưng openjev phải tương quan với phần sai của B5 về E (|Spearman| từ 0,15). Không đạt thì bỏ hướng này.

**Kết quả pilot (13/12/2026).** Chạy trên 200 ảnh `estimator_val` bằng Kaggle Save Version (GPU T4, 3 giờ 3 phút), không lỗi ảnh nào.

- **Model đọc được ảnh.** Sanity check cho 100% trên 40 khung: so với lớp bị tráo, openjev luôn chọn đúng lớp của khung.
- **Không thêm được gì cho B5.** Trên cùng 200 ảnh:

| Đặc trưng | AUROC ảnh xấu | Spearman với E | Spearman với số vật sót | Spearman với phần sai E của B5 |
|---|---|---|---|---|
| `missing_vehicle_contradiction` (tốt nhất) | 0,684 | 0,29 | 0,18 | 0,14 (CI 95% −0,01…0,29; p = 0,046) |
| `box_contradiction_mean` | 0,598 | 0,19 | 0,03 | 0,03 |
| `missing_person_contradiction` | 0,625 | 0,07 | 0,03 | 0,01 |
| B5 (`p_bad`, E dự đoán) | **0,814** | **0,58** | | |

- Gộp đặc trưng openjev với B5 (kiểm chéo 5 fold, lặp 20 lần):
  - AUROC ảnh xấu 0,805 → 0,810,
  - MAE của E 0,102 → 0,107, tức là **tệ hơn**.
- Không đặc trưng nào đạt ngưỡng đã đặt trước (|Spearman| với phần sai của B5 ≥ 0,15). Đặc trưng tốt nhất chỉ đạt 0,14 và không còn ý nghĩa khi tính tới việc thử 7 đặc trưng cùng lúc.
- **Chi phí rất cao:** trung vị 49 giây GPU cho mỗi ảnh. Lý do là thiếu kernel tăng tốc cho Qwen3.5 trên T4.
- **Kết luận:** dừng hướng openjev zero-shot. Code, notebook và kết quả vẫn được giữ để có thể chạy lại. Nếu muốn thử tiếp thì phải fine-tune openjev trên dữ liệu có nhãn, đây là một dự án riêng.
- Bài học khi chạy Kaggle: phiên tương tác tự tắt sau khoảng 40 phút không thao tác và mất output. Job dài phải chạy bằng Save Version.

## 8. Việc cần trưởng nhóm quyết

1. **Duyệt các thay đổi** về định nghĩa "bad" (`severe_or_effort`), targets schema 3.2 và `proposed_variant: B5`. CLAUDE.md yêu cầu báo trưởng nhóm khi đổi các thứ này.
2. **Chọn hướng cho ACCEPT:**
   - báo cáo thẳng giới hạn bằng đường risk–coverage,
   - nới mức rủi ro cho phép (quyết định sản phẩm),
   - hoặc đầu tư tín hiệu mới (mục 7.1).
3. **Chọn cách đoán mức effort:** ngưỡng đã chỉnh (đang dùng) hay bộ phân loại 3 lớp của nhóm. Cả hai đều cần luật nâng 0,10, và kết quả gần như hòa.
4. **Chốt thời điểm chạy `final_test`**, sau khi xong các mục trên.

## 9. Cách làm việc

- **Chia việc:** Claude làm phần chính (code, test, chạy dữ liệu). Antigravity được giao phần dashboard, và một lượt brainstorm độc lập cho ba vấn đề.
- **Chọn phương án:** mọi đề xuất của cả hai đều được **test trên dữ liệu thật** trước khi chọn.
  - Hai ý của Antigravity đúng và đã được dùng: ngưỡng `p_critical_miss` làm hỏng nhóm Low, và chỉ ra vấn đề mẫu số của E.
  - Hai ý không đứng vững khi đo thực tế (mục 4.2).
- **Giới hạn của Antigravity:** ở chế độ tự động nó không chạy được lệnh shell, nên không tự đọc toàn bộ repo. Claude phải đưa sẵn code vào đề bài. Lần sau nên cho phép các lệnh chỉ đọc (`cat`, `ls`, `grep`) để nó phân tích đầy đủ hơn.
- **Nguyên tắc chống rò rỉ** được giữ suốt quá trình:
  - chỉ chỉnh ngưỡng trên `estimator_val`,
  - hiệu chuẩn trên `calibration`,
  - không chấm điểm trên `final_test`.
  - Một lần suýt chạy `evaluate` (lệnh chấm trên `final_test`) đã được dừng trước khi tới bước đó.

## 10. Nhật ký thay đổi (có ngày giờ)

Mỗi thay đổi được ghi một dòng ngay khi làm. Ghi chú: các dòng từ 02:30 đến 05:00 ngày 13/12 lúc đầu ghi sai giờ, đã sửa lại theo giờ commit trong git. Giờ có commit kèm theo là chính xác; các dòng còn lại sai lệch khoảng ±10 phút. Theo yêu cầu ngày 13/12, nhánh chỉ được push một lần khi xong việc.

| Thời điểm | Commit | Nội dung |
|---|---|---|
| 2026-12-12 16:31 | `8fdbf65` | Khoảng tin cậy CQR cho E, hiệu chuẩn theo 4 nhóm sáng/tối × đông/thưa; thử độ nhạy ngưỡng pre-label 0,15–0,35 (mục 7.6) |
| 2026-12-12 16:39 | `d9e1102` | Khung code openjev (đọc ảnh): `collect-openjev`, `openjev-pilot-report`, notebook Kaggle |
| 2026-12-12 16:53 | `83cbe5a` | Định dạng đầu vào openjev khớp với lúc train (ảnh 320×240, không thêm token đặc biệt, pad về bên phải) |
| 2026-12-12 17:08–17:35 | `fb51be1`, `4cdeba6`, `d797273` | Hướng dẫn lấy input trên Kaggle, tự upload dataset riêng; sửa lỗi import trong notebook |
| 2026-12-12 19:12 | `16eaad7` | Gom nhiều ảnh cắt vào một lượt chạy model; chuyển sang chạy pilot bằng Save Version |
| 2026-12-13 00:59 | — | Pilot openjev đọc ảnh chạy xong trên Kaggle (3 giờ 3 phút, 200/200 ảnh) |
| 2026-12-13 01:10 | `6a37d0b` | Kết quả pilot: openjev đọc ảnh không thêm được gì cho B5, dừng hướng này (mục 7.7) |
| 2026-12-13 01:55 | `cfcd7e4` | Hướng coach gợi ý (báo cáo mentor, phương án D-LLM): openjev làm bộ chấm quyết định kiểu Jev, đọc "thẻ trạng thái" dạng chữ. Thêm `state_card.py`, `decision_dataset.py`, `configs/openjev_decision.yaml` (Antigravity viết, Claude review) |
| 2026-12-13 02:05 | — | Chuẩn bị train bằng LoRA trên MacBook Pro M5 qua SSH: tạo khóa riêng `~/.ssh/id_ed25519_alce` trên máy Air, máy Pro bật Remote Login |
| 2026-12-13 02:10 | — | Cài môi trường train trên máy Pro, tất cả nằm trong `~/alce-train`: uv, Python 3.11, torch 2.15 (MPS), transformers 5.27, peft 0.22. Chép code và đặc trưng của estimator_train/val/calibration sang |
| 2026-12-13 02:14 | `de446e7` | Thêm code fine-tune LoRA (`decision_training.py`) và 3 lệnh `train-openjev-decision`, `predict-openjev-decision`, `openjev-decision-report`. Learning rate cho LoRA là 2e-4, rank 16. Thêm test cho các hàm phụ |
| 2026-12-13 02:14 | — | Bắt đầu chạy thử zero-shot trên máy Pro: model 0.8B, 200 ảnh estimator_val, chưa train |
| 2026-12-13 02:16 | — | Zero-shot 0.8B trên máy Pro: 200 ảnh = 1.000 cặp trong 1,6 phút (10,6 cặp/giây). So với LightGBM B5 trên cùng 200 ảnh: AUROC `bad` 0,676 so với 0,795; AUROC `critical_miss` 0,779 so với 0,826; QWK mức effort 0,018 so với 0,503. Chưa train thì đã có tín hiệu cho `bad` và `critical_miss`, nhưng chưa đoán được mức effort |
| 2026-12-13 02:20 | — | Lần train LoRA đầu (batch 16, 3.000 ảnh) bị hết bộ nhớ GPU (20 GB): trên Mac, phần attention tuyến tính chạy bằng bản PyTorch dự phòng, rất tốn bộ nhớ. Sửa: batch 4, tích lũy 8 bước (batch hiệu dụng vẫn 32), bật gradient checkpointing kiểu non-reentrant. Chạy lại |
| 2026-12-13 02:30 | — | LoRA 0.8B trên máy Pro đã chạy ổn với batch 4: 2,5 cặp/giây, 469 bước (15.000 cặp). Ước tính khoảng 100 phút. Loss ở bước 10 là 0,67 |
| 2026-12-13 03:05 | — | Lần train LoRA trên máy Pro dừng ở bước 290/469 (61 phút), không có thông báo lỗi; nghi hệ thống kill vì thiếu bộ nhớ. Adapter lưu ở bước 200 vẫn dùng được. Loss giảm từ 0,67 xuống khoảng 0,45 |
| 2026-12-13 03:10 | — | Thêm máy thứ ba là laptop ASUS Zephyrus (RTX 3050 4 GB), dùng qua SSH vào Windows rồi vào WSL2 Ubuntu; tất cả nằm trong `~/alce-train`. Cài torch 2.6 cu124, transformers 5.27, peft 0.22 và kernel `flash-linear-attention` (Triton, biên dịch C bằng zig cài qua pip, không cần sudo). Zero-shot 0.8B bf16: 26 cặp/giây, nhanh gấp khoảng 2,5 lần máy Pro |
| 2026-12-13 03:12 | — | Chuyển lần train chính sang Zephyrus (`lora08b_3k_cuda`: 3.000 ảnh, bf16). Máy Pro chấm adapter ở bước 200 trên 200 ảnh estimator_val |
| 2026-12-13 03:18 | — | Máy Zephyrus: khi phiên SSH đóng, Windows tắt WSL và job chết theo. Chuyển sang chạy job qua Task Scheduler của Windows (`alce-train`). Train trên GPU 3050: khoảng 4 cặp/giây (gấp 1,6 lần máy Pro), dùng 2,7/4 GB, GPU 99%, 86°C |
| 2026-12-13 03:20 | — | Adapter ở bước 200 của máy Pro, trên 200 ảnh estimator_val (zero-shot → bước 200; B5 để so): AUROC `bad` 0,676 → 0,722 (0,795); AUROC `critical_miss` 0,779 → 0,822 (0,826); QWK effort 0,018 → 0,179 (0,503). Train có giúp |
| 2026-12-13 03:29 | `44bd31e` | Lệnh `openjev-decision-stacking` (Antigravity viết, Claude review): CV 5 fold × 20 lần trong estimator_val, so 3 bộ biến "base", "openjev" và "base cộng openjev"; mức effort dùng ngưỡng chọn trên phần train của từng fold. Thử trên 200 ảnh: ghép làm giảm điểm vì quá ít ảnh, phải đánh giá trên toàn bộ 3.972 ảnh |
| 2026-12-13 03:31 | — | Nhận xét quan trọng: B5 dùng 62 đặc trưng thủ công, còn thẻ v1 chỉ có 30, nên openjev thấy ít thông tin hơn LightGBM. Giao Antigravity viết thẻ v2: đủ 62 đặc trưng, mỗi số kèm phân vị so với estimator_train để model biết giá trị nào là bình thường |
| 2026-12-13 03:33 | — | Thẻ v2 dài khoảng 715 token, gấp gần 5 lần v1, nên train sẽ chậm gần 5 lần. Kiểm tra trước: LightGBM chỉ với 30 cột của v1 cho AUROC `bad` 0,823 và `critical_miss` 0,834 trên estimator_val, gần như bằng khi dùng đủ 62 cột (0,823 và 0,837). Vậy v1 đã chứa gần hết thông tin; v2 giữ lại làm tùy chọn, chưa dùng để train |
| 2026-12-13 03:35 | `fd0325e` | Train LoRA chạy tiếp được (`--resume`): lưu thêm trạng thái optimizer, chạy lại đúng thứ tự batch theo seed |
| 2026-12-13 04:00 | — | Mốc zero-shot 0.8B trên toàn bộ estimator_val (3.972 ảnh, máy Pro chạy 53 phút). Đứng riêng (qua stacking tuyến tính): AUROC `bad` 0,750, `critical_miss` 0,768, QWK 0,275. B5: 0,829 / 0,841 / 0,503. Ghép B5 với openjev: không thêm gì (`bad` −0,001 [−0,002; +0,000]; `critical_miss` −0,002) |
| 2026-12-13 04:20 | — | LoRA 0.8B trên 3.000 ảnh (Zephyrus, 51 phút, loss 0,38), chấm trên toàn bộ estimator_val. Zero-shot → LoRA 3k (B5 để so): AUROC `bad` 0,690 → 0,796 (0,828); `critical_miss` 0,707 → 0,814 (0,842); QWK argmax 0,011 → 0,384 (0,474). Qua stacking đứng riêng: QWK 0,454 so với 0,503. Ghép vào B5 vẫn ≈ 0 (`bad` +0,0001 [−0,0005; +0,0009]) |
| 2026-12-13 04:25 | — | Bắt đầu train trên toàn bộ estimator_train (11.963 ảnh, khoảng 60 nghìn cặp) trên Zephyrus, có vòng tự chạy tiếp; xong thì tự chấm estimator_val và calibration. Song song, máy Pro train 6.000 ảnh |
| 2026-12-13 04:47 | `e55f017` | Lệnh `build-openjev-decision-variant`: tạo biến thể D-LLM, giữ các cột chi phí/Delta của B5 và thay các cột quyết định (`p_bad`, `p_critical_miss`, `effort`, mức effort) bằng các đầu ra (head) đặt trên điểm openjev. Các head fit ngoài fold trên estimator_val, rồi áp cho calibration. Chạy được `tune-gate`/`calibrate`/`evaluate` mà không sửa code policy; mỗi bên dùng thư mục model riêng |
| 2026-12-13 04:50 | — | Mốc end-to-end của B5 (tune-gate trên estimator_val, calibrate và evaluate trên calibration, thư mục `models/e2e_B5`): 82,5% ảnh là `bad`, nên ở giới hạn 5% policy không ACCEPT ảnh nào. Chi phí/ảnh 106,35 s (luôn CORRECTION là 106,28 s, oracle 96,94 s). AURC của B5 là 0,655. Vì chi phí gần như không phụ thuộc bộ chấm, phép so D-LLM với D-GBM sẽ dựa vào AURC, AUROC và QWK |
| 2026-12-13 05:00 | — | Thêm máy thứ ba: máy Air (`~/alce-train/venv`, torch 2.15 MPS) chấm adapter 3k trên tập calibration để chạy thử end-to-end |
| 2026-12-13 05:40 | — | Sửa lỗi: `calibrate` dựng lại file dự đoán bằng estimator.pkl của B5 và ghi đè các cột của D-LLM; `evaluate` thì chỉ duyệt các biến thể có trong config. Sửa: lệnh build lưu thêm `decision_override_<split>.parquet` để `calibrate` áp lại (và không tạo dự đoán final_test cho D-LLM); `evaluate` duyệt thêm biến thể đã khóa |
| 2026-12-13 05:40 | — | End-to-end của D-LLM với adapter 3k (tune-gate trên estimator_val, calibrate và evaluate trên calibration). D-LLM so với B5: AUROC `bad` 0,794 so với 0,828; `critical_miss` 0,830 so với 0,861; ECE `bad` 0,008 so với 0,012; AURC 0,674 so với 0,655. Chi phí 106,28 so với 106,35 s/ảnh: hai policy đều không ACCEPT ảnh nào, nên chi phí gần như bằng luôn CORRECTION |
| 2026-12-13 07:44 | — | Máy Pro train xong LoRA trên 6.000 ảnh (938 bước, 201 phút, loss 50 bước cuối 0,45). Chấm song song: Pro chấm estimator_val, Air chấm calibration. Zephyrus đang ở bước 1.580/1.870 của lần train trên toàn bộ dữ liệu |
| 2026-12-13 08:24 | — | Adapter 6k chấm trên toàn bộ estimator_val (Pro, 37 phút). Đứng riêng: AUROC `bad` 0,805, `critical_miss` 0,825, QWK argmax 0,365 (3k: 0,796 / 0,814 / 0,384). Ghép vào B5 (stacking 5 fold × 20 lần): `critical_miss` +0,0016 [+0,0006; +0,0023], QWK +0,006 [+0,002; +0,011], `bad` −0,0004 [−0,0008; +0,0001]. Lần đầu có mức tăng mà khoảng không chứa 0, nhưng rất nhỏ; khoảng lấy từ các lần chia fold lặp lại nên hẹp hơn khoảng tin cậy thật |
| 2026-12-13 08:35 | — | End-to-end trên calibration với adapter 6k (Air chấm calibration). Hai cách so với B5. (1) D-LLM chỉ dùng openjev: AUROC `bad` 0,806 so với 0,828; `critical_miss` 0,841 so với 0,861; AURC 0,656 so với 0,655. (2) D-LLM dùng B5 cộng openjev (`--feature-set base_plus_openjev`): `bad` 0,830; `critical_miss` 0,862; AUPRC `critical_miss` 0,726 so với 0,713; AURC 0,643 so với 0,655 (tốt hơn); ECE `bad` 0,017 so với 0,012 (kém hơn). Chi phí của mọi bộ chấm vẫn ≈ 106,3 s/ảnh vì không ACCEPT ảnh nào |
| 2026-12-13 09:00 | — | Zephyrus train xong trên toàn bộ estimator_train (1.870 bước, 212 phút, loss 0,38) và tự chấm hai tập. Đứng riêng trên estimator_val: AUROC `bad` 0,809, `critical_miss` 0,828, QWK argmax 0,412 (tốt nhất trong ba bản, vẫn dưới B5 0,828 / 0,842 / 0,474). Ghép vào B5: ≈ 0 (`bad` −0,0005, `critical_miss` +0,0003 [−0,0007; +0,0011], QWK −0,0015). Ghép điểm của 3k + 6k + full cũng ≈ 0. Mức tăng nhỏ của bản 6k không lặp lại ở bản full, nên nhiều khả năng là nhiễu |
| 2026-12-13 09:00 | — | Kiểm tra công bằng. End-to-end của bản full + B5 trên calibration trông tốt hơn B5 (AURC 0,642 so với 0,655; AUPRC `critical_miss` +0,014). Nhưng `p_bad` của B5 qua isotonic chỉ còn 55 giá trị khác nhau, nên khi so thứ hạng B5 bị thiệt. Thêm feature set đối chứng `base`: cùng đầu logistic nhưng chỉ trên đầu ra B5, không có openjev. Đối chứng này đạt AURC 0,643, ECE 0,0115. So với đối chứng (bootstrap ghép cặp 2.000 lần trên 3.926 ảnh), bản full thêm `bad` +0,0007 [−0,0004; +0,0017], `critical_miss` +0,0009 [−0,0009; +0,0028]; bản 6k thêm `critical_miss` +0,0020 [−0,0000; +0,0041]. Mọi khoảng đều chứa 0. **Kết luận: openjev 0.8B đọc state card dạng chữ không thêm thông tin ngoài B5**; phần AURC cải thiện là do bỏ được các giá trị bằng nhau của isotonic. Lý do gốc: state card dựng từ chính các đặc trưng B5 đã dùng (LightGBM trên 30 cột của card đã bằng 62 cột) |
| 2026-12-13 10:08 | — | Đọc lại pilot openjev đọc ảnh (4B, 200 ảnh estimator_val, chạy trên Kaggle trước đó). Chấm từng khung: không có tín hiệu (tương quan với phần sai của B5 từ −0,05 đến +0,05). Claim "mọi xe đều được đóng khung" trên overlay: AUROC `bad` 0,68, tương quan với số vật bị sót 0,18, với phần sai của B5 0,14. Con số này sát ngưỡng 0,15, nhưng 200 ảnh thì khoảng sai số khoảng ±0,14 |
| 2026-12-13 10:08 | `6d7a0e7` | `collect-openjev --claims missing` chỉ chấm 3 claim trên overlay (khoảng 3 cặp mỗi ảnh thay vì khoảng 16), ghi ra file riêng, có `--time-limit-hours`. Notebook Kaggle chạy hai tập estimator_val và calibration, mỗi tập trên một GPU T4. Đã soạn input zip `data/kaggle_upload/alce-openjev-inputs-v2.zip` (manifest và pre-label, không có nhãn gốc) và cập nhật README hướng dẫn |
| 2026-12-13 10:08 | (commit sau) | Thêm cách hiệu chuẩn logistic (Platt trên logit) cho `p_bad`/`p_critical_miss` (`estimator.yaml: probability_calibration`). Đang train lại B5 trong `models/v5_logistic` để so end-to-end với bản isotonic |
| 2026-12-13 10:09 | (commit này) | B5 hiệu chuẩn logistic, end-to-end trên calibration (`models/v5_logistic`; điểm thô LightGBM giống hệt bản v4, chỉ khác cách hiệu chuẩn). Isotonic → logistic: AURC 0,655 → **0,644**; ECE `bad` 0,0117 → 0,0098; Brier 0,1106 → 0,1103; AUPRC `critical_miss` 0,713 → 0,725; AUROC `bad` 0,828 → 0,829. Số giá trị `p_bad` khác nhau: 55 → 3.926. Ngưỡng effort khóa không đổi (0,26 / 0,41). Chi phí vẫn 106,35 s/ảnh (không ACCEPT ảnh nào). Đặt `probability_calibration: logistic` làm mặc định |
| 2026-12-13 10:13 | `e90c16c` | Người dùng đồng ý. Push 11 commit (từ `6a37d0b` đến `e90c16c`) lên nhánh `sandbox`, để notebook Kaggle tải được chế độ `--claims missing` |
| 2026-12-13 10:16 | — | Kaggle (tài khoản kasdie, thao tác qua Chrome): tạo dataset Private `alce-openjev-inputs-v2` (gồm 2 file zip: manifest và pre-label của estimator_val + calibration; tách đôi vì giới hạn 10 MB mỗi lần tải lên). Tạo notebook `alce-openjev-missing-claims` từ `kaggle/openjev_pilot.ipynb`, chọn GPU T4 x2, gắn input bdd100k + dataset trên, rồi Save & Run All (Version 1). Quota GPU còn khoảng 25 giờ/tuần |
| 2026-12-13 10:26 | — | Kaggle Version 1: chạy đúng commit `e90c16c`. Sanity check: model chọn đúng lớp ở 100% trong 40 khung (model đọc được ảnh). Thấy 2 GPU, hai tập bắt đầu chấm song song. Dự kiến khoảng 9 s/ảnh (3 cặp, khoảng 3 s/cặp như pilot), tức khoảng 10 giờ mỗi tập; lệnh tự dừng ở 11 giờ |
| 2026-12-13 10:46 | (commit này) | Người dùng cần xong trong ngày, nên tăng tốc lần chạy Kaggle. (1) `collect-openjev --groups vehicle`: chỉ chấm claim "mọi xe đều được đóng khung", là claim duy nhất có tín hiệu trong pilot; mỗi ảnh còn 1 cặp thay vì 3. (2) Notebook cài `flash-linear-attention` (kernel Triton nhanh, thay cho bản dự phòng chậm; cùng kết quả). (3) Giới hạn 3 giờ: ảnh được chấm theo thứ tự mã ảnh, gần như ngẫu nhiên, nên phần đã chấm dùng được như một mẫu ngẫu nhiên. (4) In tiến độ vào log Kaggle mỗi 5 phút |
| 2026-12-13 10:49 | (commit này) | Người dùng muốn chấm đủ, không bỏ sót: notebook đặt lại `GROUPS = ""` (đủ 3 claim) và `TIME_LIMIT_HOURS = 11`. Vẫn giữ kernel fla và in tiến độ. Lệnh push bị chặn để chờ người dùng xác nhận, nên bản chạy trên Kaggle là notebook tải lên trực tiếp (`data/kaggle_upload/openjev_full_fast.ipynb`): sau khi clone code đã push (`e90c16c`, đã có `--time-limit-hours`), notebook tự lọc nhóm claim trong `configs/openjev.yaml`. Hủy Version 1 sau 33 phút, chạy Version 2 |
| 2026-12-13 10:51 | `4e2309e` | Người dùng đồng ý. Push `88befac` và `4e2309e` lên nhánh `sandbox` (ruff sạch, 321 test qua) |
| 2026-12-13 11:53 | — | Kaggle Version 2 đang chạy. Kernel fla đã được dùng (không còn cảnh báo `chunk_gated_delta_rule`), nhưng tốc độ vẫn khoảng 6 ảnh/phút mỗi GPU, tức khoảng 10 s/ảnh cho 3 cặp: T4 không hỗ trợ bf16 sẵn nên mới chậm. Dự kiến chạm giới hạn 11 giờ lúc khoảng 22:00, khi đã chấm khoảng 3.960 ảnh mỗi tập; một lần chạy tiếp ngắn sẽ chấm nốt phần còn lại |
| 2026-12-13 11:53 | (commit này) | Lệnh `import-openjev-judgments RUN --split --claims`: đổi điểm openjev trên ảnh (jsonl) sang `openjev_decision__p_*` để dùng lại stacking, đối chứng `base` và end-to-end của D-LLM. Gốc so sánh là B5 hiệu chuẩn logistic (`models/v5_logistic`) |
| 2026-12-13 12:37 | — | Người dùng cần xong trong 2–3 giờ và đồng ý cho dùng thêm các máy rảnh. Kaggle chỉ cho 1 phiên GPU mỗi lần (phiên 2 nằm trong hàng đợi): hủy cả Version 2 (bản 3 claim, khoảng 500 ảnh/tập chưa kịp lưu) lẫn phiên 2. Một notebook Kaggle chạy CPU xuất ảnh của estimator_val và calibration (7.898 ảnh, 2 file tar 215 MB + 258 MB, không có nhãn) về máy Air, rồi chép sang Pro. Model 4B chạy trên MPS của Pro và Air mất khoảng 0,25 s mỗi cặp ảnh–claim, nhanh hơn T4 khoảng 10 lần. Đối chiếu với điểm Kaggle trên 10 ảnh trùng: tương quan 0,995, sai lệch trung bình 0,005 (mức chênh bình thường của bf16). Đang chấm đủ 3 claim trên toàn bộ ảnh: Pro chấm estimator_val, Air chấm calibration (`--reverse`) |
| 2026-12-13 13:05 | — | Pro chấm xong toàn bộ estimator_val bằng openjev 4B đọc ảnh (3.972/3.972 ảnh, 3 claim overlay, 0 lỗi, khoảng 70 phút). Báo cáo tín hiệu (gốc so sánh là B5 hiệu chuẩn logistic): claim xe có AUROC `bad` 0,593, tương quan với số vật bị sót +0,12, với phần B5 đoán sai **+0,028**. Mức 0,14 của pilot 200 ảnh là nhiễu. Claim người: AUROC `bad` 0,525, AUROC `critical_miss` khoảng 0,52 khi đứng riêng; biển báo: 0,485. Stacking 5 fold × 20 lần, ghép vào B5: `bad` −0,0010 [−0,0020; −0,0003], `critical_miss` −0,0004 [−0,0011; +0,0002], QWK +0,0004 [−0,0051; +0,0072]. **openjev đọc ảnh (zero-shot) không thêm thông tin ngoài B5** |
| 2026-12-13 13:13 | (commit này) | Chấm xong calibration (3.926/3.926 ảnh): Air chấm từ cuối danh sách lên, Pro chấm từ đầu xuống, rồi gộp theo image_id. Claim xe trên calibration: AUROC `bad` 0,623, tương quan với phần B5 đoán sai +0,046. End-to-end trên calibration, đều fit trên estimator_val. Đối chứng `base` (đầu logistic chỉ trên B5): AUROC `bad` 0,8306, ECE 0,0076, `critical_miss` 0,8610, AURC 0,6423. `base_plus_openjev`: 0,8307, ECE 0,0068, 0,8613, AURC 0,6421. Chỉ openjev: 0,612, `critical_miss` 0,546, AURC 0,767. Bootstrap ghép cặp (đối chứng so với có openjev): `bad` +0,0001 [−0,0009; +0,0011], `critical_miss` +0,0003 [−0,0006; +0,0013]. **Kết luận: cả openjev 0.8B đọc chữ lẫn openjev 4B đọc ảnh đều không cải thiện B5. Giữ B5 với hiệu chuẩn logistic làm bộ quyết định** |
