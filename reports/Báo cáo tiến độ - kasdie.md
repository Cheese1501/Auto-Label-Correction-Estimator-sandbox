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
| 2026-12-13 14:21 | — | So sánh với nhánh `origin/dev` của một bạn trong nhóm (V5, 28 commit từ 12/12 09:54 đến 13/12 09:08, tách ra từ W10 `9b6d79c`). V5 chuyển sang ước lượng lỗi theo từng box và từng vùng (Head A, B1, B2), với 3 workflow Quick Review / Targeted / Manual, bỏ pipeline LoRA Qwen, đã chạy final_test và CVAT thật. Theo tài liệu của V5: J 131,5 so với luôn Quick Review 135,6 s mô phỏng; tự ghi các điểm yếu (Head A gần như không ảnh hưởng quyết định, không nhận ra box bị dịch / đổi lớp / box giả, recall mức Low khoảng 9%). **Người dùng quyết định đi theo hướng mentor đã duyệt** (D-LLM đọc state card, 3 quyết định ACCEPT / CORRECTION / MANUAL); chỉ mượn từ V5 những phần không đổi kiến trúc đã duyệt |
| 2026-12-13 14:40 | — | Vì sao policy không bao giờ ACCEPT (calibration, B5 logistic): ngay cả 2% ảnh có p_bad thấp nhất vẫn có 23% ảnh `bad`, 5% thấp nhất có 32%, nên không ngưỡng nào chứng nhận được mức rủi ro 1–10%. Trong 10% ảnh "an toàn" nhất, ảnh `bad` trung bình sót 3,0 vật (ảnh tốt 1,0) và có khoảng 1 lỗi nghiêm trọng; khoảng một nửa số ảnh `bad` ở đây chỉ vượt ngưỡng effort một chút (E trong khoảng 0,2–0,3). Thêm các mức 0,15 / 0,20 / 0,30 vào `risk_coverage_levels` (chỉ để báo cáo, policy không đổi) |
| 2026-12-13 14:40 | — | State card v3 cho D-LLM (giao Antigravity, Claude kiểm tra): card v1 + 12 box có độ tin thấp nhất (lớp, độ tin, kích thước, vị trí, chồng lên box khác lớp) + 6 ứng viên không được phủ, và tùy chọn thêm dòng dự đoán OOF của B5 ("người kiểm tra thứ hai"). Lệnh `train/predict-openjev-decision --card-version v3 [--with-base-predictions]`. Đang train LoRA 0.8B trên 3.000 ảnh: Zephyrus chạy v3 + B5, Pro chạy v3 không có B5 |
| 2026-12-13 14:40 | — | Nhóm đặc trưng mới `prelabel_context` (context-v1, giao Antigravity, Claude kiểm tra): tóm tắt theo nhóm lớp (người / xe / xe hai bánh / đèn-biển) và theo từng box, chỉ từ detection đã lưu (pre-label + ứng viên 0,05–0,25), không đọc ảnh hay GT. Chung hàm `build_feature_frame` với API; lệnh `extract-context-features` bổ sung cho cache cũ (17 s cho 4 tập). Biến thể `B5c_context` (`models/v6_context`). So với B5 logistic trên calibration (bootstrap ghép cặp 1.000 lần): AUROC `bad` 0,829 → **0,837** (+0,008 [+0,003; +0,012]); AUROC `critical_miss` 0,861 → **0,897** (+0,036 [+0,027; +0,046]); AUPRC `critical_miss` 0,725 → **0,783** (+0,058 [+0,040; +0,075]); AURC 0,644 → **0,638** (−0,006 [−0,009; −0,002]); MAE effort 0,098 → **0,095** (−0,003 [−0,004; −0,002]). estimator_val cho kết quả cùng chiều. Đây là mức cải thiện đầu tiên so với B5 mà mọi khoảng tin cậy đều không chứa 0. Với đầu `critical_miss`, nhóm "ứng viên người không được phủ" chiếm khoảng 62% mức đóng góp |
| 2026-12-13 14:59 | — | Context-v2 (giao Antigravity): thêm 20 đặc trưng theo đúng ngưỡng kích thước của target (ứng viên người ≥ 16 px, vật ≥ 32 px, người bị đóng khung lớp khác, khung người lệch IoU 0,3–0,5, cụm ứng viên chồng nhau). So với v1: estimator_val AUPRC `critical_miss` +0,005 [+0,000; +0,010], các chỉ số khác ≈ 0; calibration ≈ 0. Giữ v2 (chọn trên estimator_val, không kém ở chỉ số nào). Lưới 5 bộ siêu tham số LightGBM (số lá 15/31/63, tối thiểu dữ liệu mỗi lá 20/50/100, feature_fraction 0,5, l2 5, learning rate 0,015) trên estimator_val: chênh lệch ≤ 0,002, giữ tham số mặc định |
| 2026-12-13 14:59 | — | Thử mô hình chấm lại từng ứng viên (giao Antigravity): LightGBM trên 145.489 ứng viên của estimator_train, nhãn = ứng viên trùng với GT bị sót (chỉ dùng GT của estimator_train, điểm OOF theo group_id). AUROC ứng viên 0,68. Đưa tổng xác suất mỗi ảnh vào B5c: không thêm gì (calibration AUROC `bad` −0,002 [−0,005; +0,002], AURC +0,002 [−0,001; +0,005]). Kết quả âm, đã gỡ code ra (bản lưu nằm ngoài repo) |
| 2026-12-13 14:59 | — | Zephyrus chạy D-LLM v3 bị tràn bộ nhớ GPU 4 GB (card dài hơn khoảng 2,5 lần) nên rất chậm. Chạy lại với batch 2 × tích lũy gradient 16 (batch hiệu dụng vẫn là 32). Cả Pro và Zephyrus đạt 1,1 cặp/giây, dự kiến xong train lúc khoảng 18:40 |
| 2026-12-13 15:21 | — | Thử B7 (DINOv3 dense) cộng context (config tạm): calibration AUROC `critical_miss` +0,007 [+0,003; +0,012], nhưng trên estimator_val AURC kém hơn +0,005 [+0,001; +0,008], lại chậm hơn khoảng 4 lần và cần GPU. Không chọn |
| 2026-12-13 15:21 | — | Người dùng yêu cầu train nhanh hơn. Dừng 3 lần train D-LLM (khoảng 30 phút đã chạy) và chạy lại: 2.000 ảnh thay vì 3.000 (lần trước tăng 3.000 → 6.000 ảnh chỉ thêm +0,009 AUROC), card v3 ngắn hơn (8 box, 4 ứng viên; `state_card_v3` trong `openjev_decision.yaml`), Pro bỏ gradient checkpointing. Tốc độ: Pro 1,1 → 1,8 cặp/giây (xong lúc khoảng 16:50); Air bị thiếu RAM (dùng 13 GB swap), nên vẫn bật checkpointing, đạt 1,0 cặp/giây (khoảng 18:05); Zephyrus 1,1 cặp/giây (khoảng 17:45). Phân công: Air chạy v3 + B5c (cấu hình đích), Pro chạy v3 không có dự đoán nào (đối chứng), Zephyrus chạy v3 + B5 |

### 13/12/2026 16:53 — Tiến độ D-LLM v3
- Pro (`lora08b_v3_2k`, v3 không kèm base): train xong 313/313 bước (101 phút, 1,6 cặp/s); đang chấm estimator_val, đã xếp thêm chấm calibration ngay sau đó.
- Zephyrus (`lora08b_v3base_2k`): bước 190/313, 1,2 cặp/s. Air (`lora08b_v3ctx_2k`): bước 170/313, 1,0 cặp/s.

### 13/12/2026 17:37 — Chia việc chấm điểm cho nhiều máy
- Pro rảnh sớm nhất (không cần gradient checkpointing) → script điều phối: khi Zephyrus/Air train xong, adapter được chép sang Pro; Pro chấm `calibration` trong lúc máy gốc chấm `estimator_val`, xong thì dừng bước chấm calibration trùng ở máy gốc.
- Dự đoán B5c (`models/v7_context2`) chép sang Pro ở `models_ctx/` để dựng card v3 có base B5c. Đã kiểm: dự đoán B5 trên Pro và Zephyrus giống hệt nhau (bản logistic có head effort).
- Không khởi động lại lần train nào: Zephyrus và Air đã đi được hơn nửa, khởi động lại sẽ mất nhiều hơn được.

### 13/12/2026 18:19 — Sự cố và sắp xếp lại lịch chạy
- Đã tắt Docker Desktop và Chrome trên Air (người dùng cho phép; danh sách 7 tab lưu ở ~/Desktop/chrome_tabs_20261213_1741.txt).
- Pro: chấm với lô 32 bị kẹt gần 1 giờ (card v3 dài, tràn bộ nhớ GPU → đổi trang liên tục; 1 phút CPU trong 54 phút). Chấm lại với `--batch-size 8`.
- Zephyrus: tiến trình train chết lặng lẽ ở khoảng bước 190 (không có lỗi trong log, Windows không ngủ); chạy tiếp từ checkpoint bước 150.
- Air: tắt gradient checkpointing lúc đầu nhanh hơn (1,1 cặp/s), sau tụt còn 0,5 cặp/s vì lại thiếu RAM; để chạy nốt vì chỉ còn khoảng 30 bước.
- Thứ tự mới: chấm estimator_val cho cả 3 lần chạy trước (đủ để biết D-LLM có thêm tín hiệu không, bằng stacking), calibration sau (chỉ cho so chi phí đầu-cuối).

### 13/12/2026 18:54 — Chuẩn bị demo 20:00 (rút gọn thí nghiệm)
- Để kịp demo: dừng lần train Zephyrus (v3 + B5) và Air; checkpoint bước 250/313 của Air (v3 + B5c) đưa sang Zephyrus chấm 2.000 ảnh estimator_val. Pro chấm xong đối chứng v3 không base trên toàn bộ estimator_val (64,6 phút, 5,1 cặp/s).
- API demo: `alce serve --legacy --web --device mps` với `ALCE_PATH_MODELS=models/v7_context2` (B5c, policy 3 nhánh đã khóa). Venv train cần thêm ultralytics/fastapi/uvicorn/streamlit và `DYLD_FALLBACK_LIBRARY_PATH` trỏ tới libomp của torch (LightGBM thiếu libomp). Kết quả API khớp dự đoán offline.
- Trang demo (Antigravity làm, Claude kiểm): trang "Demo" và "Kết quả mô hình" trong dashboard Streamlit; số liệu ở `data/demo/results.json`, 8 ảnh mẫu calibration ở `data/demo/samples.json`.

### 13/12/2026 18:59 — Kết quả D-LLM v3 đối chứng + trang demo xong
- `lora08b_v3_2k` (card v3, không kèm base; 2.000 ảnh train) chấm toàn bộ 3.972 ảnh estimator_val; stacking 5 fold × 20 lặp với base B5c:
  base AUROC bad 0,837 / critical 0,887 / QWK effort 0,506; openjev riêng 0,801 / 0,852 / 0,436; base + openjev 0,836 / 0,887 / 0,504.
  Gain: AUROC bad −0,0008 [−0,0018; −0,0001], critical +0,0001 [−0,0006; +0,0007], QWK −0,0025 [−0,0105; +0,0060]. → không thêm gì so với B5c.
- Trang demo (Antigravity, gemini-4-neon-medium, 1 vòng, 3,3 phút): `dashboard/demo_page.py` mới + sửa `dashboard/app.py` (thêm trang Demo mặc định và Kết quả mô hình). Claude kiểm: ruff sạch, AppTest không lỗi, chạy thật trên Chrome với API B5c.

### 13/12/2026 19:09 — Trang "Cách tính & dẫn chứng" cho thuyết trình
- `data/demo/evidence.json`: bảng so sánh workflow trên 3.926 ảnh calibration (từ `experiments/v7_context2/calibration/policy_results.csv`, base_v1): luôn vẽ lại 189,5 s/ảnh; luôn giữ nguyên 193,9 (82,5% ảnh giữ nguyên bị lỗi, 912 ảnh sót người); luôn sửa 106,3 (−43,9%); B5c 106,4 (MANUAL 1,0%, bắt 6/10 ảnh oracle MANUAL, 0 ảnh sót người bị giữ nguyên); oracle 96,9 (ACCEPT 17,5%).
- Độ đúng của dự tính (B5c, calibration): C_sửa dự đoán TB 107,0 so với thật 106,3 (tương quan 0,82); C_vẽ 190,3 so với 189,5 (0,91); lô 100 ảnh ngẫu nhiên: sai lệch tổng thời gian sửa trung vị 2,4%, p90 5,6%.
- Trang demo đổi sang gọi API với `cost_profile=base_v1` cho khớp số đánh giá; thêm mục "Cách tính thời gian cho ảnh này" (từng số hạng × đơn giá, tổng khớp API). Antigravity làm (1 vòng, 2 phút); Claude kiểm: ruff, AppTest, Chrome.

### 13/12/2026 19:25 — Đối chiếu với "ALCE – Đề xuất hướng retake" (coach: "word đúng hướng rồi", mục 2 "được cả 2", mục 4 "ok")
- Đã làm đúng đề xuất: (a) effort E 0–1 có trọng số, keep_iou 0,7, nhóm gần nghĩa là lỗi nhẹ, quét lại khi sót quá nửa, 3 mức; (b) LightGBM học lại (B5, rồi B5c).
- Tiêu chí mục 3 (estimator_val, bộ đối chứng): AUROC tốt/tệ công thức 0,999 (giây cũ 0,859), **E do model B5c dự đoán 0,959**; ảnh tốt → 75% mức Ít, ảnh tệ → 75% mức Nhiều; Spearman E với mức làm hỏng: xóa 0,97, lệch 0,96, sai lớp khác nhóm 0,94, hỗn hợp 0,92, thêm khung thừa 0,89; car→truck 100% chỉ E 0,11; hỏng cùng tỉ lệ: tương quan E với số vật 0,01–0,10 (giây cũ 1,00); ảnh YOLO tốt: E thật 0,46, E dự đoán 0,28.
- Chưa làm theo đề xuất: (c) fine-tune LoRA VLM đọc ảnh (Qwen3-VL / Gemma 3 ~4B, 30–50k mẫu) và bảng so sánh ghép cặp Jev / VLM gốc / judge / LightGBM / kết hợp. Đã thử thay thế: openjev 4B zero-shot đọc ảnh và openjev 0,8B LoRA trên card chữ, cả hai không cải thiện. Detector yếu (YOLO chưa fine-tune) chưa chạy.
- Thêm trang "Retake: trước và sau" (`data/demo/retake.json`, Antigravity làm, Claude kiểm và sửa biểu đồ trục chữ → trục số).

### 13/12/2026 19:35 — Demo nối CVAT + kịch bản thuyết trình
- Bật lại Docker (CVAT v2.74.1 chạy trong Docker ở localhost:8080, tự lên cùng Docker).
- Trang Demo thêm "Bước 4: Giao cho người gán nhãn trên CVAT": ảnh CORRECTION/MANUAL được lưu thành lô một ảnh trong `data/uploaded_batches/` rồi gửi bằng `send_batch_to_cvat` (CORRECTION kèm khung YOLO, MANUAL ảnh trống; không gửi GT), sau đó hiện nút mở job CVAT. Kiểm thật: task 7 / job 11 có đủ 33 khung YOLO.
- Kịch bản thuyết trình: ~/Desktop/Kich_ban_demo_ALCE.md.

### 13/12/2026 19:44 — Kết quả D-LLM v3 kèm base B5c
- `lora08b_v3ctx_s250` (card v3 + dự đoán B5c, checkpoint bước 250/313), chấm 2.000 ảnh estimator_val trên Zephyrus; stacking 5 fold × 20 lặp với base B5c:
  base AUROC bad 0,832 / critical 0,876 / QWK 0,506; openjev riêng 0,824 / 0,867 / 0,496; base + openjev 0,831 / 0,875 / 0,503.
  Gain: bad −0,0012 [−0,0023; −0,0001], critical −0,0015 [−0,0032; −0,0003], QWK −0,0023 [−0,0122; +0,0095]. → không cải thiện; D-LLM chủ yếu lặp lại dự đoán của B5c.
- Lần chạy kèm base B5 (Zephyrus) bị dừng để kịp demo, không có kết quả.

- 13/12/2026 19:45 — Kịch bản demo bản Word: ~/Desktop/Kich_ban_demo_ALCE.docx (có hướng dẫn từng phần; ghi rõ số liệu là calibration/estimator_val, chưa phải final_test).

- 13/12/2026 19:52 — Thêm vào file Word mục "Trả lời coach: final_test và việc tách tập dữ liệu" (số ảnh từng tập từ manifest, chia theo chuyến quay, lý do chưa chạy final_test, câu trả lời mẫu).

- 13/12/2026 19:58 — Tách demo thành 2 phần: slide ~/Desktop/Slide_ALCE_retake.pptx (13 slide, dựng bằng python-pptx từ data/demo/*.json, biểu đồ làm hỏng dần bằng matplotlib) và web ứng dụng (trang đầu đổi tên "Phân tích ảnh + CVAT"; các trang số liệu đổi tên "Số liệu: …" để tra cứu).

- 13/12/2026 20:06 — Làm lại slide (14 slide, khối màu, mũi tên, thẻ số lớn, ít chữ; kiểm từng slide qua Keynote) và kịch bản Word đi theo từng slide (làm gì, nói gì, thời lượng), giữ mục trả lời coach về final_test và tách tập.

- 13/12/2026 20:08 — Thêm vào file Word: hướng dẫn sử dụng ứng dụng demo (khởi động, các trang, 4 bước, bảng kết quả mong đợi của 8 ảnh mẫu chạy thật qua API, xử lý sự cố) và kịch bản demo ứng dụng từng bước (ảnh 3, 7, 1).

- 13/12/2026 20:30 — Kịch bản thuyết trình chi tiết theo từng slide: mục tiêu, thao tác, lời nói đầy đủ, câu chuyển slide, câu hỏi có thể gặp và câu rút gọn. Bảng thời gian: đầy đủ khoảng 19,5 phút; bản 12 phút nói đầy đủ ở slide 3, 4, 5, 9 và demo. File ~/Desktop/Kich_ban_demo_ALCE.docx và .md; lời nói đã chép vào phần Notes của từng slide trong ~/Desktop/Slide_ALCE_retake.pptx. Phát hiện: experiments/final_test/report.json cho thấy final_test đã được chấm một lần lúc 15:21 ngày 08/12, với policy cũ (B7_dinov3_dense); con số 9.991/10.000 của bản cũ lấy từ lần chấm này. Đã sửa slide 12 thành "chưa dùng cho bản retake", sửa mục trả lời coach trong file Word và dòng hạn chế ở trang "Cách tính & dẫn chứng" cho khớp. Câu "final_test chưa được chạy" ở đầu báo cáo này không còn đúng.

- 13/12/2026 20:48 — Thêm phần công dụng của judge (người kiểm tra thứ hai cho ảnh mô hình chưa chắc; bộ lọc gửi tối đa 30% số ảnh; câu trả lời được gộp với dự đoán LightGBM; mục tiêu là bật được nhánh Giữ nguyên an toàn; Jev là API của TypeSafe AI, openjev là mô hình mở chạy trên máy nhóm). Thêm vào: dòng "Công dụng" trên slide 11; kịch bản slide 2 và 11, gồm câu hỏi "Sao judge chưa bật?"; trang Retake của web demo (khóa `judge.purpose` trong data/demo/retake.json, hiển thị trong dashboard/demo_page.py). Kiểm định dạng code đạt, tests/test_dashboard.py 15 passed. Judge vẫn chưa bật trong chuỗi xử lý.

### 13/12/2026 22:05 — Sau thuyết trình: phát triển các hướng còn thiếu (ngày 1)
- **Detector yếu** (`alce weak-detector-check`, mới; `src/alce/evaluation/weak_detector.py`): thay YOLO fine-tune bằng YOLO26s COCO chưa fine-tune (ánh xạ lớp COCO → BDD), chạy cùng pipeline B5c đã khóa trên 331 ảnh bộ đối chứng estimator_val. Ảnh tốt: E thật 0,109 → 0,457, E dự đoán 0,210 → 0,338 (+0,128 [0,103; 0,153], 77,5% ảnh tăng); mức dự đoán Ít 63% → 29,5%, Nhiều 1% → 28,5%; MANUAL 0 → 6%. Ảnh tệ: MANUAL 19% → 51%. → mô hình nhận ra detector kém, nhưng đánh giá thấp mức tăng (lệch phân phối).
- **Bộ ảnh tệ đủ ~130 ảnh mỗi tập** (`build-controlled-sets --split calibration`; lệnh mới `alce controlled-set-report`): gộp 400 tốt / 261 tệ: AUROC giây cũ 0,840, E thật 0,999, E dự đoán 0,962. Ảnh tệ: dự đoán Nhiều 77,8%, đi MANUAL 22,6% (oracle 10%). Ảnh tốt: dự đoán Ít 61,5%, đi CORRECTION 100% (oracle ACCEPT 75,8%, nhưng ACCEPT đang tắt).
- **Đính chính số đã thuyết trình:** "75% ảnh tốt → Ít" là cắt E dự đoán theo ngưỡng khóa, chưa áp luật p_critical_miss > 0,10 → tối thiểu Medium; có luật này thì 63%. AUROC giây cũ 0,859 → đo lại 0,847 (bộ lấy mẫu) / 0,851.
- **Dữ liệu cho judge VLM fine-tune** (`alce build-vlm-judge-dataset`, `src/alce/judges/vlm_judge_data.py`, `configs/vlm_judge.yaml`; Antigravity viết, Claude kiểm và sửa): prompt chỉ có ảnh + khung pre-label đánh số (tọa độ 0–1000, không có confidence, không có GT); đáp án 6 dòng: significant_error, person_missed, effort, route, nhận xét từng khung (ok / loose / class:x / spurious), vật bị sót theo lớp + vị trí. Hai dòng có/không đặt đầu để điểm lấy từ token đầu tiên. estimator_train 35.785 mẫu (11.963 pre-label thật + 2 bản làm hỏng mỗi ảnh: một từ pre-label, một từ GT; bỏ 104 mẫu > 60 khung); estimator_val 3.972 và calibration 3.926 (chỉ pre-label thật). Từ chối final_test.
- **Đo tốc độ huấn luyện LoRA (Air, M5 16 GB, MPS):** Qwen3-VL-4B ảnh 896 px: 36–88 s/bước, 18 GB (tràn RAM); ảnh 640 px: ~20 s/bước, 12,7 GB. Qwen3-VL-2B ảnh 640 px: ~3 s/bước, 7,2 GB. → 4B không khả thi trên Mac cho 35k mẫu (khoảng 8 ngày); 2B khoảng 30 giờ/lượt đủ dữ liệu.
- Máy: Pro (M5 16 GB) vào lại được qua SSH, đã có 7.898 ảnh đánh giá; Zephyrus (RTX 3050 4 GB) cài bitsandbytes để chạy model 4-bit. Ảnh estimator_train chưa có trên máy nào: notebook xuất ảnh `data/kaggle_upload/export_estimator_train_images_cpu.ipynb` (người dùng chạy bằng tài khoản Kaggle của mình).

### 13/12/2026 22:42 — Judge VLM: code huấn luyện / chấm điểm, đo 3 máy, chạy nhánh "VLM gốc"
- Code mới: `src/alce/judges/vlm_judge_model.py` (LoRA, tùy chọn QLoRA 4-bit trên CUDA; lưu adapter + optimizer theo bước, `--resume`, `--time-limit-hours`); lệnh `alce train-vlm-judge`, `alce score-vlm-judge` (từ chối final_test; ghi part theo ảnh, chạy tiếp được; `--shard`). Cấu hình model/LoRA/huấn luyện thêm vào `configs/vlm_judge.yaml` (mặc định Qwen3-VL-2B, ảnh 640 px). Test: `tests/test_vlm_judge_model.py` (6). Toàn bộ: 365 passed.
- Cách chấm: không sinh chữ; ép 4 nhánh (significant_error có/không × person_missed có/không) rồi đọc xác suất token → p_significant_error, p_person_missed, p_effort_low/medium/high là xác suất biên đúng theo model. Chỉ giữ logits ở các vị trí đáp án (`logits_to_keep`): bản đầu giữ cả từ vựng cho mọi vị trí, chiếm 14 GB và làm Air tràn swap.
- Tốc độ huấn luyện mỗi mẫu (ảnh 640 px): Air/Pro (M5 16 GB, MPS bf16) 2B ≈ 3 s, 7 GB; 4B ≈ 20 s, 13 GB. Zephyrus (RTX 3050 4 GB, QLoRA 4-bit) 2B ≈ 4 s; 4B ≈ 100 s (tràn VRAM). → 4B chỉ khả thi với GPU ≥ 16 GB (Kaggle) hoặc thử nhỏ qua đêm trên Pro.
- Cài thêm: Zephyrus bitsandbytes 0.51 + torchvision 0.21 (cu124), tắt kernel tải từ Hub (`USE_HUB_KERNELS=NO`, không có HF token thì bị 429); Pro torchvision 0.29.2; chép 7.898 ảnh đánh giá + code sang Zephyrus. Pro đặt ngủ sau 1 phút nên SSH chập chờn: job chạy trong `caffeinate -i`.
- Tắt Docker Desktop (CVAT) trên Air sau buổi demo để lấy lại 8 GB RAM; dữ liệu CVAT nằm trong volume, bật lại Docker là chạy như cũ.
- Đang chạy nhánh "VLM gốc" (Qwen3-VL-2B zero-shot, cùng prompt): Air chấm estimator_val (3.972 ảnh, ~2,6 s/ảnh), Pro chấm calibration (3.926 ảnh). Thử 4 ảnh: model gốc gần như luôn nói "không lỗi" (p ≈ 0,01–0,03).

### 13/12/2026 23:36 — Ảnh estimator_train, bắt đầu huấn luyện judge trên 3 máy
- Xuất ảnh estimator_train trên Kaggle (tài khoản kasdie, notebook `alce-openjev-export-images` version 3, CPU, 605 s): 11.963 ảnh, thiếu 0, tar 714,76 MB; kiểm tên file trong tar (chỉ `<id>.jpg`), giải nén vào `~/alce-train/images` (19.861 ảnh: estimator_train + estimator_val + calibration) trên Air, chép sang Pro và Zephyrus.
- Lệnh mới `alce vlm-judge-report` (`src/alce/evaluation/vlm_judge_report.py`): chỉ số riêng của judge (AUROC/AP cho bad và critical, Spearman effort, QWK) + stacking K-fold với B5c (dùng lại `decision_stacking`), so các run trên cùng ảnh. Thử trên 700 ảnh estimator_val đầu tiên, Qwen3-VL-2B zero-shot: AUROC bad 0,55, critical 0,78, Spearman effort 0,12; ghép với B5c không thêm gì (gain ≈ 0 hoặc âm).
- `score-vlm-judge` của một run đã train dùng đúng thiết lập lúc train (model, 4-bit, cỡ ảnh) lưu trong `run.json`.
- Lịch chạy (tự nối tiếp, chạy tiếp được):
  - Zephyrus: bản thử Qwen3-VL-2B QLoRA 4-bit, 2.000 mẫu chọn ngẫu nhiên có seed (1.875 ảnh), rồi chấm 1.000 ảnh estimator_val đầu tiên (`pilot2b_qlora_2k`).
  - Pro: xong zero-shot calibration → bản thử Qwen3-VL-4B bf16 trên đúng 2.000 mẫu đó → chấm cùng 1.000 ảnh (`pilot4b_2k`).
  - Air: xong zero-shot estimator_val → run chính Qwen3-VL-2B bf16 trên toàn bộ 35.785 mẫu (`main2b_full`, ~30 giờ).
- Commit cục bộ f615962 (chưa push).

### 14/12/2026 01:01 — Tăng tốc huấn luyện: 3 máy cùng train một model (local SGD)
- **Sửa loss:** loss có sẵn của model tính logits toàn từ vựng (151k) cho mọi vị trí. Giờ dùng đệm trái và chỉ giữ logits các vị trí đáp án (`answer_loss`; kiểm: bằng loss gốc 1,24162 = 1,24162). Trên Pro (M5, lô 1): 0,30 → **0,43 mẫu/s**, bộ nhớ đỉnh 13,7 → 7,4 GB.
- Đo thêm (Pro): lô 4 chậm hơn (0,21 mẫu/s, 15 GB); tắt gradient checkpointing tràn RAM (18 GB, swap). → chốt lô 1, giữ checkpointing.
- **Huấn luyện nhiều máy** (`train-vlm-judge --workers air:0.36,pro:0.40,zephyrus:0.24 --worker-name ...`, `merge-vlm-judge-rounds`, `~/alce-train/vlm_sync_transport.sh`): mỗi máy train phần dữ liệu của mình (chia ngẫu nhiên có seed, không trùng); cứ 20 phút ghi trọng số LoRA, Air lấy trung bình có trọng số theo số mẫu và gửi lại; moment của optimizer giữ riêng từng máy. Chuyển file qua rsync (Pro) và tar qua ssh (Zephyrus), chịu được mạng chập chờn; máy đến muộn bắt đầu từ bản trung bình mới nhất. Test: chia đủ và không trùng, trung bình theo số mẫu, vòng gộp đến khi mọi máy xong.
- Run chính `main2b_full` (Qwen3-VL-2B, 35.785 mẫu): Air 12.883 mẫu, Pro 14.314 mẫu bắt đầu 01:00; Zephyrus 8.588 mẫu nhập khi xong bản thử. Ước tính ~9–10 giờ thay vì ~30 giờ trên một máy. Bản thử 4B trên Pro dừng ở đầu (adapter chạy tiếp được), dời sau run chính.
- **Nhánh "VLM gốc" xong** (Qwen3-VL-2B zero-shot, cùng prompt): estimator_val (3.972 ảnh) AUROC bad 0,53, critical 0,77, Spearman effort 0,10; calibration (3.926) 0,53 / 0,79 / 0,11. Ghép với B5c: gain ≈ 0 (bad −0,0012 [−0,0022; −0,0007] trên estimator_val).

### 14/12/2026 02:40 — Kết quả bản thử fine-tune 2B, Zephyrus vào run chính, sửa phình bộ nhớ MPS
- **Bản thử `pilot2b_qlora_2k`** (Zephyrus, Qwen3-VL-2B QLoRA 4-bit, 2.000 mẫu, 147 phút, loss cuối 0,21), so trên cùng 1.000 ảnh đầu của estimator_val (`alce vlm-judge-report`):

  | | AUROC bad | AUROC critical | Spearman effort |
  |---|---|---|---|
  | VLM gốc (zero-shot) | 0,546 | 0,771 | 0,115 |
  | Fine-tune 2.000 mẫu | 0,621 | 0,844 | 0,070 |
  | B5c (đối chứng stacking) | 0,845 | 0,892 | 0,667 |

  Ghép với B5c (stacking 5 fold × 20 lần): critical **+0,0032 [+0,0011; +0,0056]** (dương nhỏ, khoảng không chứa 0); bad −0,0033 [−0,0075; +0,0001]; effort âm nhẹ. Bản gốc ghép vào đều âm. → mới 6% dữ liệu đã có tín hiệu riêng cho sót người; chờ run chính.
- Zephyrus vào run chính lúc 02:37 (nhập ở vòng 4 từ bản gộp vòng 3; GPU 3,96/4 GB, 100%).
- **Phình bộ nhớ MPS:** tiến trình train trên Air chiếm 19 GB (Pro đỉnh 21 GB) thay vì 7,4 GB lúc đo; Air dùng 9 GB swap và chậm còn 0,28 mẫu/s. Lý do: độ dài chuỗi đổi theo ảnh làm bộ đệm MPS phân mảnh và không bao giờ được trả lại. Sửa: `torch.mps.empty_cache()` sau mỗi bước optimizer. Thêm: lưu checkpoint ngay sau khi nạp trọng số gộp, để khởi động lại không phải train lại cả vòng. Test mới cho bộ đồng bộ (12 test judge qua). Air và Pro tự khởi động lại bằng code mới ngay sau khi gộp vòng 4 (lúc hai máy đang chờ Zephyrus, nên gần như không tốn thời gian).

### 14/12/2026 03:15 — Sau khi sửa bộ nhớ: tốc độ mới, lịch tự động đến khi có kết quả
- Air và Pro chạy lại bằng code mới từ vòng 5 (Air nạp checkpoint bước 200, Pro bước 300, đều từ bản gộp vòng 4). Air: 19 GB → 8 GB, 0,28 → 0,33 mẫu/s; Pro: đỉnh 21 GB → 9 GB, 0,40 → 0,45 mẫu/s. Zephyrus 0,23 mẫu/s. Vòng 4 là vòng đầu gộp đủ 3 máy (1.168 mẫu). Commit cục bộ 413b7bc.
- Ước tính: Pro xong phần của mình khoảng 10:30, Air khoảng 12:30, Zephyrus (chậm nhất) khoảng 13:00. Air không có quạt nên chậm hơn Pro dù cùng chip.
- Tự động sau khi train xong (`~/alce-train/job_air_after.sh`): chép adapter cuối sang Pro; Air chấm nửa đầu, Pro nửa sau của estimator_val và calibration (Mac, bf16, ~3 giờ); gom điểm về Air; chạy `vlm-judge-report` so model fine-tune với VLM gốc trên cả hai tập. Báo cáo bản thử 1.000 ảnh lưu riêng ở `experiments/vlm_judge_report_estimator_val_pilot2b_1000.json`.

### 14/12/2026 06:58 — Pro train hộ phần cuối của Air và Zephyrus
- Người dùng bật chế độ hiệu năng cho Zephyrus (GPU 1.185 → 1.830–1.930 MHz, hết hạ xung) và tắt bớt tab trên Air: Zephyrus 0,23 → 0,32 mẫu/s, Air 0,33 → ~0,40 mẫu/s.
- Code mới (commit cục bộ 863f533; 3 test mới, toàn bộ 371 passed): worker đọc file `stop_at_step` trong thư mục của nó, đến bước đó thì gửi trọng số với cờ đã xong và dừng; `train-vlm-judge --takeover air:B,zephyrus:B --worker-name pro_tail` dựng lại đúng phần mẫu mỗi máy chưa train (cùng thứ tự có seed) và train tiếp, learning rate tiếp nối đường giảm tuyến tính của các máy đó (khởi động 10 bước cho optimizer mới).
- Chuyển giao lúc 06:50 sau khi gộp vòng 14: Air chạy lại từ bước 696 (checkpoint ngay sau gộp); Zephyrus (code cũ, checkpoint mỗi 50 bước) đặt lại vị trí bằng tổng số bước đã gửi qua các vòng (379), nên không train lại mẫu nào; bộ gộp chạy lại với thêm `pro_tail`, bộ chuyển file kéo thêm file của `pro_tail`. Cả hai vào vòng 15 từ bản gộp vòng 14.
- Điểm dừng (tính theo tốc độ mới, sẽ chỉnh lại trước khi Pro bắt đầu phần đuôi): Air 1498/1611, Zephyrus 1059/1074; Pro tự chạy `pro_tail` khi gửi xong phần của mình. Ước tính train xong khoảng 12:15 (trước đó dự kiến 13:35), kết quả chấm khoảng 15:30.
- Kiểm tra sức khỏe 3 máy mỗi 20 phút (tiến trình, log có đứng không, lỗi, swap, GPU).

### 14/12/2026 12:22 — Train `main2b_full` xong, đang chấm
- Điểm dừng chốt (chỉnh lại theo tốc độ đo sau 06:58): Air 1470/1611, Zephyrus 1066/1074. Pro xong phần của mình khoảng 11:19 (bước 1790/1790); `pro_tail` bắt đầu 11:19, train 148 bước còn lại (learning rate tiếp nối từ bước 2.519), xong 12:06. Air dừng 12:01, Zephyrus 12:20. Bộ gộp chạy 30 vòng (0–29) và ghi `final_merged.safetensors` + `models/vlm_judge/main2b_full/adapter` lúc 12:21. Loss cuối khoảng 0,15–0,17 (bản thử 2.000 mẫu: 0,21).
- **Sửa 1 (11:35):** `pro_tail` nhập ở vòng 27 muộn hơn các máy khác khoảng 15 phút, nên bộ gộp gộp vòng 27 không có nó; nếu để vậy, 544 mẫu nó vừa train sẽ bị ghi đè khi nạp bản gộp. Đã tạm dừng bộ chuyển file và giữ bản gộp vòng 27 trên Pro lại, rồi gộp lại vòng 27 = trung bình theo số mẫu của bản gộp cũ (1.042 mẫu) và bài nộp của `pro_tail` (544 mẫu), đúng như khi bộ gộp đợi được nó. Bản cũ giữ ở `round_00027/merged_without_pro_tail.safetensors.bak`.
- **Sửa 2 (11:36):** khởi động lại bộ gộp với `--straggler-minutes 40` (mặc định 15). Lý do: vòng cuối Air nộp xong lúc 12:01, Zephyrus lúc 12:20; với 15 phút, bộ gộp sẽ bỏ Zephyrus ra khỏi vòng 29 rồi chờ mãi ở vòng 30 một máy đã dừng, và không bao giờ ghi bản cuối. Bộ gộp chạy lại tiếp từ vòng 28, không mất gì. Đã sửa trong code lúc 13:13 (mục dưới).
- Chấm tự động bắt đầu 12:22: Air nửa đầu, Pro nửa sau của estimator_val và calibration, rồi `vlm-judge-report` so với VLM gốc và ghép với B5c.

### 14/12/2026 13:13 — Sửa bộ gộp: vòng cuối tự chờ đủ máy, bài nộp muộn không bị mất
- `merge_rounds` chỉ bỏ máy chậm (sau `--straggler-minutes`) khi còn máy đã nộp đang chờ bản gộp. Nếu mọi bài đã đến đều là bài cuối (cờ xong), không ai bị chặn, nên vòng đó chờ đủ mọi máy đã đăng ký: vòng cuối không còn bỏ sót máy chậm nhất và treo.
- Bài nộp rơi vào vòng đã gộp (máy chậm, hoặc máy nhập muộn như `pro_tail` ở vòng 27) được tính vào lần gộp kế tiếp theo số mẫu, thay vì bị bỏ; cờ xong của nó có hiệu lực ngay, nên bộ gộp không chờ một máy đã dừng.
- Mỗi vòng ghi thêm `merged.json` (máy đã dùng, bài muộn, tổng mẫu), để khi chạy lại bộ gộp biết bài nào đã gộp và không dùng lại. Vòng cũ không có file này thì coi như đã dùng mọi bài có mặt.
- 3 test mới: vòng có mọi bài đã xong thì chờ máy còn lại; bài muộn được gộp vào vòng sau (merged.json ghi lại); chạy lại không dùng lại bài đã gộp. Toàn bộ: 371 passed (18 test judge qua trong venv có torch).

### 14/12/2026 14:59 — Kết quả judge fine-tune `main2b_full` (Qwen3-VL-2B LoRA, 35.785 mẫu estimator_train)
- Chấm xong 14:59 (Air nửa đầu 2,4 s/ảnh, Pro nửa sau 1,8 s/ảnh). Báo cáo: `experiments/vlm_judge_report_estimator_val.json`, `experiments/vlm_judge_report_calibration.json`.
- Riêng judge (điểm thô):

  | | estimator_val (3.972 ảnh) | | | calibration (3.926 ảnh) | | |
  |---|---|---|---|---|---|---|
  | | AUROC bad | AUROC critical | Spearman effort | AUROC bad | AUROC critical | Spearman effort |
  | VLM gốc | 0,528 | 0,765 | 0,104 | 0,533 | 0,788 | 0,110 |
  | Bản thử 2.000 mẫu (1.000 ảnh) | 0,621 | 0,844 | 0,070 | – | – | – |
  | **main2b_full** | **0,692** | **0,862** | **0,330** | **0,711** | **0,880** | **0,366** |
  | Stacking từ B5c (đối chứng) | 0,837 | 0,888 | 0,632 | 0,837 | 0,895 | 0,630 |

- Ghép với B5c (stacking 5 fold × 20 lần, so với stacking chỉ từ B5c; khoảng là dao động giữa các lần chia fold, chưa phải bootstrap theo ảnh):
  - estimator_val: critical **+0,0060** [+0,0053; +0,0066]; bad −0,0006 [−0,0015; −0,0002]; effort Spearman +0,0001 (≈ 0); MAE effort tốt hơn 0,0002.
  - calibration: critical **+0,0092** [+0,0089; +0,0098] (0,895 → 0,904); bad +0,0011 [+0,0005; +0,0017]; effort Spearman +0,0031; QWK mức effort +0,0125 [+0,0049; +0,0198].
  - VLM gốc ghép vào: ≈ 0 hoặc âm trên cả hai tập.
- Nhận xét: fine-tune đầy đủ cải thiện rõ so với bản thử và VLM gốc, nhưng riêng nó vẫn kém B5c. Khi ghép, phần thêm đáng kể duy nhất là **critical_miss (sót/nhầm người) +0,006 đến +0,009 AUROC**, cùng chiều trên cả hai tập; bad và effort thêm rất ít. Lần đầu một judge đọc ảnh cho tín hiệu riêng ngoài B5c ổn định trên hai tập.
- Việc tiếp theo đề xuất: bootstrap ghép cặp theo ảnh cho gain critical; xem gain có giữ khi đưa vào `p_critical_miss` của policy (chặn ACCEPT) không; chi phí chạy (≈ 2 s/ảnh trên Mac) so với gate chỉ gọi judge cho ảnh chưa chắc. Chưa đưa vào fusion / `proposed_variant` (cần trưởng nhóm duyệt).

### 14/12/2026 15:13 — Judge VLM fine-tune trên B5c: kiểm theo ảnh, qua policy, và gate
Cách làm theo đúng quy trình D-LLM ngày 13/12: các head logistic fit ngoài fold trên estimator_val, rồi áp lên calibration (dữ liệu chưa dùng để fit). Đối chứng là `base` (cùng head, chỉ trên đầu ra B5c); bản thử là `base_plus_openjev` (B5c + 4 điểm của judge). Thư mục `models/e2e_vlm_{base,base_plus_openjev,openjev}`; script `experiments/e2e_vlm.sh` và `experiments/vlm_steps.py` (kết quả ở `experiments/vlm_judge_steps_main2b_full.json`).

- **Bước 1 – bootstrap ghép cặp theo ảnh (2.000 lần), có judge so với đối chứng:**

  | | estimator_val (OOF) | calibration (giữ riêng) |
  |---|---|---|
  | AUROC critical_miss | 0,887 → 0,894, **+0,0064 [+0,0034; +0,0095]** | 0,896 → 0,905, **+0,0081 [+0,0050; +0,0115]** |
  | AUPRC critical_miss | **+0,0058 [+0,0011; +0,0106]** | **+0,0067 [+0,0020; +0,0115]** |
  | AUROC bad | −0,0007 [−0,0017; +0,0003] | +0,0011 [+0,0003; +0,0020] |
  | MAE effort | −0,0002 (≈ 0) | −0,0003 (≈ 0) |

  Gain ở sót/nhầm người là thật: khoảng không chứa 0 trên cả hai tập, kể cả trên calibration là tập judge và các head chưa thấy. bad và effort ≈ 0.
- **Bước 2 – qua policy (tune-gate / calibrate / evaluate trên calibration):** chi phí mỗi ảnh 106,37 s (đối chứng) so với 106,38 s (có judge); luôn CORRECTION là 106,28 s. Cả hai đều ACCEPT 0 ảnh, kể cả ở mức rủi ro 30%: nhánh ACCEPT bị khóa vì nhãn `bad` (82% ảnh là bad), không phải vì `p_critical_miss`. Nên **hiện tại judge không đổi chi phí**. Tác dụng thấy được ở chính chỗ chặn `p_critical_miss` ≤ 0,10 (điều kiện cần để ACCEPT): trong số ảnh qua chặn (khoảng 55%), tỉ lệ ảnh thật ra sót người giảm 5,21% → 4,46% (estimator_val, −0,0075 [−0,0119; −0,0036]) và 4,39% → 3,86% (calibration, −0,0053 [−0,0091; −0,0017]), tức khoảng 12–14% ít ảnh sót người lọt qua hơn (calibration: 96 → 83 ảnh). Đổi lại, số ảnh qua chặn ít hơn khoảng 0,9 điểm %. Lợi ích này chỉ thành tiền khi nhánh ACCEPT được mở (định nghĩa bad hoặc mức rủi ro, cần trưởng nhóm quyết).
- **Bước 3 – gate (chỉ gọi judge cho ảnh có `p_critical_miss` của B5c gần 0,10 nhất), tỉ lệ gọi chọn trên estimator_val:** gọi 30% ảnh giữ gần đủ tác dụng ở chỗ chặn: estimator_val −0,0076 [−0,0120; −0,0037] (gọi cho mọi ảnh: −0,0075), calibration −0,0049 [−0,0086; −0,0014] (mọi ảnh: −0,0053). Với AUROC toàn cục thì gate 30% chỉ giữ khoảng 40% phần tăng (calibration +0,0034 so với +0,0081), vì phần tăng trải đều trên các ảnh. Chi phí judge: 2,1 s/ảnh trên Mac M5; gate 30% còn khoảng 0,6 s/ảnh trung bình.
- **Kết luận:** judge VLM fine-tune là thành phần đầu tiên đọc ảnh mà cho tín hiệu riêng ngoài B5c, kiểm bằng bootstrap theo ảnh trên tập giữ riêng. Tác dụng khớp đúng vai trò của nó trong policy (chặn ACCEPT khi có thể sót người), và gate 30% giữ được tác dụng đó với khoảng 1/3 chi phí. Nhưng chừng nào nhánh ACCEPT còn đóng vì `bad`, nó không đổi quyết định hay chi phí. Đề xuất lên trưởng nhóm: (1) có mở nhánh ACCEPT không (vd. ACCEPT theo effort Low + chặn critical), khi đó judge đáng thêm vào qua gate; (2) chưa đổi `proposed_variant` hay fusion.

### 14/12/2026 15:20 — Push lên sandbox
- Người dùng đồng ý. Push 8 commit (`f615962` đến `6f3f258`) lên nhánh `sandbox` (ruff sạch, 371 test qua; không có data/models/experiments).

### 14/12/2026 16:41 — Demo web React 3 nhánh, gói model ngoài Git, README mới
Người dùng muốn đưa lên git để cả nhóm xem và dùng được model, với demo chỉn chu như repo của bạn cùng nhóm (`origin/dev`, bản V5). Quyết định của người dùng: push lên `sandbox`; model để ngoài git như bạn kia (gói riêng); làm giao diện web React riêng. Chia việc: Claude làm backend, gói model, README và kiểm tra; Antigravity (`gemini-4-neon-high`, 2 vòng) dựng lại `frontend/`.
- **Gói model** (`alce export-model-package`, `alce check-model-package`, `src/alce/service/model_package.py`, `docs/MODEL_PACKAGE.md`): zip 104 MB gồm YOLO26s, estimator B5c, policy đã khóa và adapter judge `main2b_full`, kèm SHA-256 từng file. Đã kiểm: giải nén vào thư mục trống, kiểm khớp, chạy `alce serve` chỉ bằng gói này cho cùng kết quả với thư mục model gốc. B5c không dùng DINOv3, nên không cần token Hugging Face. Gói nằm ở `outputs/` (không vào git), người dùng tự gửi cho nhóm.
- **Backend web:** `GET /web/demo/policy` (ngưỡng của policy đã khóa; `accept_enabled` = false khi lần kiểm calibration tắt ACCEPT) và `GET /web/demo/samples` (8 ảnh mẫu trong `configs/demo_samples.yaml`, tìm trong thư mục ảnh BDD đã cấu hình; máy không có ảnh thì danh sách rỗng). Mô tả của `serve --legacy` sửa thành "policy 3 nhánh dùng cho demo web". 4 test mới (375 passed).
- **Frontend** (thay bản V3 hai nhánh, xóa 21 file cũ): Phân tích ảnh (khung YOLO, quyết định và lý do không giữ nguyên theo ngưỡng đã khóa, ba thanh đo p_bad / p_critical_miss / E, chi phí mô phỏng kèm khoảng 90%, số thao tác, gửi CVAT khi được cấu hình), Kết quả (B5 → B5c, so sánh cách làm, judge VLM), Cách hoạt động (quy trình, công thức, kiểm chứng E). Chế độ `?redact=1` che ảnh BDD khi chụp màn hình. Số liệu nghiên cứu đóng gói trong `frontend/src/data/` (thêm `judge.json`; cập nhật mục judge của `retake.json` theo kết quả ngày 14/12). Kiểm tra: `npm run build` qua; chạy với backend thật bằng Chrome headless (8 ảnh mẫu, phân tích, 3 trang, 404, khi tắt backend), không có lỗi console; bảng không bị cắt ở 1440 px và 1024 px.
- **README** viết lại (giới thiệu, kết quả chính, chạy cục bộ, ảnh giao diện đã che nền ở `docs/assets/`, judge VLM, tái lập từ đầu). Node.js 22.24.0 cài vào `~/alce-train/node` (tải từ nodejs.org, đã kiểm SHA-256, người dùng đồng ý).

### 14/12/2026 16:51 — Push demo web lên sandbox
- Người dùng đồng ý. Push 4 commit (`1c8c309` đến `9be2d8e`) lên nhánh `sandbox`. Gói model `outputs/alce-model-package-B5c_context.zip` (SHA-256 `d1aa2a54…dbc0`) không vào git; người dùng tự gửi cho nhóm.

### 14/12/2026 17:33 — B5c thành biến thể chính, slide thuyết trình
- **Quyết định của người dùng:** lấy B5c làm biến thể chính nếu là bản tốt nhất. Đã kiểm: trên calibration B5c hơn B5 (AUROC critical 0,861 → 0,896, AUROC bad 0,829 → 0,837, khoảng bootstrap không chứa 0); hai bản thử sau (rescorer `v8`, dense context `v9`) chỉ ngang B5c trong sai số (AUROC critical OOF 0,890 / 0,892 so với 0,889), bản dense cần GPU. Đổi `proposed_variant: B5c_context` trong `configs/estimator.yaml`, cập nhật CLAUDE.md. ruff sạch, 375 test qua.
- **Ý kiến của Claude, người dùng hỏi:** (1) giữ ACCEPT đóng: trên calibration nới giới hạn rủi ro tới 30% vẫn 0 ảnh qua kiểm định; mở khi chưa chắc làm tăng chi phí vì λ = 2. (2) Không đưa judge (gate 30%) vào hệ thống chính: chi phí không đổi khi ACCEPT đóng, và judge không được chạy trên final_test nên không thể nằm trong protocol khóa; giữ làm module nghiên cứu.
- **Jev:** người hướng dẫn gợi ý dùng openjev thay Jev; mục benchmark judge của Definition of Done tính bằng openjev 4B, D-LLM 0,8B và judge Qwen3-VL-2B.
- **Slide thuyết trình (22 slide, tiếng Việt):** artifact riêng tư trên claude.ai. Nội dung: bài toán, kiến trúc, dữ liệu, YOLO26s, ghép Hungarian, 3 ảnh mẫu calibration vẽ bằng hàm ghép của dự án, bộ mô phỏng chi phí, chỉ số E, bad/critical_miss, 132 đặc trưng, 13 head LightGBM, độ quan trọng đặc trưng (gain), policy, kết quả B5 → B5c, chi phí, vì sao ACCEPT đóng, nghiên cứu judge, sản phẩm, giới hạn. Số liệu lấy từ configs, `experiments/v7_context2/calibration`, `models/v7_context2` và báo cáo judge.
- **Chờ người dùng:** đồng ý chạy final_test một lần; đồng ý tải image CVAT (Docker chưa chạy) để thử CVAT thật; push.

### 14/12/2026 17:45 — final_test (một lần, người dùng đồng ý)
- Lệnh: `ALCE_PATH_MODELS=models/v7_context2 ALCE_PATH_EXPERIMENTS=experiments/v7_context2 alce evaluate --split final_test` (protocol đã khóa ngày 13/12: B5c, `locked_policy.json`, ACCEPT tắt theo kiểm calibration). Kết quả ở `experiments/v7_context2/final_test/` (không vào git); bản chạy cũ ngày 08/12 (protocol trước retake) giữ nguyên ở `experiments/final_test/`. Retake không dùng final_test để chọn gì: mọi ngưỡng chọn trên estimator_val, kiểm trên calibration.
- **Chi phí mô phỏng (10.000 ảnh, giây/ảnh):** luôn vẽ lại 190,5; luôn giữ nguyên 194,7; luôn sửa 106,9; B5c 107,0 (tiết kiệm 43,8% so với vẽ lại); lý tưởng 97,3. B5c: 0 ACCEPT, 99,27% CORRECTION, 0,73% MANUAL (73 ảnh, 11 trong 21 ảnh thật sự nên vẽ lại; 62 ảnh lẽ ra chỉ cần sửa). 0 ảnh có lỗi bị giữ nguyên.
- **B5 → B5c (bootstrap ghép cặp 1.000 lần, script đối chiếu trước trên calibration):** AUROC critical 0,848 → 0,889 (+0,041 [+0,035; +0,048]); AUPRC critical 0,692 → 0,756 (+0,064 [+0,053; +0,074]); AUROC bad 0,837 → 0,843 (+0,006 [+0,003; +0,010]); QWK mức công sửa 0,480 → 0,503; recall Low 0,465 → 0,543; MAE E 0,096 → 0,093. Cả sáu khoảng không chứa 0. File `b5_vs_b5c_final_test.json`.
- **Nhận xét:** số trên final_test khớp calibration (AUROC critical 0,896 / 0,889, bad 0,837 / 0,843), không có dấu hiệu khớp quá mức. Kết luận giữ nguyên: B5c ước lượng tốt hơn B5 rõ rệt, nhưng khi ACCEPT đóng thì chi phí ngang "luôn sửa".

### 14/12/2026 18:03 — Slide sang số final_test, bản web công khai (chưa đưa lên mạng)
- **Slide** (artifact, người dùng đã để công khai): các trang kết quả chất lượng, kết quả chi phí, ACCEPT, giới hạn và trang kết thúc đổi sang số final_test. Lưu ý: trang 7 có 3 ảnh BDD thật; deck đang công khai nên nên thay bằng ảnh che hoặc bỏ (giấy phép BDD100K phi thương mại).
- **Chế độ demo công khai** `alce serve --public-demo --frontend-directory <dist>`: không lưu ảnh tải lên, không có ảnh mẫu BDD, không gọi CVAT/Jev phía máy chủ, tắt /docs, mỗi lần xử lý một ảnh (khóa engine). Bọc `StripApiPrefix` để `/api/*` → `/*`; trả bản build React với fallback SPA (chặn đi ra ngoài thư mục).
- **Gói CVAT cho máy người xem** (`POST /web/cvat/package`, `src/alce/annotation/local_cvat_package.py`): zip gồm ảnh, `annotations.xml` (CVAT for images 1.1), `labels.json`, `cvat_import.py` (dùng cvat-sdk tạo task và đưa khung YOLO vào CVAT local, hỏi mật khẩu bằng getpass), `alce_result.json` (chỉ kết quả dự đoán), `HUONG_DAN.md`. Trình duyệt không đẩy thẳng vào CVAT localhost của người xem được (CORS / mạng riêng) nên dùng gói + một lệnh.
- **Frontend** (Antigravity gemini-4-neon-high làm, Claude duyệt): thanh thông báo nghiên cứu/phi thương mại + link mã nguồn (AGPL), thẻ "Mở trong CVAT trên máy bạn", tắt ảnh mẫu ở chế độ công khai. Số liệu trang Kết quả đổi sang final_test (judge vẫn dùng calibration vì judge không chạy trên final_test).
- **File triển khai** `deploy/public-demo/` (Dockerfile cho Hugging Face Space cổng 7860, thẻ Space, ghi chú giấy phép, `build_context.sh` ghép code + bản build + model detector/estimator/policy từ gói model, 35 MB). Docker chưa build trên máy (daemon không chạy); chưa đưa lên mạng — cần người dùng có tài khoản host.
- **Kiểm tra:** ruff sạch; `pytest -m "not slow"` 382 passed, 6 skipped; `npm run build` qua; chạy thử máy chủ công khai trên 127.0.0.1:7860 từ thư mục build: health, policy, dự đoán (giống engine), tải zip CVAT, trang Kết quả (final_test, 11/21) đều đúng, Chrome headless không có lỗi console. Đã tắt máy chủ thử.

### 14/12/2026 18:59 — So sánh với V5 (HieuGit05) và lấy phần duyệt nhanh từ nhánh sandbox
- **So sánh** (chỉ đọc code và tài liệu; không chạy được code của nhánh khác): V5 có tiết kiệm thật trên final_test khi so ở cùng chất lượng (mục tiêu 10%: −11% so với cách làm cố định, −52% so với vẽ lại). Nhưng V5 bỏ thiết kế mentor duyệt (LLM/judge, ACCEPT), dùng lại final_test hai lần, và trượt 5/8 tiêu chí chính khi cố ý làm hỏng nhãn. Bản retake có ước lượng tốt hơn và đúng thiết kế, nhưng router chưa tiết kiệm (B5c 107,0 so với luôn sửa 106,9 s/ảnh trên final_test). Người dùng: nhóm sẽ chọn bản tốt hơn và đưa lên web demo sẵn có của HieuGit05; không làm web online riêng nữa.
- **Lấy từ nhánh sandbox `claude/upbeat-knuth-sa42q1`** (người dùng đồng ý, nhánh làm việc `retake-quick-review`, 20 commit cherry-pick): ACCEPT = duyệt nhanh (3 s + 0,5 s/khung, bắt 30% lỗi, là giả định), `bad_definition: severe_or_critical`, giới hạn lọt lỗi theo lô 2%, lưới `p_bad` rộng, hàng đợi ưu tiên kiểm tra, bảng nhóm ảnh khó, ước lượng công của lô, kế hoạch pilot đo giờ, cảnh báo sót người 0,3, B8/B9/B12/B13 và API chạy thêm hai lần YOLO cho B13, MAE thời gian sửa so với baseline. Không lấy: web demo và file triển khai của nhánh đó. Xung đột (pipeline, README, CLAUDE.md, estimator.yaml) giải quyết giữ cả hai phía hoặc giữ phía retake.
- **Chạy lại trên máy** (thư mục riêng `data_qr/`, `models/v10_quick_review/`, `experiments/v10_quick_review/`; model B5c đang dùng ở `v7_context2` không đổi): target mới (bad 54,3%, oracle duyệt nhanh 45,7%), train B5 / B5c / B12 / B13, YOLO 1280 px và ảnh lật chạy trên MPS cho cả 4 tập (khoảng 30 ảnh/s; final_test chỉ tính đặc trưng, không chấm). Mỗi cấu hình: tune-gate trên estimator_val, calibrate và evaluate trên calibration.

  | Cấu hình (calibration, 3.926 ảnh) | s/ảnh | Tiết kiệm so với luôn sửa [95%] | Duyệt nhanh | Lọt lỗi nặng / lô (cận trên) | Thao tác sửa bị để lại / lô | Ảnh duyệt nhanh có E thật > Low |
  |---|---|---|---|---|---|---|
  | Luôn sửa (= bản retake hiện tại, ACCEPT tắt) | 106,28 | 0 | 0 | 0 | 0 | – |
  | B5, bỏ luật E Low | 101,33 | 4,7% [4,0; 5,3] | 12,7% | 1,3% (1,5%) | 6,2% | 54% |
  | **B5c, giữ luật E Low (đề xuất)** | 102,10 | **3,9% [3,3; 4,6]** | 12,8% | 1,4% (1,7%) | 5,7% | 43% |
  | B5c, bỏ luật E Low | 100,19 | 5,7% [5,0; 6,5] | 14,7% | 1,4% (1,7%) | 7,7% | 56% |
  | B12, bỏ luật E Low | 99,75 | 6,1% [5,4; 7,0] | 15,4% | 1,4% (1,7%) | 8,3% | 58% |
  | B13, bỏ luật E Low | 100,36 | 5,6% [4,8; 6,4] | 14,4% | 1,4% (1,7%) | 7,7% | 57% |
  | B13, giữ luật E Low | 101,34 | 4,6% [4,0; 5,4] | 14,5% | 1,6% (1,9%) | 6,8% | 43% |
  | Oracle | 70,38 | 33,8% | 46% | 0 | – | – |

- **Ghép cặp theo ảnh** (bootstrap theo nhóm, 2.000 lần): B13 − B5c +0,16 s/ảnh [−0,38; +0,71]; B12 − B5c −0,45 [−1,02; +0,14]; B5c − B5 −1,14 [−1,80; −0,53]; bỏ luật E Low so với giữ (B5c) −1,91 [−2,67; −1,13]. `compare-variants` (OOF estimator_train): B13 tốt hơn B5c ở cả 5 chỉ số (AUROC critical 0,898 → 0,912, bad 0,816 → 0,826, khoảng không chứa 0), khớp số của nhánh sandbox.
- **Nhận xét:**
  1. Duyệt nhanh + giới hạn lô 2% là phần đầu tiên làm router tiết kiệm thật (3,9–5,7%, khoảng không chứa 0). Nhưng tiết kiệm được là nhờ để lại lỗi nhẹ: 95% ảnh duyệt nhanh còn lỗi nhẹ, mà mô hình chi phí tính lỗi nhẹ là 0 giây. So ở cùng chất lượng (cách V5 làm) thì chưa chắc còn lời. Tham số duyệt nhanh là giả định, chờ pilot.
  2. Con số 6,9% của B13 trong báo cáo sandbox không tái lập được trên máy: ước lượng tốt hơn nhưng chi phí ngang B5c. Giữ B5c đề xuất; B12/B13 là dòng ablation (cần thêm hai lần YOLO).
  3. Luật E Low: bỏ đi lời thêm 1,9 s/ảnh, đổi lại để lại nhiều lỗi nhẹ hơn (5,7% → 7,7% thao tác). Mặc định giữ luật (`effort_maximum: 0,2`); chờ người dùng / trưởng nhóm chốt.
- **Chưa làm:** chạy final_test cho cấu hình mới (final_test đã chấm một lần hôm nay với protocol B5c cũ; chấm thêm là dùng lại holdout, cần người dùng đồng ý và ghi rõ). Phần V5 chưa lấy: tìm vùng nghi sót (B2, cần đặc trưng DINOv3 dày và GPU) và đánh giá ở cùng mức chất lượng.

### 14/12/2026 19:15 — Chốt giữ luật E Low, judge trên bản mới, gói model và tài liệu tích hợp
- **Người dùng chốt:** giữ luật E Low; không chạy final_test cho protocol duyệt nhanh; gộp `retake-quick-review` vào `retake` và push để nhóm ghép vào web demo sẵn có của HieuGit05.
- **Judge VLM `main2b_full`** (người dùng hỏi có còn dùng judge không): ghép vào B5c mới theo đúng cách D-LLM (head ngoài fold trên estimator_val, chấm trên calibration), dùng điểm judge đã chấm, không chạy lại GPU. Chi phí 102,29 → 102,15 s/ảnh, chênh −0,14 [−0,40; +0,12]; ảnh sót người được duyệt nhanh 15 → 13, chênh −0,05 điểm % [−0,15; +0,05]; AUROC critical 0,897 → 0,905. Cả hai khoảng chứa 0, nên judge vẫn là module nghiên cứu như kế hoạch trước. Adapter vẫn có trong gói model.
- **Gói model mới** `outputs/alce-model-package-B5c_context-quick-review.zip` (104 MB, 8 file: YOLO26s, B5c train lại, policy duyệt nhanh đã khóa, adapter judge). Đã kiểm: giải nén vào thư mục trống, SHA-256 khớp; API dựng từ gói cho quyết định trùng offline 20/20 ảnh calibration (10 duyệt nhanh, 10 nhánh khác). Gói cũ `alce-model-package-B5c_context.zip` giữ nguyên cho bản ACCEPT tắt.
- **Tài liệu và web:** README (số duyệt nhanh trên calibration, judge), `docs/MODEL_PACKAGE.md`, `docs/INTEGRATION.md` mới (chạy backend, endpoint, trường trả về, ghép nhãn với web V5: ACCEPT = Duyệt nhanh, CORRECTION = Chỉnh sửa, MANUAL = Gán từ đầu). Frontend: nhãn "Giữ nguyên" đổi thành "Duyệt nhanh"; bảng so sánh cách làm và mục ACCEPT ở trang Kết quả đổi sang số calibration của protocol mới; `npm run build` qua.
