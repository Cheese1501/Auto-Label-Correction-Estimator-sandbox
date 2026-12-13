# Báo cáo tiến độ - cheese (13/12/2026, nhánh `sandbox-cheese`)

Người thực hiện: cheese, làm cùng Claude Code. File này chỉ ghi phần việc trên nhánh
`sandbox-cheese`; phần của kasdie (Khải) nằm ở [Báo cáo tiến độ - kasdie.md](Báo%20cáo%20tiến%20độ%20-%20kasdie.md).
Mọi số liệu dưới đây là số đo thật trên Kaggle (tài khoản `schemecheese`), trên `estimator_train`,
`estimator_val` và `calibration`. **`final_test` chưa được chạy.**

## 1. Tóm tắt

- **Đặc trưng "ý kiến thứ hai" (YOLO chạy lại ở 1280 px, biến thể B8) là đặc trưng đầu tiên của
  retake vượt được B5.** So cặp trên dự đoán out-of-fold của 11.963 ảnh, cả bốn chỉ số chính đều tốt
  hơn với khoảng tin cậy 95% không chứa 0. Rõ nhất ở việc phát hiện ảnh sót người đi bộ
  (AUROC 0,853 → 0,891). Trước đó DINOv3, openjev và D-LLM đều không thêm được gì.
- **ACCEPT tự động vẫn chưa bật được.** B8 làm 50 ảnh an toàn nhất sạch hơn (tỉ lệ ảnh xấu 20% → 10%,
  cận Clopper-Pearson 32% → 20%), nhưng còn xa mức 5%. Ở mọi mức rủi ro 1–10%, không có ngưỡng
  nào cho ACCEPT được ảnh nào.
- **Vì vậy chi phí định tuyến của B5 và B8 vẫn ngang "luôn CORRECTION"** (112,7–112,8 so với 112,7
  giây/ảnh trên `calibration`; oracle 102,8). Toàn bộ khoảng tiết kiệm 8,8% của oracle nằm ở ACCEPT.
- **E dự đoán không bị thiên theo độ đông như công thức cũ:** trên ảnh tốt, tương quan với số vật
  là 0,23–0,29, so với 0,84–0,85 của số giây cũ mà model dự đoán.
- Chi phí định tuyến đã chuyển sang bảng giây `literature_v2`, cùng thang với E.

## 2. Đã làm gì (theo commit trên `sandbox-cheese`)

| Commit | Nội dung |
|---|---|
| `e1efa4b` | `default_profile: literature_v2` (bảng giây của E). Lệnh dừng nếu target hoặc model làm bằng bảng khác. `retake-report` thêm `predicted_scores`: AUROC tốt/tệ và độ đông tính trên **giá trị model dự đoán** (bản cũ chỉ kiểm công thức, vì hai vế đều lấy từ GT) |
| `357af42` | Lệnh `predict-second-opinion` (cùng `best.pt`, 1280 px) và `extract-second-opinion-features`; nhóm đặc trưng `second_opinion`; biến thể `B8_second_opinion`; lệnh `compare-variants` (bootstrap theo nhóm session trên OOF, luật quyết định đặt trước); notebook Kaggle `second_opinion.ipynb` |
| `df51c46` | Notebook Kaggle `tune_calibrate.ipynb`: tune-gate, calibrate, evaluate trên `calibration`, retake-report cho B5 và B8, mỗi biến thể một thư mục model riêng |

Hai commit đầu từng được đẩy lên `sandbox` rồi được hoàn tác ở đó (`a850414`) để không chặn model v4/v5
của Khải (làm bằng bảng `base_v1`). **Khi gộp `sandbox-cheese` vào `sandbox`, phải revert `a850414`**,
nếu không git coi hai commit kia là đã bị xóa.

## 3. Chạy trên Kaggle

| Notebook (`schemecheese/...`) | Version | Phần cứng | Thời gian thật | Ghi chú |
|---|---|---|---|---|
| `alce-build-targets` | 2 | CPU | 4 phút | Target schema 3.2, bảng `literature_v2` |
| `alce-second-opinion` | 1 | GPU T4 x2 | 14 phút (YOLO 1280 px: 10,8 phút) | Ước tính trước 30–60 phút |
| `alce-train-estimator` | 3 | CPU | 8 phút | B5 và B8, kèm `compare-variants` |
| `alce-tune-calibrate` | 1 | CPU | 5 phút | B5 và B8, không chạy `final_test` |

Input dùng lại từ `ngtrungh2005`: `detector-finetune` (`best.pt`) và `alce-predict-and-features`
(pre-label 640 px, đặc trưng). GPU đã dùng khoảng 15 phút.

## 4. Kết quả

### 4.1. Target với bảng giây `literature_v2`

29.861 ảnh. Mức effort không đổi (E vốn đã dùng `literature_v2`): Low 22–23%, Medium 64%,
High 13–14% ở cả bốn tập. `bad` (định nghĩa `severe_or_effort`) 82,4%. Oracle: ACCEPT 5.263,
CORRECTION 24.483, MANUAL **115** (với `base_v1` là 42): MANUAL vẫn hiếm vì mỗi vật bị sót tốn công vẽ
như nhau ở cả hai cách nên triệt tiêu khi so.

### 4.2. Ý kiến thứ hai 1280 px

Trung bình mỗi ảnh có **2,4 khung** mà bản 1280 px thấy (độ tin ≥ 0,25) nhưng pre-label 640 px không
có; 1,3–1,9% ảnh có một người đi bộ/người lái xe như vậy với độ tin ≥ 0,5. Bốn tập đồng đều.

### 4.3. B8 so với B5 (`compare-variants`, OOF `estimator_train`, 11.963 ảnh, 8.827 nhóm)

| Chỉ số chính | B5 | B8 | Chênh lệch | Khoảng tin cậy 95% |
|---|---|---|---|---|
| AUROC `critical_miss` | 0,853 | **0,891** | +0,038 | [+0,033; +0,043] |
| Spearman số vật bị sót | 0,650 | **0,682** | +0,032 | [+0,028; +0,037] |
| Spearman E | 0,613 | **0,647** | +0,034 | [+0,028; +0,040] |
| AUROC `bad` | 0,829 | **0,841** | +0,011 | [+0,008; +0,015] |
| MAE của E (phụ) | 0,098 | **0,094** | −0,004 | [−0,004; −0,003] |

Kết luận theo luật đặt trước: **giữ B8** (`keep candidate`). Trên `estimator_val` cùng xu hướng: QWK
mức effort 0,474 → 0,504, recall High 0,652 → 0,664, AUROC `critical_miss` 0,843 → 0,882.

Nhóm ảnh an toàn nhất (OOF, thấp nhất theo `p_bad`):

| | B5: tỉ lệ xấu / cận CP | B8: tỉ lệ xấu / cận CP |
|---|---|---|
| 50 ảnh | 20% / 32% | **10% / 20%** |
| 100 ảnh | 22% / 30% | 15% / 22% |
| 200 ảnh | 20,5% / 26% | 19% / 24% |

### 4.4. Tune-gate + calibrate + kiểm trên `calibration` (3.926 ảnh)

| | B5 | B8 |
|---|---|---|
| Chi phí policy (giây/ảnh) | 112,74 | 112,80 |
| Luôn CORRECTION | 112,68 | 112,68 |
| Oracle | 102,80 | 102,80 |
| ACCEPT giữ lại sau `calibrate` | không (0 ảnh) | không (0 ảnh) |
| Ngưỡng mức effort đã khóa (Low / Medium) | 0,26 / 0,41 | 0,24 / 0,44 |
| AURC (thấp là tốt) | 0,644 | **0,636** |
| QWK mức effort (ngưỡng đã khóa) | 0,450 | **0,490** |
| AUROC tốt/tệ của **E dự đoán** | 0,973 | **0,977** |

- Phép kiểm này hơi lạc quan vì `calibration` đã dùng để hiệu chuẩn khoảng và cận ACCEPT. Số cuối
  cùng chỉ lấy từ `final_test`, chạy một lần.
- Luật τ_manual (E ≥ 0,7 → MANUAL): chuyển 23–41 ảnh mỗi tập, 78–91% trong đó đúng là ảnh High; tốn
  thêm 200–475 giây trên cả tập (khoảng 0,05–0,12 giây/ảnh). Đây là cái giá của một luật quy trình,
  không phải lỗi.
- Khoảng tin cậy 90% của E, hiệu chuẩn theo nhóm sáng/tối × đông/thưa: độ phủ 0,89–0,91 ở mọi nhóm
  trên `estimator_val` (tập không dùng để hiệu chuẩn) cho cả B5 và B8; nếu hiệu chuẩn chung thì nhóm
  tối/thưa chỉ còn 0,79–0,83.

### 4.5. E dự đoán và độ đông (`retake-report`, `predicted_scores`)

Trên ảnh tốt (F1 ≥ 0,9; 292 ảnh ở `estimator_val`, 299 ở `calibration`), Spearman với số vật GT:

| Điểm do model dự đoán | `estimator_val` | `calibration` |
|---|---|---|
| E dự đoán (B5 / B8) | 0,27 / 0,23 | 0,29 / 0,29 |
| Số giây sửa kiểu cũ | 0,84 | 0,85 |
| Tỉ lệ giây sửa / giây vẽ kiểu cũ | −0,24 / −0,21 | −0,21 / −0,15 |

E dự đoán ít phụ thuộc độ đông hơn hẳn số giây cũ (khoảng tin cậy không chồng lên nhau). Mức 0,2–0,3
còn lại khớp với phát hiện của Khải: ảnh đông thật sự có nhiều lỗi hơn. Tỉ lệ kiểu cũ tách tốt/tệ
tốt (AUROC 0,98) nhưng tương quan **âm** với số vật, tức coi ảnh đông là dễ hơn.

## 5. Hạn chế

- Khoảng tin cậy của `compare-variants` chỉ tính sai số do chọn mẫu ảnh, chưa tính dao động khi huấn
  luyện lại model. Chênh lệch lớn so với khoảng và lặp lại trên `estimator_val`, nên kết luận khá chắc.
- B8 cần thêm một lượt YOLO 1280 px mỗi ảnh (GPU). API/web chưa có bước này; `build_feature_frame`
  đã nhận tham số `second_opinion_predictions` để nối vào khi nhóm quyết dùng B8.
- Chưa so B8 với B6/B7 trên cùng lần chạy; theo ablation của Khải, B6/B7 không hơn B5.

## 6. Việc cần nhóm quyết

1. **Đổi `proposed_variant` sang B8?** Lợi: mọi chỉ số xếp hạng tốt hơn có ý nghĩa. Giá: một lượt GPU
   1280 px mỗi ảnh (khoảng 22 ms/ảnh trên T4 x2 khi chạy lô), và phải nối bước này vào API.
2. **Hướng cho ACCEPT** (vẫn là vấn đề lớn nhất): báo cáo đường risk–coverage và nói rõ chưa đạt
   5%, nới mức rủi ro, hoặc tìm thêm tín hiệu (TTA lật/phóng to, detector thứ hai, ACCEPT theo từng
   nhóm lớp).
3. **Gộp `sandbox-cheese` vào `sandbox`:** Khải chạy lại `build-targets` + `train-estimator` với bảng
   `literature_v2` (lệnh sẽ báo nếu còn dùng target/model cũ), và revert `a850414` khi gộp.

## 7. Cách chạy lại

Trên Kaggle (theo thứ tự, mỗi bước Save Version):
`alce-build-targets` → `alce-second-opinion` (GPU) → `alce-train-estimator`
(`VARIANTS = "B5_operation,B8_second_opinion"`) → `alce-tune-calibrate`. Hướng dẫn chi tiết:
[kaggle/README_second_opinion.md](../kaggle/README_second_opinion.md).

Trên máy có dữ liệu:

```bash
alce build-targets
alce predict-second-opinion --device 0 ; alce extract-second-opinion-features
alce train-estimator --variants B5_operation,B8_second_opinion
alce compare-variants --candidate B8_second_opinion --baseline B5_operation
alce tune-gate --variant B8_second_opinion ; alce calibrate
alce retake-report --variant B8_second_opinion --split calibration
```

## Bổ sung 13/12: TTA lật ảnh (B9 = B8 + `flip_opinion`)

Kaggle `alce-train-estimator` version 5 (12 phút, CPU), `alce-flip-opinion` (GPU T4 x2). So B9 với B8 trên OOF `estimator_train` (11.963 ảnh, 8.827 nhóm, bootstrap theo nhóm):

| Chỉ số chính | B8 | B9 | Chênh lệch | Khoảng 95% | Kết luận |
|---|---|---|---|---|---|
| AUROC `critical_miss` | 0,891 | 0,899 | +0,008 | [+0,005; +0,011] | tốt hơn |
| Spearman số vật sót | 0,682 | 0,684 | +0,001 | [−0,000; +0,003] | không khác |
| AUROC `bad` | 0,841 | 0,842 | +0,001 | [−0,001; +0,003] | không khác |
| Spearman E | 0,647 | 0,650 | +0,002 | [−0,001; +0,006] | không khác |

- Theo luật đặt trước, kết luận là giữ B9, nhưng mức lợi nhỏ và chỉ ở việc nhận ra ảnh sót người.
- **Không giúp ACCEPT:** nhóm 50 / 100 / 200 ảnh an toàn nhất có tỉ lệ ảnh xấu 12% / 15% / 21% (B8: 10% / 15% / 19%); cận Clopper-Pearson vẫn trên 22%.
- Nhóm đã chọn V5-QC làm bài nộp, nên B8/B9 chỉ là hướng tiếp theo (xem `reports/Ghép thành phần vào V5 QC.md`).
