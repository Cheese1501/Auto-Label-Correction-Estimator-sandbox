# Giải thích dự án ALCE V5 (bản nộp) cho phần thuyết trình

Đọc từ nhánh `dev` của repo nhóm `HieuGit05/Auto-Label-Correction-Estimator` (commit `74935be`, 13/12/2026). Số liệu lấy từ `docs/V5_REVIEW_FINDINGS.md`, `docs/PLAN_V5.md`, `docs/V5_RESEARCH_FREEZE.md` và `configs/v5/*.yaml`.

## 1. Dự án làm gì, nói trong một câu

Máy (YOLO) gán nhãn trước cho ảnh xe tự lái; ALCE **đoán nhãn máy sai ở đâu** rồi **chọn cách kiểm cho từng ảnh** (Duyệt nhanh / Chỉnh sửa / Gán từ đầu) sao cho tổng thời gian ít nhất mà **cả lô ảnh còn không quá 5% lỗi**.

## 2. Pipeline từng bước

| Bước | Làm gì | Ghi chú dễ hiểu |
|---|---|---|
| 1. Dữ liệu | BDD100K, 29.861 ảnh, 10 lớp. Chia 4 tập: estimator_train 11.963, estimator_val 3.972, calibration 3.926 (chia đôi: cal-A, cal-B), final_test 10.000 | Chia theo chuyến đi để ảnh gần giống nhau không rơi vào hai tập |
| 2. Nhãn máy | YOLO26s fine-tune trên BDD100K gán trước mọi ảnh (giữ cả khung độ tin cậy thấp 0,05–0,25 làm "ứng viên") | Nhãn máy chưa kiểm còn **38,8% lỗi** (có trọng số) |
| 3. Đáp án lỗi | So nhãn máy với nhãn chuẩn: khung thừa, khung lệch, sai lớp, **vật bị sót** (và vị trí của nó) | Chỉ dùng để học và chấm, không dùng khi chạy thật |
| 4. Head A | LightGBM đoán **xác suất từng khung bị sai** | Đặc trưng thủ công từ YOLO; DINOv3 thử rồi bỏ vì không hơn |
| 5. Head B1 + B2 | Đoán **vùng nào trong ảnh có vật bị sót** và sót bao nhiêu (lưới vùng 45×80) | Với 10% diện tích ảnh, B1+B2 khoanh trúng 85% vật bị sót, so với 46% nếu chỉ dùng B1 |
| 6. Hiệu chỉnh | Biến điểm thành xác suất đáng tin (isotonic trên cal-A) | |
| 7. Chọn phương án (V5-QC) | Mỗi ảnh có 513 cách kiểm: quét bao lâu (3–240 s), soi mỗi khung bao lâu (0,5–12 s), soi thêm mấy vùng nghi sót (3/5/10), hoặc gán từ đầu. Chọn cách có **W + μ·R** nhỏ nhất | W = thời gian kiểm dự đoán; R = lỗi còn sót dự đoán. μ chọn trên cal-B sao cho **cả lô ≤ 5% lỗi**, lấy bản bảo thủ (cận trên bootstrap 95%) |
| 8. Sản phẩm | Web React + FastAPI: phân tích 1 ảnh hoặc lô ≤ 10 ảnh, chọn mục tiêu 10% / 5% / 2%, tạo task CVAT | Task CVAT kèm vùng nghi sót (`alce_check_region`) |

Hai ý chính để nói khi thuyết trình:
- **Đoán lỗi ở đâu, không chỉ đoán "khó hay dễ".** Hệ cũ chỉ cho một con số cho cả ảnh, nên không biết soi chỗ nào.
- **Đặt mục tiêu chất lượng cho cả lô.** Thay vì tự động bỏ qua ảnh (rủi ro), ALCE luôn cho người kiểm, chỉ chọn kiểm kỹ hay lướt.

## 3. Kết quả chính (final_test, 10.000 ảnh, chạy một lần)

| Mục tiêu | ALCE | Một cách kiểm cho mọi ảnh | Gán từ đầu toàn bộ | Biết trước đáp án |
|---|---|---|---|---|
| ≤ 10% | **101,0 s · 9,71%** | 114,1 s · 9,73% | 209,4 s · 9,62% | 89,8 s · 9,40% |
| ≤ 5% (chính) | **169,8 s · 4,53%** | 183,2 s · 4,84% | 271,2 s · 1,98% | 138,7 s · 4,63% |
| ≤ 2% | **237,7 s · 1,85%** | 286,6 s · 1,75% | 304,0 s · 0,69% | 195,0 s · 1,93% |

- Ở 5%: nhanh hơn cách cố định **13,4 s/ảnh (−7,3%)**, khoảng tin cậy 95% [−14,5; −12,4]; lỗi từ 38,8% xuống 4,53% (giảm 88%).
- Ở 10%: so với gán từ đầu toàn bộ, cùng chất lượng, nhanh hơn **52%**. Đây là phép so "AI so với vẽ tay" công bằng nhất.
- Phân bổ ở 5%: Chỉnh sửa 90,8%, Gán từ đầu 9,2%, Duyệt nhanh 0,1%.
- ALCE lấy được 30–54% phần tiết kiệm tối đa (so với "biết trước đáp án").

## 4. Hiếu đã làm những gì (theo thứ tự)

1. **P0–P1:** dựng bảng đáp án lỗi cho từng khung và từng vật sót; mô hình thời gian kiểm (workflow) với một luật phát hiện chung.
2. **P2:** baseline và pilot DINOv3 (chọn độ phân giải 1280×720).
3. **P3:** huấn luyện Head A, B1, B2. Kết quả quan trọng: DINOv3 không giúp ở nhánh nào nên bỏ.
4. **P4:** hiệu chỉnh xác suất, bộ gộp lỗi, khóa protocol.
5. **P5:** đánh giá cuối theo luật "tối thiểu J" (λ = 2): rẻ (59 s) nhưng lỗi còn 19,1%, **không đạt** mục tiêu chất lượng. Đây là lý do có V5-QC.
6. **Review độc lập + V5-QC:** đổi sang "đạt mục tiêu chất lượng với thời gian ít nhất", khóa trên cal-B, chạy final_test một lần.
7. **P6 + UI:** web sản phẩm, nối CVAT thật (project sandbox `alce-sandbox-SIMULATED`, task #88–#96), ảnh chụp ở `docs/assets/`.
8. **Đóng băng** (`v5-research-final`) và dọn repo: bỏ sản phẩm V3 (Streamlit, Jev).

## 5. Hạn chế phải nói thật

- **Giây là mô phỏng**, tính từ nhãn chuẩn và đơn giá thao tác, chưa đo trên người.
- **final_test đã dùng lại** (P5 rồi V5-QC); phương pháp thiết kế sau khi biết kết quả P5.
- **Mục tiêu 5% đúng cho cả lô**, không cho từng ảnh: 10% số ảnh vẫn trên 10% lỗi.
- **Nhãn chuẩn BDD cũng thiếu nhãn** (đã audit ở P4).
- Nhận diện ảnh nên gán từ đầu ở mục tiêu 5% còn yếu (precision và recall khoảng 0,33).

## 6. Paper cho phần mở đầu (vì sao bài toán đáng làm)

| Paper | Dùng để nói gì |
|---|---|
| Su, Deng, Fei-Fei. *Crowdsourcing Annotations for Visual Object Detection*. AAAI Workshop HCOMP 2012 | Vẽ một khung bằng tay mất khoảng 25 s (cả kiểm chất lượng khoảng 42 s): gán nhãn detection rất đắt |
| Papadopoulos, Uijlings, Keller, Ferrari. *We Don't Need No Bounding-Boxes*. CVPR 2016 | Chỉ xác nhận đúng/sai mất khoảng 1,6 s/khung: kiểm rẻ hơn vẽ nhiều lần |
| Papadopoulos và cộng sự. *Extreme Clicking for Efficient Object Annotation*. ICCV 2017 | Vẽ nhanh nhất cũng khoảng 7 s/khung |
| Adhikari, Huttunen. *Iterative Bounding Box Annotation for Object Detection*. ICPR 2020 (arXiv 1807.03142) | Có máy gán trước, công gán giảm mạnh (sửa khoảng 5,2 s/khung so với vẽ khoảng 10,15 s) |
| Konyushkova, Uijlings, Lampert, Ferrari. *Learning Intelligent Dialogs for Bounding Box Annotation*. CVPR 2018 | **Gần ý tưởng ALCE nhất:** chọn theo từng ảnh giữa "xác nhận" và "vẽ lại" thì rẻ hơn mọi chiến lược cố định |
| Yu và cộng sự. *BDD100K: A Diverse Driving Dataset for Heterogeneous Multitask Learning*. CVPR 2020 | Bộ dữ liệu dùng trong đề tài |
| Northcutt, Athalye, Mueller. *Pervasive Label Errors in Test Sets Destabilize ML Benchmarks*. NeurIPS 2021 Datasets & Benchmarks | Ngay bộ dữ liệu chuẩn cũng có lỗi nhãn: chất lượng nhãn là vấn đề thật |
| Schubert, Riedlinger, Kahl, Kröll, Schoenen, Šegvić, Rottmann. *Identifying Label Errors in Object Detection Datasets by Loss Inspection*. WACV 2024 | Lỗi nhãn trong dataset detection (có BDD100K) và cách tìm chúng |

## 7. Paper làm cơ sở cho các con số của nhóm

| Con số trong dự án | Paper chống lưng | Cách nói |
|---|---|---|
| Vẽ mới một khung 10 s (`base_v1: add 10`) | Adhikari 2018 (khoảng 10,15 s); Papadopoulos ICCV 2017 (khoảng 7 s); Su 2012 (khoảng 25 s) | Chọn giá trị ở giữa khoảng đã đo; profile `fast`/`careful` (7 s / 25 s) dùng để kiểm độ nhạy |
| Kiểm kỹ một khung 2 s (`verify 2`) | Papadopoulos CVPR 2016 (khoảng 1,6 s) | Cùng bậc độ lớn với số đo |
| Xác suất phát hiện lỗi P = 1 − exp(−thời gian/τ) | Koopman, *The Theory of Search* (Operations Research, 1956–1957); *Search and Screening* (1980) | Luật "tìm kiếm ngẫu nhiên" kinh điển: càng soi lâu càng dễ thấy, nhưng lợi ích giảm dần |
| Vật nhỏ < 32×32 px được tính nhẹ (trọng số 0,5) | Lin và cộng sự. *Microsoft COCO*. ECCV 2014 | COCO định nghĩa "small" là diện tích < 32² |
| Ghép khung đúng khi IoU ≥ 0,5 | Everingham và cộng sự. *The PASCAL VOC Challenge*. IJCV 2010 | Ngưỡng chuẩn của đánh giá detection |
| Người đi bộ/rider trọng số 1,5 | Philion, Kar, Fidler. *Learning to Evaluate Perception Models Using Planner-Centric Metrics*. CVPR 2020 | Với xe tự lái, không phải lỗi nào cũng nguy hiểm như nhau; bỏ sót người nặng hơn |
| Mục tiêu 5% lỗi còn lại | Northcutt 2021 (lỗi nhãn trung bình khoảng 3,3% trong test set của 10 bộ dữ liệu phổ biến) | 5% gần với mức lỗi của các bộ dữ liệu công khai; 2% và 10% để thấy đánh đổi |
| μ "bảo thủ" = cận trên bootstrap 95% | Efron, Tibshirani. *An Introduction to the Bootstrap* (1993); Angelopoulos, Bates và cộng sự. *Learn then Test* (arXiv 2110.01052) | Chọn tham số trên tập hiệu chỉnh riêng sao cho ràng buộc chất lượng đúng với độ tin cậy cao |
| Khoảng tin cậy theo nhóm (bootstrap theo chuyến đi) | Efron & Tibshirani 1993 | Ảnh cùng chuyến đi giống nhau, nên lấy mẫu theo nhóm cho khỏi tự tin quá |
| Đo lường "tốn bao nhiêu để đạt chất lượng" (đường đánh đổi) | Geifman, El-Yaniv. *Selective Classification for Deep Neural Networks*. NeurIPS 2017 | Cách nhìn rủi ro – độ phủ cho quyết định có thể từ chối |

**Cần lưu ý trước khi đưa lên slide:** các con số giây ở trên tôi lấy từ đoạn trích và ghi chú trong repo, chưa mở được PDF gốc (mạng của phiên bị chặn arxiv). Hãy mở từng PDF kiểm lại số trước khi trình bày. Cũng phải nói rõ: các đơn giá là **giả định có cơ sở**, không phải số đo của nhóm.

## 8. CVAT trong dự án (cách dùng cơ bản)

- CVAT là công cụ gán nhãn web. ALCE chỉ ghi vào **một project sandbox** (`alce-sandbox-SIMULATED`, id 6); project khác bị chặn.
- Trong web ALCE: trang **Lô ảnh** → chọn mục tiêu → nút **Gửi sang CVAT** tạo task theo nhóm quyết định (ví dụ #95 Chỉnh sửa 9 ảnh, #96 Gán từ đầu 1 ảnh). Trang **Công việc** hiện trạng thái task, nút **Mở trong CVAT**.
- Trong CVAT: Projects → `alce-sandbox-SIMULATED` → mở task → mở job. Task Chỉnh sửa có sẵn khung của máy và các khung `alce_check_region` (vùng nghi sót) để người gán soi; task Gán từ đầu chỉ có ảnh.
- Muốn bật tạo task từ web phải chạy backend với `alce v5-serve --cvat-write`, và token CVAT nằm trong `.env` của máy chủ (không đưa vào trình duyệt).
