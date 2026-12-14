# Kết quả chạy lại trên dữ liệu thật (14/12/2026)

**Dữ liệu:**
- Output Kaggle của notebook `alce-predict-and-features`: manifest, nhãn gốc, pre-label YOLO26s, đặc trưng.
- Policy và báo cáo cũ lấy từ `alce-tune-calibrate` để so sánh.

**Code:** nhánh `claude/upbeat-knuth-sa42q1`. Thay đổi chính so với trước:
- duyệt nhanh thay cho ACCEPT không ai nhìn;
- lỗi được định nghĩa là `severe_or_critical`;
- giới hạn rủi ro 10%.

**Đã chạy:** `build-targets`, `extract-context-features`, `train-estimator` (B5, B5c), `tune-gate` (B5), `calibrate`, `evaluate --split calibration`, `decide`, `slice-report`, `workload`. **Không chạy gì trên `final_test`.**

Mọi số giây là giây mô phỏng. Ba tham số duyệt nhanh (3 s, 0,5 s/khung, bắt được 30% lỗi) là giả định, chờ pilot đo lại.

## 1. Vì sao ACCEPT chết trước đây
Policy khóa cũ (13/12) chọn `p_bad` ≤ 0,01 và ACCEPT được 0 ảnh mà vẫn "đạt" ràng buộc chất lượng. Vậy là ACCEPT đã chết ngay từ bước `tune-gate`, đúng như giả thuyết. Code hiện tại đã sửa luật này.

## 2. Định nghĩa lỗi mới

| | Trước (`severe_or_effort`) | Nay (`severe_or_critical`) |
|---|---|---|
| Ảnh "lỗi" (cả tập) | 82,5% | 54,3% |
| Oracle chọn duyệt nhanh / giữ nguyên | 17,5% | 45,7% |
| Khoảng cách luôn-sửa → oracle (calibration) | 9,3 s/ảnh (8,8%) | 35,9 s/ảnh (33,8%) |

Với duyệt nhanh, phần có thể tiết kiệm **về lý thuyết** lớn gấp khoảng 4 lần trước.

## 3. Estimator có giành được phần tiết kiệm đó không? Chưa
- AUROC trên tập calibration:
  - B5: lỗi 0,79, sót người 0,84.
  - B5c: lỗi 0,81, sót người 0,89.
- Ở mức rủi ro 10% (cận trên Clopper–Pearson 95%), không ngưỡng nào qua được kiểm tra trên `estimator_val`.
  - Ví dụ: 44 ảnh có `p_bad` thấp nhất thì cận trên là 10,3%; 56 ảnh thì 10,8%.
  - Trên calibration, nhóm ảnh "an toàn nhất" vẫn có 10–15% ảnh lỗi, với cận trên 18–22%.
  - Thử lưới ngưỡng mịn hơn cũng không đổi kết quả.
- Vì vậy duyệt nhanh vẫn tắt. Chi phí của B5 (106,35 s/ảnh) bằng mức luôn sửa (106,28 s/ảnh).
- Nếu nới giới hạn để duyệt nhanh khoảng 60 ảnh, tiết kiệm chỉ chừng 0,3–0,4 s/ảnh.
- **Kết luận:** router giảm chi phí theo từng ảnh vẫn chưa có lời với estimator hiện tại. Thứ cản trở là khả năng phân biệt ảnh sạch, không phải lỗi code.

## 4. Hàng đợi ưu tiên kiểm tra: có ích rõ ràng
Số liệu trên tập calibration, 3.926 ảnh. Chênh lệch so với B2b đi kèm khoảng bootstrap 95%, ghép cặp theo nhóm.

| Kiểm trước 20% số ảnh, xếp theo | Tìm được ảnh sót người | Tìm được ảnh lỗi nặng | Tìm được ảnh tốn công (High) |
|---|---|---|---|
| Ngẫu nhiên | 20% | 20% | 20% |
| B2 (độ tin YOLO thấp) | 19% | 23% | 44% |
| B2b (độ tin theo lớp) | 34% | 28% | 20% |
| **B5 `p_critical_miss`** | **61%** (+26 điểm so với B2b, [22; 30]) | 32% | 24% |
| **B5 `p_bad`** | 53% | **34%** (+6 điểm, [4; 9]) | 24% |
| **B5 `effort`** | 27% | 23% | **62%** (+42 điểm, [37; 47]) |

- Kiểm 10% số ảnh theo `p_critical_miss` thì tìm được 37% số ảnh sót người, gấp 3,7 lần kiểm ngẫu nhiên.
- Mỗi loại vấn đề có một điểm xếp hạng phù hợp nhất. Hàng đợi nên cho người dùng chọn loại lỗi muốn săn.

## 5. Cảnh báo sót người
- Ngưỡng 0,10 (luật chặn ACCEPT) gắn cờ 57% số ảnh, quá nhiều để gọi là cảnh báo.
- Ngưỡng cảnh báo riêng 0,3, chọn trên `estimator_val`: gắn cờ 25% số ảnh, trong đó 59% thật sự sót người, và bắt được 64% số ca sót. Đã đưa vào `configs/routing.yaml`.

## 6. Nhóm ảnh detector hay sai (calibration)
- **Mật độ là yếu tố mạnh nhất:**
  - ảnh có 20–39 khung: lỗi nặng 73%, sót người 42% (gấp 1,8 lần trung bình);
  - ảnh có 10–19 khung: sót người 20%.
- Thời tiết "undefined" sót người 40% (gấp 1,7 lần); tuyết 29%.
- Tuyết + ảnh đông: lỗi nặng 77%, sót người 55%.
- Ở cùng mật độ, ảnh ban đêm không tệ hơn ban ngày. Ảnh ban ngày còn sót người nhiều hơn, vì có nhiều người đi bộ hơn.
- Bảng chỉ dùng dự đoán, không đọc nhãn gốc (`slice-report`, mặc định), xếp ra gần đúng các nhóm như bảng đối chiếu nhãn gốc. Vì vậy có thể dùng được trên lô chưa có nhãn.

## 7. Ước lượng công của lô
Tập `estimator_val`: 3.972 ảnh. Phần dư lấy từ tập calibration.
- Dự đoán 117,0 giờ, khoảng 90% là 115,3–117,3 giờ. Giây mô phỏng thật là 118,0 giờ, tức sai 0,9%, nhưng **nằm ngoài khoảng**.
- Kiểm tra trên các lô giữ lại trong calibration:
  - lô 100 ảnh: khoảng chứa tổng thật 90% số lần (đúng mục tiêu);
  - lô 500 ảnh: chỉ 79%.
- Với lô lớn, độ lệch hệ thống giữa các tập lớn hơn nhiễu ngẫu nhiên. Cần nới khoảng cho lô lớn, ví dụ cộng thêm độ không chắc của độ lệch trung bình. Đây là việc tiếp theo.

## 8. Việc tiếp theo đề xuất
1. Đặt hàng đợi ưu tiên (mục 4) và bảng nhóm ảnh khó (mục 6) làm đóng góp chính của đề tài. Đây là kết quả dương, có khoảng tin cậy và so với baseline.
2. Giữ duyệt nhanh như một nhánh "sẵn sàng bật". Nó chỉ bật được khi estimator tốt hơn ở đầu ảnh sạch, hoặc khi pilot cho thấy tỉ lệ bắt lỗi cao hơn 30%.
3. Chạy pilot để đo 3 tham số duyệt nhanh và số giây từng thao tác.
4. Trưởng nhóm duyệt việc chuyển sang B5c, vì B5c phát hiện sót người tốt hơn B5.
5. Nới khoảng ước lượng công cho lô lớn.

## 9. Bổ sung: luật giới hạn lỗi theo lô (`batch_escape`, 2%)
- **Luật:** cận trên 95% của tỉ lệ ảnh **trong cả lô** còn lỗi nặng hoặc sót người mà người duyệt nhanh không bắt được phải ≤ 2%.
- **Cách chọn và kiểm:** ngưỡng chọn trên `estimator_val`, kiểm và đánh giá trên `calibration`.
- **Kết quả trên tập calibration (3.926 ảnh):**

| | Duyệt nhanh | Ảnh lọt lỗi / cả lô (cận 95%) | Vật nặng lọt / tổng vật | Tiết kiệm so với luôn sửa (khoảng 95%) | So với B2b |
|---|---|---|---|---|---|
| B5 | 10,6% | 1,4% (1,7%) | 0,11% | **2,6%** [2,1; 3,1] | 2,0% [1,5; 2,5] |
| B5c | 12,8% | 1,4% (1,7%) | 0,12% | **3,9%** [3,3; 4,6] | 3,3% [2,7; 4,0] |
| Oracle | 46% | 0 | 0 | 33,8% | |

- **Luật "effort dự đoán phải Low" (đang bật) làm giảm mức tiết kiệm:**
  - Bỏ luật này: B5c tiết kiệm **5,7%**, B5 tiết kiệm 4,7%, vẫn đạt ngân sách 2%.
  - Nới ngưỡng effort lên 0,35: B5c 5,2%, B5 3,6%.
  - Chưa áp dụng, vì đây là luật thiết kế của retake và cần trưởng nhóm duyệt.
- **Lưu ý khi đọc số:**
  - Đây vẫn là số trên `calibration`, cũng là tập dùng để kiểm luật bảo đảm. Con số báo cáo cuối phải lấy từ `final_test`, chạy đúng một lần.
  - Tỉ lệ người duyệt bắt được lỗi (30%) vẫn là giả định, chờ pilot đo lại.
- **Mô hình phân biệt tốt hơn:** B8 "second opinion" (YOLO chạy lại ở 1280 px, notebook `alce-second-opinion`, nhánh `sandbox-cheese`) đã có kết quả out-of-fold trên `estimator_train`:
  - AUROC lỗi tăng 0,011, AUROC sót người tăng 0,038;
  - trong 50 ảnh an toàn nhất, tỉ lệ ảnh lỗi giảm từ 20% xuống 10% (theo định nghĩa lỗi cũ).
  - Chưa ghép với B5c, và chưa chạy theo luật mới.

## 10. Ghép B8 (ý kiến thứ hai) với B5c
- **Code:** cherry-pick B8 và B9 từ nhánh `sandbox-cheese`, thêm hai biến thể:
  - `B12_context_second_opinion` = B5c + YOLO chạy lại ở 1280 px;
  - `B13_context_both_opinions` = B12 + YOLO chạy trên ảnh lật.
- **Dữ liệu:** đặc trưng tải từ output Kaggle `alce-second-opinion` và `alce-flip-opinion`, không cần GPU.
- **So sánh ghép cặp out-of-fold** (`compare-variants`, `estimator_train`, 11.963 ảnh):
  - B12 so với B5c tốt hơn ở cả 5 chỉ số, khoảng tin cậy đều không chứa 0. AUROC lỗi 0,816 → 0,825; AUROC sót người 0,898 → 0,910; Spearman số vật bị sót 0,656 → 0,683.
  - B13 so với B12 gần như không thêm gì: AUROC lỗi tăng 0,001, khoảng tin cậy chứa 0.
- **Luật lô 2%** (lưới `p_bad` bước 0,025; chọn ngưỡng trên `estimator_val`, kiểm trên `calibration`):

| | Tiết kiệm, luật effort Low đang bật | Tiết kiệm khi bỏ luật effort Low | So với B5c khi bỏ luật (s/ảnh, khoảng 95%) |
|---|---|---|---|
| B5 | 2,6% | 4,7% | |
| B5c | **3,9%** | 5,7% | |
| B8 | 3,4% | | |
| B12 | 3,5% | 6,5% | −0,80 [−1,38; −0,20] |
| B13 | 3,8% | **6,9%** | −1,28 [−1,90; −0,67] |

- Mọi dòng đều đạt ngân sách 2% (cận trên khoảng 1,7%).
- **Đọc kết quả:**
  - Khi luật "effort dự đoán phải Low" còn bật, mô hình tốt hơn không đổi thành tiết kiệm. Luật này chặn trước phần lớn ảnh, và B12/B13 có lợi ít hơn B5c: so với B5c, B12 tốn hơn 0,47 s/ảnh, khoảng [−0,01; 0,90].
  - Bỏ luật effort thì thứ tự đi theo khả năng phân biệt, và B12/B13 rẻ hơn B5c có ý nghĩa thống kê.
  - B12/B13 cần thêm một lần chạy YOLO trên GPU cho mỗi ảnh (1280 px, và ảnh lật với B13).
- **Cần trưởng nhóm quyết:**
  1. Có bỏ luật effort Low cho nhánh duyệt nhanh không. Lỗi đã được giới hạn bằng luật lô 2%.
  2. Chọn mô hình đề xuất: B5c (rẻ, không cần GPU thêm) hay B12/B13 (tiết kiệm hơn khoảng 1 s/ảnh, cần GPU).

## 11. Cấu hình đã chốt: B13, bỏ luật effort Low, luật lô 2% (chạy lại đầy đủ)
- **Ngưỡng:** chọn trên `estimator_val`, ra `p_bad` ≤ 0,225.
- **Kiểm luật lô trên `calibration`:**
  - 671 ảnh duyệt nhanh, 94 trong số đó có lỗi;
  - tỉ lệ ảnh lọt lỗi trong cả lô 1,68%, cận trên 1,98%. Vừa đạt, sát ngưỡng 2%.
- **Chi phí trên `calibration`** (bootstrap ghép cặp, 2.000 lần lấy mẫu):

| | Chi phí (s/ảnh) | Tiết kiệm so với luôn sửa | Duyệt nhanh | Vật nặng lọt / tổng vật |
|---|---|---|---|---|
| Luôn sửa (B1) | 106,28 | 0 | 0 | 0 |
| B2b | 105,60 | 0,6% | 4,8% | 0,08% |
| B5 | 102,38 | 3,7% | 10,3% | 0,06% |
| B5c | 100,19 | 5,7% | 14,7% | 0,10% |
| **B13** | **98,91** | **6,9%** [6,1; 7,8] | 17,1% | 0,12% |
| Oracle | 70,38 | 33,8% | 46% | 0 |

- B13 rẻ hơn B2b 6,3% [5,5; 7,2]. Mô hình đóng được 19% khoảng cách giữa B2b và oracle.
- **Hàng đợi kiểm tra với B13** (kiểm trước 20% ảnh, so với B2b):
  - xếp theo `p_critical_miss`: tìm được 68% số ca sót người, hơn B2b 33 điểm [29; 38];
  - xếp theo `effort`: tìm được 64% số ảnh tốn công, hơn B2b 44 điểm.
- **Lô `estimator_val`:**
  - phân luồng: 662 duyệt nhanh, 3.275 sửa, 35 vẽ lại; 1.050 ảnh có cảnh báo nghi sót người;
  - công dự đoán 109,5 giờ (khoảng 90%: 107,5–109,7), so với 110,6 giờ mô phỏng thật. Sai 1%, nhưng khoảng 90% vẫn hẹp quá với lô lớn.
- **Việc còn mở:**
  - API và trang demo trực tiếp chưa chạy thêm hai lần YOLO (1280 px và ảnh lật). Muốn dùng B13 trực tuyến phải nối thêm phần này.
  - Tỉ lệ người duyệt bắt được lỗi (30%) và số giây duyệt nhanh vẫn là giả định, chờ pilot.
  - Chạy `final_test` đúng một lần để lấy số chính thức.
