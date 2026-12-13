# Quyết định retake ngày 12/12/2026: ba vấn đề sau lần huấn luyện v4 đầu tiên

Claude và Antigravity (Gemini Carbon) phân tích độc lập rồi đối chiếu. Mọi số liệu dưới đây đo trên `estimator_val` hoặc `calibration`. `final_test` chưa được dùng.

## 1. Oracle cho ACCEPT 1.037 ảnh có công sửa ở mức High

**Chẩn đoán.** Oracle cũ chỉ coi ảnh là `bad` khi có lỗi nghiêm trọng. Những ảnh chỉ sót nhiều vật nhỏ hoặc bị che vẫn được tính là ACCEPT với chi phí 0. Recall trung bình của nhóm ảnh này là 0,33, tức pre-label bỏ sót khoảng 2/3 số vật.

**Các phương án đã xét:**

| Phương án | Kết quả |
|---|---|
| (a) `bad` = lỗi nghiêm trọng **hoặc** mức effort trên Low (Claude) | **Chọn** |
| (b) `bad` = lỗi nghiêm trọng hoặc E > 0,5 hoặc sót quá nửa số vật (Antigravity) | Không chọn |
| (c) Cộng thêm chi phí lỗi nhẹ khi ACCEPT | Loại: cần hệ số tùy ý ≥ 4 mới đổi được kết quả |
| (d) Bỏ các cổng chặn trong policy | Loại |

Antigravity chọn (b) để có vùng đệm quanh ngưỡng, giúp cận Clopper-Pearson dễ đạt hơn. Dữ liệu cho thấy lợi ích đó không có thật. Với cả ba định nghĩa, ngay 50 ảnh an toàn nhất cũng có cận trên rủi ro 12–34%, xa mức 5% (xem mục 4).

**Quyết định:** dùng (a), cấu hình `bad_definition: severe_or_effort`. Lý do: ACCEPT nghĩa là không cần người. Một ảnh còn công sửa ở mức Medium thì chưa thể coi là xong.

**Hệ quả:**
- Oracle ACCEPT giảm từ 13.652 xuống 5.263 trên 29.861 ảnh.
- Targets lên schema 3.2, có thêm cột `bad_severe` để báo cáo.

## 2. E vẫn tương quan 0,50 với số vật trên ảnh "tốt"

**Bằng chứng chính** (`alce build-controlled-sets --source ground_truth`, rồi `retake-report`, mục `crowding_at_fixed_damage`). Lấy pre-label hoàn hảo, làm hỏng **cùng một tỉ lệ** vật, rồi xem E theo số vật:

| Loại hỏng, mức hỏng | E ở 1–6 vật | 7–10 | 11–15 | > 15 | Spearman(E, số vật) | Spearman(giây cũ, số vật) |
|---|---|---|---|---|---|---|
| Xóa khung, 20% | 0,174 | 0,177 | 0,170 | 0,173 | 0,08 | 1,00 |
| Xóa khung, 50% | 0,503 | 0,506 | 0,529 | 0,514 | 0,02 | 1,00 |
| Lệch khung, 50% | 0,243 | 0,242 | 0,258 | 0,257 | 0,10 | 1,00 |
| Sai lớp khác nhóm, 50% | 0,201 | 0,205 | 0,208 | 0,193 | 0,01 | 1,00 |

**Kết luận.** Công thức E không bị ảnh hưởng bởi độ đông. Tương quan 0,50 trên ảnh YOLO "tốt" đến từ hai nguồn:
- Ảnh đông thật sự có nhiều lỗi hơn.
- Cách chọn nhóm theo F1 ≥ 0,9 cho phép ảnh nhiều vật có nhiều lỗi tuyệt đối hơn.

**Hai đề xuất của Antigravity đã kiểm và không chọn:**
- **Bỏ thời gian quét khỏi mẫu số khi không có quét lại.** Đề xuất này làm ảnh gần như trống bị khuếch đại nhiễu. Ví dụ ảnh 1 vật nhỏ lệch nhẹ: E tăng từ 0,16 (Low) lên 0,56 (High).
- **Dung sai 4 px cho vật nhỏ.** Đúng là 44% lỗi lệch nhẹ nằm ở vật có cạnh ngắn ≤ 16 px, với độ lệch trung vị 3,5 px. Nhưng tỉ lệ lệch ≤ 4 px giống nhau ở mọi mức độ đông (31–43%), nên dung sai không làm giảm tương quan với độ đông. Có thể đưa vào phân tích độ nhạy nếu nhóm muốn, vì đổi ngưỡng matching thì phải tạo lại target và báo trưởng nhóm.

## 3. Model kéo phần lớn ảnh về mức Medium

Kết quả đo trên `calibration` (không dùng để chỉnh ngưỡng):

| Cách | QWK | Đoán đúng ảnh Low | Đoán đúng ảnh High | Đoán nhẹ hơn thực tế |
|---|---|---|---|---|
| Ngưỡng định nghĩa 0,2/0,5 trên E dự đoán | 0,354 | 25% | 28% | 11,4% |
| **Chỉnh ngưỡng trên E dự đoán (0,26/0,41)** | **0,442** | **40%** | **58%** | **11,9%** |
| Hai bộ phân loại nhị phân | 0,434 | 41% | 55% | 13,0% |
| Hai bộ phân loại thứ bậc Frank & Hall, ngưỡng trên hạng kỳ vọng (Antigravity) | 0,470 | 55% | 56% | 16,4% |
| Chỉnh ngưỡng E + chỉnh luôn ngưỡng `p_critical_miss` (0,5) | 0,480 | 59% | 58% | 17,3% |
| Phân loại 3 lớp | 0,385 | 31% | 30% | 12,6% |

Hai cách có QWK cao nhất đạt được điều đó nhờ nới ngưỡng an toàn cho người đi bộ. Khi nới ngưỡng `p_critical_miss` lên 0,5, khoảng 10–13% số ảnh thực sự sót người đi bộ bị gắn nhãn Low, so với 2,5–4,3% khi giữ 0,10. Người gán thấy "Low" sẽ chỉ duyệt lướt. CLAUDE.md cũng quy định ngưỡng 0,10 không đưa vào lưới tune.

**Quyết định:** chỉnh ngưỡng trên E dự đoán, chọn theo QWK trên `estimator_val` trong `tune-gate` và khóa vào `effort_level_cuts`. Giữ ngưỡng an toàn 0,10.

## 4. Phát hiện thêm: ACCEPT tự động ở mức rủi ro 5% chưa làm được

Ngay cả 50 ảnh có p_bad thấp nhất vẫn có cận trên Clopper-Pearson 12–34%, với cả ba định nghĩa `bad`. V3 cũng ra 0 ảnh ACCEPT. Vì vậy policy v4 trên `calibration` tắt ACCEPT. Điều này đúng như thiết kế: ACCEPT chỉ bật khi đạt cận rủi ro.

**Nhóm cần quyết một trong ba hướng:**
- (i) Báo cáo đường risk–coverage và nói thẳng rằng mức an toàn 5% chưa đạt được.
- (ii) Nới giới hạn rủi ro. Đây là quyết định sản phẩm.
- (iii) Tăng tín hiệu bằng judge (openjev, nhánh B của kế hoạch retake).

## 5. B6

Claude và Antigravity cùng kết luận: B6/B7 không hơn B5 (MAE của E đều 0,099; QWK 0,363–0,367) nhưng chậm hơn khoảng 4 lần và cần GPU. Đặt `proposed_variant: B5_operation`. B6/B7 giữ trong bảng ablation làm kết quả âm có ghi chép.
