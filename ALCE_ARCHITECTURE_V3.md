# ALCE V3 · Kiến trúc hai luồng

## Luồng dữ liệu

Ảnh → YOLO26s → đặc trưng độ tin cậy, hình học và thống kê ảnh → LightGBM → số thao tác, chất lượng và khoảng chênh lệch → tính chi phí → chọn phương thức → CVAT → quy trình QA.

1. **AI hỗ trợ (`AI_ASSISTED`)** nhập ảnh và các khung YOLO. Người gán nhãn kiểm tra toàn bộ ảnh, sửa khung và bổ sung vật thể bị bỏ sót. Hệ thống ghi trạng thái chờ kiểm tra và sửa.
2. **Gán từ đầu (`MANUAL`)** nhập ảnh, giữ trống annotation. Hệ thống ghi trạng thái chờ gán nhãn.

Hai phương thức đi qua quy trình QA vận hành của CVAT. ALCE ghi liên kết ảnh/task/frame/job và trạng thái bàn giao. Quyết định phân luồng tự nó không xác nhận QA. Handoff dùng tên task ổn định từ batch, route và phiên bản model. Sau lỗi gửi giữa chừng, thử lại cùng nhóm ảnh.

## Chi phí và Oracle

```text
C_AI = scan + verify × N_pred + add × N_add + delete × N_delete
       + resize × N_resize + relabel × N_relabel
C_MANUAL = scan + create × N_GT
create = add
Δ = C_MANUAL − C_AI
```

Scan là lượt đọc chung toàn ảnh. Verify là kiểm tra từng pre-label. Add/Delete/Resize/Relabel là công tăng thêm. Chi phí QA chưa được đo, mô hình hiện tại giả định cùng mức cho hai cách và bỏ phần chung ra khỏi số giây báo cáo. Nếu cộng một mức QA như nhau cho cả hai, Δ và regret giữ nguyên nhưng tỷ lệ tiết kiệm trên tổng chi phí giảm. Ví dụ profile Chuẩn có scan/verify/add/delete/resize/relabel lần lượt 5/2/10/1,5/4/2,5 giây mô phỏng.

Oracle lấy số thao tác từ matching giữa pre-label và GT, tính lại hai chi phí, chọn phương thức rẻ hơn. Nếu hòa, chọn MANUAL. Inference dùng đúng quy tắc với chi phí ước tính. `N_est = N_pred − E[Delete] + E[Add]` sau bước ràng buộc số thao tác. Các kỳ vọng giữ số thực đến hết bước tính chi phí. Tỷ số công sửa là `C_AI / C_MANUAL` và điểm hiển thị là `min(1, ratio)`. Phân luồng dùng chi phí gốc. Độ khó theo mật độ và chất lượng nhãn được hiển thị độc lập.

## Huấn luyện, đánh giá và Jev

- YOLO giữ checkpoint đã khóa từ detector validation. Matching dùng GT offline. Estimator học trên estimator_train và dừng sớm theo estimator_val. So sánh chi phí trên estimator_val để khóa cấu hình phục vụ, giữ B5 khi các phương án operation tương đương. Báo cáo cũng chạy hồi quy chi phí riêng, hồi quy chênh lệch, phân loại có trọng số theo chi phí và mô hình lai.
- CQR hiệu chỉnh hai phân vị Δ trực tiếp trên tập calibration. Giá trị 0 trong khoảng báo hiệu hai hướng chi phí đều còn khả dĩ. Quy tắc vận hành chọn theo điểm chi phí và dùng MANUAL khi hòa. Các profile ngoài profile huấn luyện trả khoảng rỗng.
- Jev và Fusion chưa được đưa vào quyết định V3. Bật `--web-jev` cho phép xem tín hiệu bổ sung theo yêu cầu từng ảnh. Lỗi hoặc thiếu phản hồi giữ nguyên route của LightGBM. Một đánh giá adaptive tiếp theo cần chốt gate trên validation, có tập hỏi ghép cặp với nhãn chuẩn, log latency/chi phí/lỗi, và đo lợi ích tăng thêm sau ngân sách gọi.
- Kết quả cuối chấm bằng GT theo cùng tiêu chuẩn chất lượng, báo cáo confusion 2×2, MAE/RMSE/Spearman, regret, tiết kiệm trên tổng chi phí và độ nhạy. Tệp report V3 nằm trong `experiments/v3/final_test`, và quyết định danh mục nằm trong `experiments/v3`.

## FastAPI và dữ liệu lịch sử

`alce serve` mặc định tải `models/policy/binary_v3.json`. API trả `experiment_version=v3` và hai route. `/predict` và `/web/predict` trả chi phí, khoảng chênh lệch, độ khó, chất lượng, điểm công sửa/tỷ số thật, thao tác dự đoán, lý do, trạng thái Jev/CVAT, model và cost profile. Các trường số `proxy_correction_seconds`, `proxy_manual_seconds`, `proxy_delta_seconds` được giữ trong giai đoạn chuyển đổi.

`/metrics?split=final_test` và `/web/evaluation` đọc báo cáo V3 đã ghi. `/web/images` đọc danh mục và phân trang với route filter hai giá trị. Ảnh tải lên cũ cần phân tích lại để xuất hiện trong luồng V3. Quyết định cũ, cache Jev và ánh xạ task CVAT đã ghi được giữ trên đĩa. Dùng `alce serve --legacy` để đọc hợp đồng API lịch sử nếu cần.
