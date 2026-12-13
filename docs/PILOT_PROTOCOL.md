# Pilot đo thời gian gán nhãn (bản nháp, chờ trưởng nhóm duyệt)

Mục đích: thay các số giây giả định trong `configs/cost_profiles.yaml` bằng số đo trên người thật.
Có ba nhóm số cần đo:
- số giây cho từng thao tác: scan, verify, add, delete, resize, relabel;
- chi phí duyệt nhanh: `image_seconds` và `box_seconds`;
- tỉ lệ người duyệt nhanh bắt được ảnh lỗi (`catch_rate`).

CLAUDE.md hiện ghi "không dùng người thật". Pilot này là ngoại lệ nhỏ, cần trưởng nhóm đồng ý trước khi chạy.

## Quy mô đề xuất
- 3 người, mỗi người khoảng 40 ảnh, chia làm 2–3 buổi 45 phút. Tổng khoảng 120 ảnh.
- Ảnh lấy từ tập `calibration`, **không bao giờ** từ `final_test`.
- Chia việc như sau:
  - 50% sửa pre-label (correction);
  - 15% vẽ từ đầu (manual);
  - 35% duyệt nhanh, trong đó khoảng một nửa là ảnh có lỗi nặng, để đo `catch_rate`.
- Người gán không được biết ảnh nào có lỗi, và không được biết mục đích là đo tỉ lệ bắt lỗi.

## Các bước
1. `alce pilot-plan --split calibration --images 120 --annotators an,binh,chi`. Lệnh tạo ra hai file:
   - `data/pilot/pilot_plan.csv`: ai làm ảnh nào, theo thứ tự nào, việc gì;
   - `data/pilot/pilot_log.csv`: log trống để điền.
2. Gửi ảnh sang CVAT như bình thường. Mỗi người làm theo đúng thứ tự trong plan, và bấm giờ từ lúc mở ảnh tới lúc lưu.
   - **Sửa (correction):** sửa đến khi bộ khung đúng hết.
   - **Vẽ từ đầu (manual):** ẩn pre-label rồi vẽ lại toàn bộ.
   - **Duyệt nhanh (quick_review):** chỉ nhìn ảnh cùng các khung, rồi trả lời "OK" hoặc "cần sửa". Không sửa gì. Ghi `flagged = 1` nếu trả lời "cần sửa".
3. Điền cột `seconds` (và `flagged` với các ảnh duyệt nhanh) vào `pilot_log.csv`. Ảnh bị gián đoạn thì để trống `seconds` và ghi lý do vào cột `note`.
4. Ngay buổi đầu, bỏ 5 ảnh đầu tiên của mỗi người (làm quen giao diện) bằng cách để trống `seconds`.
5. Chạy `alce fit-pilot-seconds`. Lệnh ghi:
   - `experiments/pilot/pilot_fit.json`: số ước lượng kèm khoảng 95%;
   - `experiments/pilot/pilot_cost_profile.yaml`: đoạn cấu hình để dán vào `cost_profiles.yaml`.
6. Báo trưởng nhóm, dán đoạn cấu hình vào, rồi chạy lại: `build-targets` → `train-estimator` → `tune-gate` → `calibrate` → `evaluate --split calibration` → `workload`.

## Cách tính
- **Thao tác:** hồi quy không âm trên mọi ảnh correction và manual cùng lúc. Correction tính scan + verify·N_P + add·N_add + …; manual tính scan + add·N_G. Hai loại dùng chung một hệ số `add`. Mỗi người có một độ lệch riêng (chuẩn hóa về 0), để người nhanh hay chậm không làm lệch hệ số. Khoảng tin cậy tính bằng bootstrap theo ảnh.
- **Duyệt nhanh:**
  - số giây = image_seconds + box_seconds·N_P;
  - `catch_rate` = phần ảnh lỗi nặng bị đánh dấu "cần sửa", kèm khoảng Wilson 95%;
  - báo kèm tỉ lệ ảnh tốt bị đánh dấu nhầm.
- Số thao tác của từng ảnh lấy từ targets, tức so sánh pre-label với GT BDD. Người gán không thấy GT.

## Giới hạn cần ghi trong báo cáo
- Mẫu nhỏ (3 người, khoảng 120 ảnh), nên khoảng tin cậy rộng. Số liệu chỉ dùng để hiệu chỉnh mô phỏng, không dùng làm kết luận tổng quát về tốc độ gán nhãn.
- Người gán là thành viên nhóm, không phải annotator chuyên nghiệp.
- Nhãn gốc BDD cũng có lỗi, nên `catch_rate` có thể bị đánh giá thấp hơn thực tế khi người duyệt "bắt" được những lỗi mà GT không ghi nhận.
