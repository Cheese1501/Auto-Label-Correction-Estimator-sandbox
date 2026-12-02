# Nhật ký tuần 04 · 30/11/2026 – 06/12/2026

**Báo cáo tiến độ giữa tuần – Nhóm A-002 · Build Phase**

**Đề tài:** Auto-Label Correction Estimator (BDD100K · YOLO · CVAT · Streamlit)

Lead chung: Hoàng Kim Chi (2A202603172)

Lead build phase: Đặng Trung Hiếu (2A202603248)

## Tóm tắt

Nhóm đã hoàn thành giai đoạn research, viết kế hoạch nghiên cứu và chia module cho 5 thành viên. Chưa bắt đầu viết code. Tuần này nhóm tập trung chốt định dạng dữ liệu chung, dựng khung repo và chuẩn bị môi trường (BDD100K, CVAT).

## Thành viên và phân công

| Thành viên | Module phụ trách | Sản phẩm bàn giao |
|---|---|---|
| Hoàng Kim Chi (2A202603172) | Dataset & YOLO pre-label | Dataset chuẩn hóa, YOLO checkpoint, predictions |
| Dương Quốc Huy (2A202603311) | Matching & Error Analysis | Module ghép cặp, bảng lỗi, Quality Labels |
| Đặng Trung Hiếu (2A202603248) | Feature & Quality Estimator (kiêm Lead build phase) | Module đặc trưng, Feature Dataset, Quality model |
| Lê Quang Khải (2A202603237) | CVAT & Correction Effort | Quy trình CVAT, dữ liệu thời gian sửa, Effort model |
| Nguyễn Đức Anh (2A202604049) | Streamlit & tích hợp | Ứng dụng Streamlit, SQLite, bản demo |

Mỗi người chịu trách nhiệm module của mình và bàn giao kèm tài liệu ngắn (làm gì, đầu vào, đầu ra, cách dùng, giới hạn). Không review phần do chính mình làm.

## Công việc

Quy ước: ✅ xong và đã qua review · 🟡 đang làm · ⛔ bị chặn · ⬜ chưa bắt đầu.

| # | Nội dung công việc | Người phụ trách | Trạng thái | Ghi chú |
|---|---|---|---|---|
| 1 | Research đề tài, viết Project Research Plan (14 chương, kế hoạch 21 ngày) | Nhóm | ✅ | Có file kế hoạch; chưa có số liệu thực nghiệm |
| 2 | Chia module cho 5 thành viên | Hiếu | ✅ | Theo bảng phân công ở trên |
| 3 | Tải BDD100K, kiểm tra tên lớp trong tệp nhãn | Chi | 🟡 | Cần chốt dùng một bản nhãn duy nhất |
| 4 | Chốt Đặc tả dữ liệu chung (mã ảnh, định dạng box, mã class, định dạng prediction) | Cả nhóm, Chi chốt phần dữ liệu | ⬜ | Mục tiêu hoàn thành trước khi các module code song song |
| 5 | Nghiên cứu IoU, ghép cặp Hungarian, quy tắc phân loại lỗi | Huy | 🟡 | Chưa chạy trên dữ liệu thật |
| 6 | Lập danh sách đặc trưng từ pre-label (confidence, kích thước box, số box, chồng lấn…) | Hiếu | 🟡 | Chỉ dùng thông tin quan sát được trước khi sửa |
| 7 | Dựng CVAT, ghi số phiên bản, thử xuất log sự kiện | Khải | ⬜ | Cần cố định phiên bản trước khi thu thập |
| 8 | Dựng khung repo, lược đồ SQLite, khung Streamlit 7 màn hình | Đức Anh | ⬜ | |

Tổng quan: chưa có module nào chạy được; chưa có số liệu mô hình hoặc thời gian sửa nhãn.

## Tổng kết

**Đã làm:**
- Hoàn thành research và kế hoạch nghiên cứu 21 ngày.
- Chia module cho 5 thành viên, mỗi người có sản phẩm bàn giao rõ.

**Đang làm:**
- Tải dữ liệu BDD100K và kiểm tra tên lớp.
- Tìm hiểu quy tắc ghép cặp và danh sách đặc trưng.

**Cần làm:**
- Chốt Đặc tả dữ liệu chung.
- Dựng CVAT và thử đo thời gian.
- Chạy thử YOLO trên khoảng 200 ảnh để chọn phiên bản.
- Mỗi thành viên mở nhánh riêng trên GitHub cho module của mình.

**Qua review lần đầu:** chưa có sản phẩm nào để review.

**Edge case mới / đã chốt:** chưa có.

## Vướng mắc

- CVAT có đo thời gian làm việc nhưng theo job, chưa rõ cách lấy thời gian theo từng ảnh; cần thử nghiệm để chọn cách làm.
- Chưa có số liệu thực nghiệm; các con số trong kế hoạch (kích thước tập dữ liệu, thời gian sửa mỗi ảnh) mới là giả định.
- Chưa thống nhất định dạng dữ liệu giữa các module nên chưa thể code song song.

## Câu hỏi cho mentor (kỹ thuật)

1. **Đo thời gian:** CVAT chỉ cho thời gian làm việc theo job. Để có thời gian theo từng ảnh, nhóm định tạo mỗi job chỉ chứa 1 ảnh, hoặc tách từ log sự kiện. Mentor thấy cách nào ổn hơn, hay còn cách nào khác?
2. **Ghép box để phân tích lỗi:** nhóm ghép prediction với Ground Truth theo vị trí (IoU, Hungarian), không xét class, để lỗi sai class không bị đếm thành FP + FN. Cách này có hợp lý không?
3. **Tránh rò rỉ nhãn:** mô hình dự đoán chất lượng và thời gian chỉ dùng đặc trưng từ pre-label (confidence, kích thước box, số box, độ chồng lấn), không dùng Ground Truth. Mentor thấy còn nguy cơ rò rỉ nào nên kiểm tra không?
4. **Dữ liệu ít:** thời gian sửa chỉ thu được khoảng 300–600 ảnh. Dùng Random Forest/XGBoost trên log(thời gian) và kiểm định chéo 5 phần có đủ không, hay nên dùng mô hình đơn giản hơn?

## Kế hoạch giữa–cuối tuần

- Họp chốt Đặc tả dữ liệu chung, ghi quyết định vào `so-quyet-dinh.md` (QĐ-001).
- Chi: hoàn tất tải dữ liệu, chọn tập ảnh, chạy thử YOLO trên khoảng 200 ảnh.
- Huy: cài đặt hàm IoU và ghép cặp, kiểm thử bằng vài trường hợp dựng tay.
- Hiếu: viết nhóm đặc trưng confidence và số lượng, chạy thử trên predictions tạm.
- Khải: dựng CVAT, nạp thử 5 ảnh kèm box, sửa và xuất lại, kiểm tra log.
- Đức Anh: tạo khung repo, lược đồ SQLite, khung Streamlit.
- Ghi edge case có link frame vào `problem-backlog.md` khi phát sinh.

Link repo: https://github.com/AI20K-Build-Phase-Cohort-5/A-002
