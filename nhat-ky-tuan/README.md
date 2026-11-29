# Nhóm A-002 · AI20K Build Phase Cohort 5

Repository quản lý tiến độ annotation, review chéo, edge case và quyết định của nhóm A-002 trên CVAT.

## Thành viên nhóm

**Lead chung:** Hoàng Kim Chi (`2A202603172`).

**Các thành viên:** Nguyễn Đức Anh  (`2A202604049`), 
                    Đặng Trung Hiếu (`2A202603248`), 
                    Lê Quang Khải   (`2A202603237`), 
                    Dương Quốc Huy  (`2A202603311`).

Trong tuần 02, nhóm có hai Lead phụ trách riêng Task 355 và Task 427; Lead chung theo dõi và tổng hợp tiến độ.

## Các task

| Tuần | Task | Lead phụ trách | Ghi chú |
|---|---|---|---|
| 01 | [Task 41 — BBox, Polygon, Polyline] | Hoàng Kim Chi | Nhóm báo cáo đã hoàn thành sau review chéo lần 2; kiểm tra Acceptance CVAT riêng |
| 01 | [Task 180 — Semantic Segmentation] | Nguyễn Đức Anh | Chờ cập nhật kết quả tổng kết review/Acceptance từ Lead task |
| 02 | [Task 355 — Human Pose] | Đặng Trung Hiếu | Đã gán 100/150 ảnh theo báo cáo giữa tuần |
| 02 | [Task 427 — Face Landmark] | Lê Quang Khải | Đã gán 120/150 frame theo báo cáo giữa tuần |
| 03 | [Task 601 — 3D Cuboid] | Dương Quốc Huy | 5 job × 40 frame = 200 frame, không có pre-label |

## Tài liệu trong repo

| Đường dẫn | Mục đích | Cập nhật |
|---|---|---|
| [`nhat-ky-tuan/`](nhat-ky-tuan/) | Phân công, tiến độ từng job, review, tổng kết tuần | Đầu và cuối tuần; khi tiến độ thay đổi |
| [`nhat-ky-tuan/tuan-02-1.md`](nhat-ky-tuan/tuan-02-1.md) | Báo cáo tiến độ giữa tuần 02 của Task 355 và Task 427 | Tại mốc báo cáo giữa tuần; tổng kết cuối tuần cập nhật riêng |
| [`nhat-ky-tuan/tuan-03-1.md`](nhat-ky-tuan/tuan-03-1.md) | Báo cáo tiến độ giữa tuần 03 của Task 601 – 3D Cuboid | Tại mốc báo cáo giữa tuần |
| [`nhat-ky-tuan/tuan-03-2.md`](nhat-ky-tuan/tuan-03-2.md) | Báo cáo cuối tuần 03 của Task 601 – 3D Cuboid | Cuối tuần 03 |
| [`problem-backlog.md`](problem-backlog.md) | Edge case guideline chưa rõ, kèm link CVAT đến job/frame | Ngay khi phát sinh |
| [`so-quyet-dinh.md`](so-quyet-dinh.md) | Quy tắc nhóm đã chốt và lý do | Khi có quyết định được xác nhận |
| [`source-tool/`](source-tool/) | Công cụ tự viết giải quyết pain point lặp lại, nếu có | Chỉ khi đủ điều kiện theo README riêng |

## Quy trình làm việc

1. Annotator gán nhãn theo guideline của đúng task, tự kiểm trước khi gửi review.
2. Reviewer khác annotator kiểm tra job, tạo Issue có link tới đúng job/frame và nêu cách sửa.
3. Annotator sửa; reviewer kiểm tra lại; Lead task tổng hợp và nghiệm thu theo quy trình CVAT.
4. Nếu guideline chưa rõ, ghi `P-xxx` vào [`problem-backlog.md`](problem-backlog.md), nêu các phương án và chờ thống nhất/mentor; khi chốt ghi `QĐ-xxx` vào [`so-quyet-dinh.md`](so-quyet-dinh.md).
5. Lead chung tổng hợp nhật ký tuần. Không coi annotation 100% là Acceptance.

**Quy ước:** Mã vấn đề `P-001`, quyết định `QĐ-001` tăng dần, không tái sử dụng. Link bằng chứng ưu tiên đúng job/frame (`.../jobs/<id>?frame=<n>`); ghi mục guideline khi có. Không tạo nhãn/attribute hoặc tool ngoài yêu cầu của task.
