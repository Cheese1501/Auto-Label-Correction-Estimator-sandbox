# Nhật ký tuần 02 · 16/11/2026 – 22/11/2026

*Báo cáo tiến độ giữa tuần – Nhóm A-002*

**Lead chung:** Hoàng Kim Chi (`2A202603172`)

**Lead từng task:** Đặng Trung Hiếu (`2A202603248`) — Task 355 Human Pose; Lê Quang Khải (`2A202603237`) — Task 427 Face Landmark.

> Báo cáo ghi nhận tiến độ giữa tuần theo cập nhật của hai Lead. Annotation, review và acceptance được theo dõi riêng; kết quả cuối cùng sẽ cập nhật khi tổng kết tuần.

**Dữ liệu / task CVAT:**
- [Task 355 — Human Pose](https://cvat.edufun.ai/tasks/355): 5 job × 30 ảnh = 150 ảnh; skeleton/person với 17 keypoint theo guideline HumanPose-17.
- [Task 427 — Face Landmark](https://cvat.edufun.ai/tasks/427): 5 job × 30 frame = 150 frame; Lead mô tả gán box cho chi tiết khuôn mặt. Cần đối chiếu taxonomy/shape thực tế trên CVAT với guideline Facial Landmark-50 trước khi nghiệm thu.

## Thành viên và phân công

| Thành viên | Vị trí | Phân công tuần này |
|---|---|---|
| Hoàng Kim Chi (`2A202603172`) | Lead chung · Annotator | Pose #1386; Face #1743; tổng hợp tiến độ hai task |
| Nguyễn Đức Anh (`2A202604049`) | Annotator | Pose #1387; Face #1744 |
| Đặng Trung Hiếu (`2A202603248`) | Lead Task 355 · Annotator | Pose #1388; Face #1745; điều phối Pose, xác nhận reviewer và Issues |
| Lê Quang Khải (`2A202603237`) | Lead Task 427 · Annotator | Pose #1389; Face #1746; điều phối Face, xác nhận taxonomy và reviewer |
| Dương Quốc Huy (`2A202603311`) | Annotator | Pose #1390; Face #1747 |

## Công việc

**Quy ước:** ✅ xong **và đã qua review** · 🟡 đang làm hoặc annotation xong nhưng chờ review · ⛔ bị chặn · ⬜ chưa bắt đầu. Cột reviewer ghi “Chưa xác nhận” vì chưa có phân công thực tế trên CVAT được hai Lead xác nhận.

### Task 355 — Human Pose

| # | Nội dung công việc | Annotator | Reviewer | Hoàn thành | Ghi chú |
|---|---|---|---|---|---|
| 1 | [Job 1386 — 30 ảnh] | Hoàng Kim Chi | Chưa xác nhận | 🟡 30/30 (100%); chờ review | |
| 2 | [Job 1387 — 30 ảnh] | Nguyễn Đức Anh | Chưa xác nhận | 🟡 15/30 (50%) | Còn 15 ảnh |
| 3 | [Job 1388 — 30 ảnh] | Đặng Trung Hiếu | Chưa xác nhận | 🟡 30/30 (100%); chờ review | |
| 4 | [Job 1389 — 30 ảnh] | Lê Quang Khải | Chưa xác nhận | 🟡 10/30 (33,3%) | Còn 20 ảnh |
| 5 | [Job 1390 — 30 ảnh] | Dương Quốc Huy | Chưa xác nhận | 🟡 15/30 (50%) | Còn 15 ảnh |

**Tổng Task 355:** 100/150 ảnh (66,7%); 2/5 job xong annotation; còn 50 ảnh; chưa có kết quả review được xác nhận.

### Task 427 — Face Landmark

| # | Nội dung công việc | Annotator | Reviewer | Hoàn thành | Ghi chú |
|---|---|---|---|---|---|
| 1 | [Job 1743 — 30 frame] | Hoàng Kim Chi | Chưa xác nhận | 🟡 30/30 (100%); chờ review | |
| 2 | [Job 1744 — 30 frame] | Nguyễn Đức Anh | Chưa xác nhận | 🟡 15/30 (50%) | |
| 3 | [Job 1745 — 30 frame] | Đặng Trung Hiếu | Chưa xác nhận | 🟡 30/30 (100%); chờ review | |
| 4 | [Job 1746 — 30 frame] | Lê Quang Khải | Chưa xác nhận | 🟡 21/30 (70%) | Cần rà độ ôm sát box |
| 5 | [Job 1747 — 30 frame] | Dương Quốc Huy | Chưa xác nhận | 🟡 24/30 (80%) | Một số box chưa ôm sát chi tiết |

**Tổng Task 427:** 120/150 frame (80%); 2/5 job xong annotation; còn 30 frame; chưa có kết quả review được xác nhận.

### Tổng hợp toàn nhóm

| Thành viên | Pose | Face | Tổng |
|---|---:|---:|---:|
| Hoàng Kim Chi | 30/30 | 30/30 | 60/60 |
| Nguyễn Đức Anh | 15/30 | 15/30 | 30/60 |
| Đặng Trung Hiếu | 30/30 | 30/30 | 60/60 |
| Lê Quang Khải | 10/30 | 21/30 | 31/60 |
| Dương Quốc Huy | 15/30 | 24/30 | 39/60 |
| **Tổng** | **100/150** | **120/150** | **220/300 (73,3%)** |

## Tổng kết tiến độ giữa tuần

**Đã thực hiện:**
- Phân công 5 thành viên thực hiện 10 job, tổng 300 ảnh/frame.
- Đã gán 220/300 ảnh/frame (73,3%); hoàn thành phần annotation của 4 job: #1386, #1388, #1743, #1745.
- Hai Lead đã báo cáo tiến độ và ghi nhận một số lỗi chất lượng ban đầu.

**Đang thực hiện:**
- Tiếp tục 6 job chưa hoàn thành, còn 80 ảnh/frame.
- Rà vị trí/trạng thái keypoint Pose; kiểm tra độ ôm sát box Face, đặc biệt #1746 và #1747.
- Xác nhận reviewer và taxonomy/shape Task 427 trước khi review/acceptance.

**Qua review lần đầu:** Chưa có số liệu review chính thức được hai Lead xác nhận; chưa ghi nhận job nào đạt Acceptance.

**Edge case mới / đã chốt:** Chưa có edge case guideline mới hoặc quyết định mới được hai Lead báo cáo. Không tạo P-006/QĐ-005 từ lỗi thao tác thông thường; chỉ cập nhật [Problem Backlog](../problem-backlog.md) và [Sổ quyết định](../so-quyet-dinh.md) khi có căn cứ.

## Vướng mắc

- Chưa xác nhận đầy đủ reviewer thực tế trên CVAT và chưa có kết quả review chính thức.
- Task 427 cần đối chiếu taxonomy/shape thực tế với guideline Facial Landmark-50; không kết luận sai schema khi chưa kiểm tra.
- Một số keypoint Pose cần rà vị trí/trạng thái; một số box Face chưa ôm sát chi tiết.
- Chưa có danh sách lỗi kèm link job/frame, Issue hoặc số liệu Acceptance để tổng hợp QC.

## Kế hoạch những ngày còn lại của tuần 02

- Hoàn thành 50 ảnh Pose: #1387 (15), #1389 (20), #1390 (15).
- Hoàn thành 30 frame Face: #1744 (15), #1746 (9), #1747 (6).
- Hai Lead xác nhận reviewer từng job, bảo đảm không tự review job do mình gán.
- Ưu tiên review 4 job đã hoàn thành annotation; ghi lỗi theo job/frame, tạo Issue khi cần, sửa và review lại.
- Lead từng task tổng hợp kết quả review, Issues còn mở và trạng thái Acceptance; Lead chung cập nhật báo cáo cuối tuần và các sổ theo dõi khi có thông tin mới.
