# Nhật ký tuần 03 · 23/11/2026 – 29/11/2026

*Báo cáo tiến độ giữa tuần – Nhóm A-002 · Task 601 – 3D Cuboid*

**Lead chung:** Hoàng Kim Chi (`2A202603172`)

**Lead Task 601:** Dương Quốc Huy (`2A202603311`).

**Dữ liệu / task CVAT:**
- Task 601 – 3D Cuboid; hiện chưa có số liệu job cụ thể hoặc link frame được xác nhận.
- Nội dung công việc: tiếp nhận dữ liệu Point Cloud/LiDAR và học cách gán nhãn 3D Cuboid;
  quan sát vật thể bằng nhiều góc nhìn.
- Phương pháp làm việc: nghiên cứu guideline, dữ liệu Point Cloud và quy trình Cuboid trên CVAT
  trước khi bắt đầu gán nhãn. Chưa xác nhận công cụ tự động hoặc công cụ tự viết.

## Thành viên và phân công

| Thành viên | Vị trí | Phân công theo báo cáo hiện tại |
|---|---|---|
| Hoàng Kim Chi (`2A202603172`) | Lead chung | Tổng hợp báo cáo giữa tuần |
| Nguyễn Đức Anh (`2A202604049`) | Thành viên | Chưa xác nhận job cụ thể |
| Đặng Trung Hiếu (`2A202603248`) | Thành viên | Chưa xác nhận job cụ thể |
| Lê Quang Khải (`2A202603237`) | Thành viên | Chưa xác nhận job cụ thể |
| Dương Quốc Huy (`2A202603311`) | Lead task 601 | Chưa xác nhận job cụ thể |

> Bảng phân công chính xác từng job sẽ bổ sung khi Lead xác nhận assignee và reviewer trên CVAT.

## Công việc

**Quy ước:** ✅ xong **và đã qua review** · 🟡 đang làm · ⛔ bị chặn · ⬜ chưa bắt đầu.

### Task 601 – 3D Cuboid

| # | Nội dung công việc | Người phụ trách | Trạng thái | Ghi chú |
|---|---|---|---|---|
| 1 | Đọc guideline, dữ liệu Point Cloud và bắt đầu tìm hiểu kiến thức về LiDAR, Point Cloud, hệ tọa độ 3D và phương pháp quan sát vật thể qua các góc nhìn khác nhau | Nhóm | 🟡 Đang thực hiện | Hiện nhóm chưa bắt đầu gán nhãn trên CVAT |
| 2 | Nắm quy trình chuyển dữ liệu Point Cloud sang công cụ 3D Cuboid trên CVAT và cách gán nhãn/đánh giá từng job sau khi được giao | Nhóm | 🟡 Đang thực hiện | Chưa xác nhận job cụ thể |
| 3 | Dữ liệu 3D | Nhóm | ⬜ Chưa bắt đầu gán nhãn | Chưa xác định vị trí, kích thước, hướng vật thể và cách xử lý trường hợp vật thể bị che khuất hoặc có nhiều độ điểm thưa; chưa đủ căn cứ triển khai trước khi guideline rõ |

**Tổng Task 601:** chưa có số liệu annotation/job đã gán được xác nhận; nhóm chưa bắt đầu gán nhãn.

**Link repo:** https://github.com/AI20K-Build-Phase-Cohort-5/A-002

## Tổng kết

- **Đã làm:**
  - Nhóm đã tiếp nhận Task 601 – 3D Cuboid.
  - Nhóm bước đầu tìm hiểu kiến thức về LiDAR, Point Cloud, hệ tọa độ 3D và phương pháp quan sát
    vật thể qua các góc nhìn khác nhau trong buổi học hôm nay.
- **Đang làm:**
  - Nhóm đang tìm hiểu guideline, cách đọc dữ liệu Point Cloud và thao tác gán nhãn
    3D Cuboid trên CVAT.
  - Sau buổi học hôm nay, các thành viên sẽ bắt đầu thực hành trên các job được giao.
- **Cần làm:**
  - Xác nhận Lead task, assignee và reviewer từng job.
  - Dữ liệu 3D sau này cần kiểm tra vị trí, kích thước, hướng vật thể và xử lý trường hợp vật thể
    bị che khuất hoặc có mức độ điểm thưa.
- **Qua review lần đầu:** chưa có job/dữ liệu review được xác nhận.
- **Edge case mới / đã chốt:** chưa có edge case hoặc quyết định mới được ghi nhận.

## Vướng mắc

- Chưa xác nhận job, assignee và reviewer cụ thể trên CVAT.
- Chưa có số liệu frame/hình ảnh đã gán, trạng thái review hoặc acceptance.
- Dữ liệu 3D chưa cho phép xác định rõ vị trí, kích thước, hướng vật thể và cách xử lý khi vật thể
  bị che khuất hoặc có mức độ điểm thưa.
- Nhóm cần thử gán trên một frame mẫu để thống nhất thao tác trước khi triển khai đồng loạt.

## Câu hỏi cho mentor

Hiện tại nhóm chưa có câu hỏi cụ thể cần gửi mentor; nhóm sẽ cập nhật báo cáo sau khi phát sinh
vấn đề guideline hoặc case chưa có căn cứ xử lý.

## Kế hoạch giữa–cuối tuần

- Lead xác nhận phân công và giao job cụ thể trên CVAT.
- Từng thành viên hoàn thành thử gán/đọc dữ liệu 3D theo hướng dẫn.
- Reviewer rà chiều size, hướng, vị trí và tình trạng vật thể bị che hoặc thiếu điểm.
- Ghi edge case có link frame vào `problem-backlog.md` khi guideline chưa trả lời.
- Ghi quyết định đã mentor hoặc Lead chốt vào `so-quyet-dinh.md`.
