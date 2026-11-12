# Nhật ký tuần 01 · dd/mm – dd/mm/yyyy

> Bổ sung ngày bắt đầu/kết thúc tuần và link CVAT thật trước khi gửi báo cáo.

**Lead tuần này:** Hoàng Kim Chi
**Dữ liệu / task CVAT:**
- Bbox: [task 41](https://cvat.edufun.ai/tasks/41)
- Seg: [task 180](https://cvat.edufun.ai/tasks/180)

## Thành viên và phân công

| Thành viên | Vị trí | Phân công tuần này |
|---|---|---|
| Hoàng Kim Chi | Lead · Annotator | Bbox job 52; Seg job 750 |
| Đặng Trung Hiếu | Annotator · Reviewer | Bbox job 54; reviewer chưa được phân công cho từng job |
| Lê Quang Khải | Annotator | Bbox job 55 |
| Dương Quốc Huy | Annotator | Bbox job 56 |
| Nguyễn Đức Anh | Lead Seg · Annotator | Bbox job 53; Seg job 752 |

Theo phân công job, có 5 người đang làm bbox (Chi kiêm Lead và Annotator). Hiếu có vai trò Reviewer,
nhưng chưa có job nào được phân công review và chưa có ảnh nào được review.

## Công việc

### Bbox

Các nhãn được cung cấp: `pedestrian`, `rider`, `car`, `truck`, `bus`, `train`,
`motorcycle`, `bicycle`, `trafic light`, `trafic sign`, ... (đối chiếu tên nhãn với cấu hình CVAT).

| # | Nội dung công việc | Annotator | Reviewer | Tiến độ / trạng thái | Ghi chú |
|---|---|---|---|---|---|
| 1 | Job 52 — 20 ảnh | Hoàng Kim Chi | Chưa phân công | Đang làm; chưa có % riêng |  |
| 2 | Job 53 — 20 ảnh | Nguyễn Đức Anh | Chưa phân công | Đã gán 20/20 ảnh; chờ review | Chưa review |
| 3 | Job 54 — 20 ảnh | Đặng Trung Hiếu | Chưa phân công | Đã gán 20/20 ảnh; chờ review | Hiếu không thể tự review job mình |
| 4 | Job 55 — 20 ảnh | Lê Quang Khải | Chưa phân công | Đang làm; chưa có % riêng |  |
| 5 | Job 56 — 20 ảnh | Dương Quốc Huy | Chưa phân công | Đang làm; chưa có % riêng |  |

**Tổng bbox:** đã gán 40/100 ảnh (40%); 2/5 job đã gán xong (job 53 và 54);
đã review 0 ảnh. Ba job còn lại chưa có số liệu tiến độ riêng.

### Seg

Mỗi job có 20 ảnh; tổng cộng 5 job / 100 ảnh. Chưa có reviewer được phân công.

| # | Nội dung công việc | Annotator | Reviewer | Tiến độ / trạng thái | Ghi chú |
|---|---|---|---|---|---|
| 1 | Job 750 — 20 ảnh | Hoàng Kim Chi | Chưa phân công | Đã gán 20/20 ảnh; chờ review | Chưa có số liệu review |
| 2 | Job 752 — 20 ảnh | Nguyễn Đức Anh | Chưa phân công | Đã gán 20/20 ảnh; chờ review | Chưa có số liệu review |
| 3 | Job 754 — 20 ảnh | Đặng Trung Hiếu | Chưa phân công | Đã gán 20/20 ảnh; chờ review | Chưa có số liệu review |
| 4 | Job 756 — 20 ảnh | Lê Quang Khải | Chưa phân công | Đang làm; chưa có số ảnh/% cụ thể |  |
| 5 | Job 758 — 20 ảnh | Dương Quốc Huy | Chưa phân công | Đang làm; chưa có số ảnh/% cụ thể |  |

**Tổng Seg:** 3/5 job đã hoàn thành phần gán (60 ảnh); 2 job đang làm.
Chưa thể chốt tổng số ảnh đã gán hoặc tỷ lệ tiến độ chính xác vì chưa có số ảnh đã làm
ở job 756 và 758. Chưa có thông tin về review.

## Tổng kết

- **Bbox:** đã gán 40/100 ảnh (40%); đã review 0 ảnh.
- **Seg:** 3/5 job hoàn thành phần gán (60 ảnh); 2 job đang làm, chưa có số ảnh cụ thể;
  chưa có reviewer được phân công.
- **Review lần đầu:** Bbox đã review 0 ảnh; Seg chưa có kết quả review được cung cấp.
- **Chất lượng / lỗi thường gặp:** chưa thể thống kê vì chưa có kết quả review.
- **Edge case:** hiện chưa có thông tin edge case cụ thể để ghi nhận. Nếu gặp trường hợp guideline
  chưa trả lời được, tạo mục P-xxx trong [problem-backlog.md](../problem-backlog.md) kèm mục guideline
  và link CVAT tới job/frame liên quan.

## Vướng mắc

- Chưa phân công reviewer cho các job bbox. Hiếu có thể review job của thành viên khác, nhưng job 54
  cần một reviewer khác Hiếu.
- Chưa phân công reviewer cho các job Seg.
- Cần cập nhật số ảnh đã làm cụ thể ở Seg job 756 và 758 để tính tiến độ chính xác.
- Chưa có ngày báo cáo; bổ sung trước khi gửi.

## Kế hoạch tuần 02

- Tiếp tục các job bbox 52–56 và cập nhật tiến độ theo từng job.
- Phân công reviewer cho từng job; bảo đảm không ai review job do chính mình gán.
- Review các job bbox đã gán xong (53 và 54) sau khi chốt người review.
- Tiếp tục Seg job 756 và 758; cập nhật số ảnh đã làm.
- Phân công reviewer cho Seg và review các job 750, 752, 754 đã gán xong.
- Ghi edge case vào [problem-backlog.md](../problem-backlog.md) khi phát sinh; ghi quyết định đã chốt vào
  [so-quyet-dinh.md](../so-quyet-dinh.md).
