# Nhật ký tuần 01 · 12/11/2026 – 15/11/2026

> Bổ sung khoảng ngày báo cáo, handle GitHub của từng thành viên và trạng thái CVAT mới nhất trước khi nộp. Số liệu dưới đây là tiến độ nhóm tự báo cáo, không đồng nghĩa đã nghiệm thu.

**Lead tuần này:** Hoàng Kim Chi (điều phối chung, Lead Task 41); Nguyễn Đức Anh (Lead Task 180)

**Dữ liệu / task CVAT:**
- BBox + Polygon + Polyline: [Task 41](https://cvat.edufun.ai/tasks/41) — 5 job, mỗi job 20 ảnh
- Semantic Segmentation: [Task 180](https://cvat.edufun.ai/tasks/180) — 5 job, mỗi job 20 ảnh
- **Phương pháp:** Gán nhãn và review thủ công trên CVAT; **không xây dựng, sử dụng tool tự động trong tuần này**.

## Thành viên và phân công

| Thành viên | Vị trí | Phân công tuần này |
|---|---|---|
| Hoàng Kim Chi (`2A202603172`) | Lead chung, Lead BBox · Annotator · Reviewer Seg | Annotate BBox #52, Seg #750; review Seg #752; giải đáp guideline Task 41 |
| Nguyễn Đức Anh (`2A202604049`) | Lead Seg · Annotator · Reviewer BBox | Annotate BBox #53, Seg #752; review BBox #52 và #55; chốt Issues Seg |
| Đặng Trung Hiếu (`2A202603248`) | Annotator · Reviewer | Annotate BBox #54, Seg #754; review BBox #56 và Seg #758 |
| Lê Quang Khải (`2A202603237`) | Annotator · Reviewer | Annotate BBox #55, Seg #756; review BBox #53 |
| Dương Quốc Huy (`2A202603311`) | Annotator · Reviewer | Annotate BBox #56, Seg #758; review BBox #54 và Seg #754 |

> **Cần điều chỉnh phân công Seg:** ảnh CVAT cho thấy #750 và #756 đang giao Nguyễn Đức Anh review. Theo quy định reviewer không phải lead của task, cần chuyển sang reviewer hợp lệ; đề xuất #750 → Lê Quang Khải, #756 → Dương Quốc Huy. Chưa xác nhận đã đổi trên CVAT.

## Công việc

**Quy ước:** ✅ xong **và đã qua review** · 🟡 đang làm (ghi %) · ⛔ bị chặn (ghi lý do) · ⬜ chưa bắt đầu. Nếu annotation 100% nhưng chưa được xác nhận review đạt, vẫn ghi 🟡 chờ review.

### Task 41 — BBox, Polygon, Polyline

| # | Nội dung công việc | Annotator | Reviewer | Hoàn thành | Ghi chú |
|---|---|---|---|---|---|
| 1 | [Job 52 — 20 ảnh](https://cvat.edufun.ai/tasks/41/jobs/52) | Hoàng Kim Chi | Nguyễn Đức Anh | 🟡 Annotation 100%; chờ xác nhận review đạt | Reviewer hiểu nhầm `area/alternative`; lead đã giải thích. |
| 2 | [Job 53 — 20 ảnh](https://cvat.edufun.ai/tasks/41/jobs/53) | Nguyễn Đức Anh | Lê Quang Khải | 🟡 8/20 ảnh (40%) theo cập nhật sửa sau review | Thiếu BBox `car` nhận diện được; reviewer tạo Issues và annotator đang sửa. |
| 3 | [Job 54 — 20 ảnh](https://cvat.edufun.ai/tasks/41/jobs/54) | Đặng Trung Hiếu | Dương Quốc Huy | 🟡 Annotation 100%; đã sửa theo review | Bổ sung `area/direct`, `area/alternative`; rà soát vật thể lộ một phần. |
| 4 | [Job 55 — 20 ảnh](https://cvat.edufun.ai/tasks/41/jobs/55) | Lê Quang Khải | Nguyễn Đức Anh | 🟡 Annotation 100%; chưa review | Chờ reviewer bắt đầu kiểm tra. |
| 5 | [Job 56 — 20 ảnh](https://cvat.edufun.ai/tasks/41/jobs/56) | Dương Quốc Huy | Đặng Trung Hiếu | 🟡 Đang review; chưa xác nhận % hoàn tất | Xe bị che khuất nhưng vẫn nhận diện được: gán BBox và `occluded=true`. Còn câu hỏi Polyline vạch đôi/crosswalk. |

### Task 180 — Semantic Segmentation

| # | Nội dung công việc | Annotator | Reviewer | Hoàn thành | Ghi chú |
|---|---|---|---|---|---|
| 1 | [Job 750 — 20 ảnh](https://cvat.edufun.ai/tasks/180/jobs/750) | Hoàng Kim Chi | Nguyễn Đức Anh (đang gán; cần đổi) | 🟡 Annotation 20/20; chờ review lần 2 | Nhầm lane marking của Task 41 với Seg; cần phân biệt `wall`/`fence`. Đề xuất reviewer mới: Khải. |
| 2 | [Job 752 — 20 ảnh](https://cvat.edufun.ai/tasks/180/jobs/752) | Nguyễn Đức Anh | Hoàng Kim Chi | 🟡 Annotation 20/20; validation `completed` trong ảnh | Chưa có xác nhận Acceptance. |
| 3 | [Job 754 — 20 ảnh](https://cvat.edufun.ai/tasks/180/jobs/754) | Đặng Trung Hiếu | Dương Quốc Huy | 🟡 Annotation 20/20; reviewer không báo lỗi | Chưa xác nhận Acceptance. |
| 4 | [Job 756 — 20 ảnh](https://cvat.edufun.ai/tasks/180/jobs/756) | Lê Quang Khải | Nguyễn Đức Anh (đang gán; cần đổi) | 🟡 Chưa có số liệu tiến độ mới | Đề xuất reviewer mới: Huy; cần cập nhật tiến độ và review. |
| 5 | [Job 758 — 20 ảnh](https://cvat.edufun.ai/tasks/180/jobs/758) | Dương Quốc Huy | Đặng Trung Hiếu | 🟡 Annotation 20/20; đã sửa Issue | Xóa/sửa mask cho vật thể không thuộc 19 class; chờ lead chốt. |

## Tổng kết

- **Đã gán BBox:** #52, #54, #55 báo cáo annotation 20/20; #53 đang xử lý sửa 8/20 ảnh; #56 chưa có số liệu mới. Không suy diễn tỷ lệ toàn Task từ các trạng thái này.
- **Đã gán Seg:** #750, #752, #754, #758 báo cáo 20/20 (ít nhất 80 ảnh hoàn tất annotation); #756 chưa có số liệu mới.
- **Qua review lần đầu:** BBox đã phát sinh Issues và có sửa ở #52, #53, #54, #56; #55 chưa review. Seg #750 và #758 có Issues và đã sửa, #754 reviewer không phát hiện Issue, #752 hiển thị `validation/completed`; chưa xác nhận job nào đã Acceptance.
- **Edge case đã trao đổi:** `area/direct`/`area/alternative`; BBox xe bị che một phần (`occluded`); bỏ sót xe nhỏ; Seg không có lane marking riêng; không mask vật thể ngoài 19 class.
- **Edge case cần chốt:** Cách thể hiện Polyline `lane/crosswalk`, `lane/double white/yellow`; `wall` hay `fence` cho thanh chắn cụ thể; `building` bị cây che khuất; việc tô pixel vạch sơn trong mask `road` nếu guideline chưa nêu trực tiếp.
- **Sổ quyết định:** Các quy tắc được giải thích trực tiếp từ guideline đã được ghi nhận; các trường hợp chưa có quyết định chính thức vẫn nằm trong backlog.

## Vướng mắc

- Lead Seg chưa chốt tất cả Issues; một số job chờ review lần 2/Acceptance.
- Phân công reviewer Seg #750 và #756 đang là Lead Seg, cần điều chỉnh theo quy định.
- Reviewer/annotator có cách hiểu khác nhau về lane marking, `wall`/`fence`, vật thể bị che và vùng không thuộc class.
- Thiếu số liệu cuối cùng của BBox #56 và Seg #756; thiếu ngày báo cáo và link frame chính xác cho từng Issue.
- Tuần này chỉ làm thủ công; **không có tool, không có kết quả phát triển tool**.

## Kế hoạch tuần sau

- Hoàn tất sửa và review lại BBox #53; xác nhận #52, #54, #55, #56 đạt review trước khi Acceptance.
- Đổi reviewer Seg #750 và #756 cho hợp lệ; hoàn tất review lần 2 #750, #758; cập nhật tiến độ #756.
- Lead Seg chốt Issues còn mở; các ca guideline chưa rõ chuyển mentor/BTC xác nhận.
- Bổ sung link CVAT đến đúng frame và ngày chốt cho backlog, ghi quyết định mới khi có kết luận.
- Chỉ chuyển job sang `acceptance/completed` sau khi được lead nghiệm thu.
