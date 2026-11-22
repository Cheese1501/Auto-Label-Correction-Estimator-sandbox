# Problem backlog

Ghi các trường hợp guideline chưa trả lời rõ hoặc có nhiều cách hiểu. Mỗi mục cần có bằng
chứng CVAT cụ thể nếu có. Trạng thái ở đây phản ánh việc **quy tắc đã được chốt hay chưa**;
trạng thái đóng/mở của Issue trên CVAT phải được theo dõi riêng.

## Danh sách

| Mã | Tóm tắt | Task / Issue CVAT | Loại | Trạng thái | Kết quả |
|---|---|---|---|---|---|
| [P-001](#p-001) | Quy tắc Polyline cho vạch đôi và crosswalk | Task 41 · #3185 | Guideline mơ hồ | ↗️ Chờ mentor | Chưa có quyết định về số lượng/đường đặt Polyline |
| [P-002](#p-002) | Thanh chắn bê tông là `wall` hay `fence` | Task 180 · #3282 | Guideline mơ hồ | ↗️ Chờ lead/mentor | Cần xem cấu trúc thực tế trong mask gốc |
| [P-003](#p-003) | Phần `building` bị cây che khuất | Task 180 · #3196 | Guideline chưa nói tới | 🗣️ Đang bàn | Hướng xử lý là chỉ mask phần nhìn thấy; cần đối chiếu ảnh và chốt áp dụng |
| [P-004](#p-004) | Mask vật thể không thuộc 19 class | Task 180 · #3197 | Guideline / phạm vi class | ✅ Đã chốt | Không gán vật thể ngoài danh sách class; annotator đã sửa, cần xác nhận Issue đóng |
| [P-005](#p-005) | Reviewer yêu cầu gán vạch đường trong Segmentation | Task 180 · #3287, #3288 | Nhầm phạm vi task | ✅ Đã chốt | Task 180 không có class lane marking/Polyline; rà lại mask `road`, không thêm nhãn riêng |
| [P-006](#p-006) | Reviewer hiểu khác guideline về ngưỡng che khuất và skeleton bị che | Task 427 · #14044, #14050, #14080 | Áp dụng sai guideline | 🗣️ Đang bàn | Hướng xử lý là áp dụng đúng §3.1/§4; chờ Lead Task 427 thống nhất với reviewer |

> **Cập nhật tuần 02 (16/11–22/11):**
> - **Task 355 — Human Pose:** không phát sinh mục mới. Hai lỗi chính (keypoint sai vị trí, thiếu
>   trạng thái keypoint) đã có quy tắc rõ ở §2, §3 guideline HumanPose-17 và đã sửa xong; task đã
>   nghiệm thu.
> - **Task 427 — Face Landmark:** thêm P-006. Lỗi thao tác (nhóm nhãn trùng/thiếu, frame chưa có
>   shape) chỉ theo dõi bằng Issue CVAT và báo cáo tuần, không đưa vào backlog.
> - **P-001 → P-005 (Task 41, Task 180):** hai task đã kết thúc ở tuần 01, nhưng chưa nhận được kết quả
>   mentor và xác nhận đóng Issue. Giữ nguyên trạng thái, chờ Lead liên quan cập nhật.

**Loại**

| Loại | Nghĩa là |
|---|---|
| Guideline chưa nói tới | Tình huống không có hướng dẫn cụ thể |
| Guideline mơ hồ | Có từ hai cách hiểu hợp lý trở lên |
| Guideline / phạm vi class | Cần xác định đối tượng có thuộc tập nhãn được phép hay không |
| Nhầm phạm vi task | Áp dụng nhầm quy tắc hoặc loại nhãn của task khác |
| Áp dụng sai guideline | Guideline đã có quy tắc rõ nhưng reviewer/annotator hiểu hoặc ghi nhận xét khác đi, gây mâu thuẫn khi sửa |

**Trạng thái:** 🔴 Mở · 🗣️ Đang bàn · ↗️ Chờ lead/mentor · ✅ Đã chốt (trỏ sang QĐ nếu có) · ⚪ Bỏ (ghi lý do).
Trạng thái này không đồng nghĩa Issue đã đóng trên CVAT.

---

## P-001

**Quy tắc Polyline cho `lane/double white`, `lane/double yellow` và `lane/crosswalk`**

- **Task / Issue CVAT:** Task 41 · Issue #3185. Link task: https://cvat.edufun.ai/tasks/41
- **Loại:** Guideline mơ hồ
- **Mục guideline:** Quy tắc Polyline Task 41; số mục cụ thể chưa được cung cấp
- **Người phát hiện:** Hoàng Kim Chi
- **Mô tả:** Reviewer nêu rằng nên dùng hai đường Polyline thay vì đóng khung. Nhóm hiểu Polyline
  đi theo đường của vạch, không tạo Polygon bao quanh vùng sơn; tuy nhiên chưa có căn cứ để chốt
  cách biểu diễn riêng cho vạch đôi và crosswalk.
- **Các cách hiểu cần mentor xác nhận:**
  1. Vạch đôi: một Polyline ở giữa cặp vạch hay hai Polyline, mỗi đường theo tâm một vạch?
  2. Crosswalk: một Polyline đại diện cụm vạch hay một Polyline cho mỗi vạch?
  3. Với vạch thẳng dùng hai điểm, vạch cong dùng nhiều điểm theo đường tâm — cách áp dụng này
     có đúng với guideline không?
- **Xử lý tạm trong lúc chờ:** Không tự đóng khung vạch bằng Polygon và không tự áp dụng một
  cách thống nhất cho toàn bộ job trước khi mentor xác nhận. Ghi lại các ảnh/job bị ảnh hưởng.
- **Kết quả:** ↗️ Chờ mentor tại buổi 20:00–22:00; chưa có quyết định chính thức.

## P-002

**Thanh chắn bê tông được gán `wall` hay `fence`**

- **Task / Issue CVAT:** Task 180 · Issue #3282. Link task: https://cvat.edufun.ai/tasks/180
- **Loại:** Guideline mơ hồ
- **Mục guideline:** Định nghĩa class `wall`/`fence`; số mục cụ thể chưa được cung cấp
- **Người phát hiện:** Hoàng Kim Chi
- **Mô tả:** Reviewer đề xuất đổi vùng mask sang `wall`, nhưng ảnh hiện có chưa đủ rõ để xác nhận
  cấu trúc của toàn bộ vật thể. Chất liệu bê tông một mình không đủ để phân biệt.
- **Các cách hiểu:**
  1. `wall`: kết cấu đặc, kín, tạo thành bề mặt chắn liên tục.
  2. `fence`: kết cấu hàng rào có thanh, khung, lưới hoặc khoảng hở.
  3. Dải phân cách bê tông thấp: chưa mặc định là `wall` hay `fence` nếu không thấy rõ cấu trúc
     và chưa có quy định riêng trong danh sách class.
- **Xử lý tạm trong lúc chờ:** Lead xem mask/ảnh gốc; không đổi class chỉ dựa trên chất liệu.
  Nếu ảnh không đủ bằng chứng, hỏi mentor trước khi chốt Issue.
- **Kết quả:** ↗️ Chờ lead Task 180; hỏi mentor nếu ảnh/guideline vẫn không đủ căn cứ.

## P-003

**Phần `building` bị cây che khuất có cần mask không**

- **Task / Issue CVAT:** Task 180 · Issue #3196. Link task: https://cvat.edufun.ai/tasks/180
- **Loại:** Guideline chưa nói tới
- **Mục guideline:** Quy tắc vật thể bị che khuất; số mục cụ thể chưa được cung cấp
- **Người phát hiện:** Dương Quốc Huy
- **Mô tả:** Cần thống nhất ranh giới mask khi cây che một phần tòa nhà, đặc biệt là có nên suy đoán
  phần building nằm phía sau tán cây hay không.
- **Hướng xử lý đề xuất:** Chỉ mask phần `building` nhìn thấy và nhận diện được; không tô xuyên
  qua cây hoặc suy đoán pixel bị che.
- **Xử lý tạm trong lúc chờ:** Áp dụng phần nhìn thấy được; ghi lại ảnh khó phân định để lead/mentor
  xác nhận. Không coi Issue đã đóng chỉ vì annotator đã chỉnh sửa.
- **Kết quả:** 🗣️ Đang bàn; cần xác nhận cách áp dụng trên ảnh cụ thể và trạng thái Issue CVAT.

## P-004

**Mask cho vật thể không thuộc 19 class của Task 180**

- **Task / Issue CVAT:** Task 180 · Issue #3197. Link task: https://cvat.edufun.ai/tasks/180
- **Loại:** Guideline / phạm vi class
- **Mục guideline:** Danh sách 19 class của Task 180
- **Người phát hiện:** Đặng Trung Hiếu
- **Mô tả:** Annotator tạo mask cho một vật thể không thuộc danh sách 19 class.
- **Các cách hiểu:** Chỉ gán nhãn các đối tượng thuộc danh sách class được cấu hình cho Task 180;
  không tạo mask cho lớp ngoài danh sách.
- **Xử lý tạm trong lúc chờ:** Xóa mask ngoài phạm vi hoặc sửa nếu đối tượng thực sự thuộc một class
  hợp lệ và có đủ bằng chứng.
- **Kết quả:** ✅ Đã chốt theo [QĐ-004](so-quyet-dinh.md#qđ-004); annotator đã sửa. Lead cần xác
  nhận Issue #3197 đã đóng trên CVAT.

## P-005

**Yêu cầu gán vạch đường kiểu Task 41 trong Task 180**

- **Task / Issue CVAT:** Task 180 · Issues #3287 (vạch đôi vàng), #3288 (vạch). Link task:
  https://cvat.edufun.ai/tasks/180
- **Loại:** Nhầm phạm vi task
- **Mục guideline:** Danh sách class của Task 180; không có class Polyline `lane/single` hoặc
  `lane/double`
- **Người phát hiện:** Hoàng Kim Chi
- **Mô tả:** Có yêu cầu/nhận xét review về vạch đường thuộc loại nhãn Polyline của Task 41 trong
  task Semantic Segmentation.
- **Các cách hiểu:**
  1. Thêm nhãn Polyline cho vạch đường — không thuộc schema của Task 180.
  2. Không thêm nhãn riêng; chỉ kiểm tra mask `road` theo guideline Segmentation — phù hợp phạm vi
     Task 180.
- **Xử lý tạm trong lúc chờ:** Không thêm class/polyline không có trong Task 180; lead kiểm tra
  mask `road` và phản hồi reviewer.
- **Kết quả:** ✅ Đã chốt theo [QĐ-003](so-quyet-dinh.md#qđ-003). Cần lead xác nhận các Issue
  #3287/#3288 đã được xử lý/đóng trên CVAT.

## P-006

**Reviewer hiểu khác guideline về ngưỡng che khuất và cách xử lý skeleton bị che (Task 427)**

- **Task / Issue CVAT:** Task 427 · Job [#1746](https://cvat.edufun.ai/tasks/427/jobs/1746):
  [frame 91](https://cvat.edufun.ai/tasks/427/jobs/1746?frame=91) (Issue #14044),
  [frame 92](https://cvat.edufun.ai/tasks/427/jobs/1746?frame=92) (Issue #14050),
  [frame 96](https://cvat.edufun.ai/tasks/427/jobs/1746?frame=96) (Issue #14080); liên quan frame 97–98.
- **Loại:** Áp dụng sai guideline. Guideline đã có quy tắc, nhưng nhận xét review được viết theo
  một cách hiểu khác.
- **Mục guideline:** Face Landmark-50 §3, §3.1 (ngưỡng thấy điểm), §4 (nhắm mắt/đóng miệng)
- **Người phát hiện:** Lê Quang Khải (Lead Task 427), khi tổng hợp issue/comment ngày 22/11/2026
- **Mô tả:** Reviewer ghi ba nhận xét:
  - "lông mày thấy đủ điểm mới đánh" (#14080);
  - "không thấy không phải đánh" (#14044);
  - "không đánh nha" (#14050).

  Nếu annotator làm theo đúng câu chữ, họ có thể xóa skeleton bị che hoặc bỏ nhóm nhãn. Cách làm đó
  trái với §3.1: lông mày thấy từ 3/5 điểm vẫn đặt đủ 5, mắt từ 4/8, môi ngoài từ 6/12, môi trong từ
  4/8, sống mũi từ 2/4; dưới ngưỡng thì Outside cả skeleton chứ không xóa. Một số comment còn quá ngắn
  ("complete", "can u guess?") nên không xác định được điểm cần sửa.
- **Các cách hiểu:**
  1. Xóa skeleton hoặc bỏ nhóm khi không thấy đủ điểm: trái §3.1 và §6 (phải đủ 7 skeleton/50 điểm).
  2. Giữ đủ skeleton. Trên ngưỡng thì điểm bị che chọn Occluded; dưới ngưỡng mà không đủ bằng chứng
     thì Outside cả skeleton. Ảnh nhắm mắt/đóng miệng vẫn đặt đủ contour (§4). Cách này đúng guideline.
- **Xử lý tạm trong lúc chờ:** Annotator làm theo cách hiểu 2 và không xóa skeleton chỉ vì bị che.
  Khải xác nhận lại ý của reviewer ở từng Issue. Reviewer viết lại comment, ghi rõ label/point ID và
  trạng thái cần sửa.
- **Kết quả:** 🗣️ Đang bàn. Chờ Lead Task 427 thống nhất với nhóm; khi chốt thì tạo QĐ-005 trong
  [so-quyet-dinh.md](so-quyet-dinh.md).

---

## Mẫu để copy

```markdown
## P-NNN

**Tóm tắt một dòng**

- **Task / Issue CVAT:** (ghi số Issue và link task/job/frame nếu có)
- **Loại:** Guideline chưa nói tới | Guideline mơ hồ | Guideline / phạm vi class | Nhầm phạm vi task | Áp dụng sai guideline
- **Mục guideline:** (ghi mục hoặc nói rõ chưa xác định)
- **Người phát hiện:** (ghi tên/handle và ngày nếu có)
- **Mô tả:**
- **Các cách hiểu:** (với vấn đề đã rõ thì ghi **Hướng xử lý đề xuất:**)
  1.
  2.
- **Xử lý tạm trong lúc chờ:**
- **Kết quả:** 🔴 Mở
```
