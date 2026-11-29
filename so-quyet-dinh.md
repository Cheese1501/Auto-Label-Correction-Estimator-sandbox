# Sổ quyết định

Ghi các quy tắc nhóm đã thống nhất và lý do. Không ghi câu trả lời của mentor khi chưa nhận
được xác nhận. Nếu có quyết định mới thay đổi quy tắc cũ, thêm QĐ mới và cập nhật trạng thái
QĐ cũ để giữ lịch sử.

> Ngày chốt cụ thể của các quyết định dưới đây chưa có trong cập nhật tuần 01. Bổ sung ngày và
> người tham gia khi đối chiếu được biên bản; không suy đoán ngày Issue được tạo hoặc đóng.

## Danh sách

| Mã | Quyết định | Ngày | Xuất phát từ | Trạng thái |
|---|---|---|---|---|
| [QĐ-001](#qđ-001) | Phân biệt `area/direct` và `area/alternative` theo hướng di chuyển | Chưa ghi nhận | Trao đổi guideline Task 41 | Hiệu lực theo cập nhật nhóm |
| [QĐ-002](#qđ-002) | Gán BBox cho xe bị che nếu còn đủ căn cứ nhận diện | Chưa ghi nhận | Review Task 41, job 56 | Hiệu lực theo cập nhật nhóm |
| [QĐ-003](#qđ-003) | Không tạo nhãn Polyline vạch đường trong Task 180 | Chưa ghi nhận | Task 180 · #3287, #3288 | Hiệu lực; chờ xác nhận đóng Issue |
| [QĐ-004](#qđ-004) | Không mask vật thể ngoài 19 class của Task 180 | Chưa ghi nhận | Task 180 · #3197 | Hiệu lực; chờ xác nhận đóng Issue |
| [QĐ-005](#qđ-005) | Xe tải: `Truck` cho đầu xe, `Trailer` cho thân xe | 29/11/2026 | Vướng mắc tuần 03 · Task 601 | Hiệu lực |

**Trạng thái:** Hiệu lực · Bị thay bởi QĐ-xxx · Huỷ (ghi lý do).
“Hiệu lực” của quy tắc không đồng nghĩa Issue liên quan đã đóng hoặc job đã được nghiệm thu.

> **Cập nhật tuần 02 (16/11–22/11):** không có quyết định mới.
> - **Task 355 — Human Pose:** các lỗi trong tuần đều xử lý theo quy tắc sẵn có của guideline
>   HumanPose-17 (§2 vị trí tâm khớp, §3 trạng thái Visible/Occluded/Outside); không có case cần
>   majority voting hoặc đẩy lên mentor. Task đã nghiệm thu.
> - **Task 427 — Face Landmark:** vấn đề cách hiểu ngưỡng che khuất đang theo dõi tại
>   [P-006](problem-backlog.md#p-006). Chỉ tạo QĐ mới khi Lead Task 427 và nhóm đã thống nhất.

> **Cập nhật tuần 03 (23/11–29/11):** thêm [QĐ-005](#qđ-005) cho Task 601 — 3D Cuboid.

---

## QĐ-001

**Phân biệt `area/direct` và `area/alternative` theo hướng di chuyển**

- **Ngày:** 15/11
- **Người tham gia:** Hoàng Kim Chi (Lead Task 41, đã giải thích); người tham gia khác chưa ghi nhận.
- **Xuất phát từ:** Trao đổi review Task 41, job 52 và 54
- **Bối cảnh:** Reviewer và annotator hiểu khác nhau về vùng đường trực tiếp và vùng đường thay thế.
- **Các phương án đã cân nhắc:**
  1. Gán theo chất liệu/hình dạng mặt đường — không thể hiện được hướng tiếp tục di chuyển.
  2. Gán theo quan hệ với hướng đi — phù hợp với ý nghĩa hai class. **Chọn.**
- **Quyết định:** `area/direct` là vùng xe có thể tiếp tục đi trực tiếp; `area/alternative` là làn
  cùng chiều cần chuyển làn để đi vào. Không gán vùng đường ngược chiều vào hai class này.
- **Việc phải làm theo:**
  - [ ] Reviewer và annotator áp dụng thống nhất khi rà job 52–54.
  - [ ] Bổ sung link tới Issue/frame CVAT cụ thể nếu cần truy vết.
- **Trạng thái:** Hiệu lực theo cập nhật nhóm; ngày chốt và trạng thái acceptance của các job cần cập nhật riêng.

## QĐ-002

**Gán BBox cho xe bị che nếu còn đủ căn cứ nhận diện**

- **Ngày:** 15/11
- **Người tham gia:** Nhóm Task 41; người chốt và người tham gia cụ thể chưa ghi nhận.
- **Xuất phát từ:** Review Task 41, job 56
- **Bối cảnh:** Có ý kiến khác nhau về xe bị che khuất một phần nhưng vẫn nhận diện được.
- **Các phương án đã cân nhắc:**
  1. Bỏ qua mọi xe bị che — bỏ sót đối tượng vẫn nhận diện được.
  2. Gán khi đủ bằng chứng nhận diện, đánh dấu `occluded=true` nếu bị che — giữ được đối tượng
     quan sát được mà vẫn ghi nhận tình trạng che khuất. **Chọn theo cập nhật nhóm.**
- **Quyết định:** Gán BBox khi còn đủ căn cứ nhận diện class; đặt `occluded=true` khi xe bị vật
  khác che khuất. Không đặt ngưỡng phần trăm nhìn thấy vì chưa có ngưỡng nào được cung cấp.
- **Việc phải làm theo:**
  - [ ] Dùng cùng cách xử lý khi hoàn tất review job 56.
  - [ ] Hỏi mentor nếu gặp ảnh không đủ căn cứ nhận diện.
- **Trạng thái:** Hiệu lực theo cập nhật nhóm; chưa có xác nhận acceptance của job 56.

## QĐ-003

**Không tạo nhãn Polyline vạch đường trong Task 180**

- **Ngày:** 15/11
- **Người tham gia:** Nguyễn Đức Anh (Lead Task 180 cần xác nhận); reviewer/annotator liên quan chưa ghi nhận.
- **Xuất phát từ:** Task 180 · Issues #3287 và #3288
- **Bối cảnh:** Nhận xét về vạch đôi vàng/vạch đường có thể đã áp dụng nhầm yêu cầu lane marking
  của Task 41 sang Semantic Segmentation.
- **Các phương án đã cân nhắc:**
  1. Thêm Polyline/class `lane` vào Task 180 — không có trong danh sách class của task.
  2. Không thêm nhãn ngoài schema; kiểm tra mask `road` theo guideline Task 180. **Chọn.**
- **Quyết định:** Task 180 không yêu cầu nhãn Polyline `lane/single` hoặc `lane/double`; không
  thêm nhãn lane riêng. Reviewer/lead kiểm tra mask `road` theo guideline Segmentation hiện hành.
  Quyết định này không tự kết luận pixel vạch sơn phải được xử lý thế nào nếu guideline mask `road`
  chưa nói rõ.
- **Việc phải làm theo:**
  - [ ] Nguyễn Đức Anh xác nhận kết luận và cập nhật phản hồi cho Issues #3287/#3288.
  - [ ] Xác nhận từng Issue đã được xử lý/đóng trên CVAT.
- **Trạng thái:** Quy tắc theo phạm vi task đã được phổ biến; chờ lead xác nhận việc đóng Issue.

## QĐ-004

**Không mask vật thể ngoài 19 class của Task 180**

- **Ngày:** 15/11
- **Người tham gia:** Nguyễn Đức Anh (Lead Task 180 cần xác nhận); Dương Quốc Huy (annotator đã sửa theo cập nhật).
- **Xuất phát từ:** Task 180 · Issue #3197
- **Bối cảnh:** Có mask được tạo cho một vật thể không thuộc tập 19 class của bài.
- **Các phương án đã cân nhắc:**
  1. Giữ mask cho mọi vật thể nhìn thấy — tạo nhãn ngoài phạm vi dữ liệu.
  2. Chỉ mask class thuộc danh sách 19 class; xóa mask ngoài phạm vi. **Chọn.**
- **Quyết định:** Chỉ tạo mask cho đối tượng thuộc một trong 19 class được quy định trong Task 180.
  Nếu đối tượng thuộc class hợp lệ nhưng gán sai class, sửa class; nếu không thuộc class nào thì
  xóa mask.
- **Việc phải làm theo:**
  - [x] Annotator đã sửa theo cập nhật nhóm.
  - [ ] Lead xác nhận mask cuối cùng và đóng Issue #3197 trên CVAT.
- **Trạng thái:** Hiệu lực; Issue CVAT chưa được xác nhận đã đóng.

## QĐ-005

**Xe tải: `Truck` cho đầu xe, `Trailer` cho thân xe**

- **Ngày:** 29/11/2026
- **Người tham gia:** Dương Quốc Huy (Lead Task 601, chốt); nhóm Task 601.
- **Xuất phát từ:** Vướng mắc báo cáo cuối tuần 03 ([tuan-03-2.md](nhat-ky-tuan/tuan-03-2.md#vướng-mắc)) · Task 601
- **Bối cảnh:** Khi gặp xe tải kéo thùng/rơ-moóc, nhóm chưa thống nhất nên vẽ 2 cuboid riêng
  (`Truck` + `Trailer`) hay gộp thành 1 cuboid `Truck`, dẫn tới các job làm không giống nhau.
- **Các phương án đã cân nhắc:**
  1. Gộp cả xe thành 1 cuboid `Truck` — đơn giản hơn, nhưng box dài bao cả phần được kéo, không
     khớp taxonomy §2.1 và khó giữ yaw khi xe rẽ (đầu và thân lệch góc nhau). Loại.
  2. Tách 2 cuboid: `Truck` cho đầu xe, `Trailer` cho thân xe — khớp §2.1 (đầu kéo thuộc `Truck`,
     phần được kéo thuộc `Trailer`) và §3 (mỗi object một cuboid). **Chọn.**
- **Quyết định:** Với xe tải, gán **`Truck` cho đầu xe** và **`Trailer` cho thân xe** (thùng/rơ-moóc
  phía sau). Mỗi phần là một cuboid và một track riêng: kích thước khóa riêng (§4.1), yaw theo hướng
  của từng phần, mũi tên đỏ cùng chỉ về phía đầu xe.
- **Việc phải làm theo:**
  - [ ] Annotator rà lại các xe tải trong job của mình (#2497–#2501) và tách cuboid theo quyết định này.
  - [ ] Lead Task 601 kiểm tra áp dụng thống nhất khi review 5 job.
- **Trạng thái:** Hiệu lực

---

## Mục còn chờ, chưa phải quyết định

- **Task 41 · Issue #3185:** Mentor cần xác nhận vạch đôi dùng một hay hai Polyline, crosswalk dùng
  một Polyline đại diện hay từng vạch, và quy tắc số điểm. Theo dõi tại
  [P-001](problem-backlog.md#p-001).
- **Task 180 · Issue #3282:** Chưa chốt thanh chắn cụ thể là `wall` hay `fence`; cần xem mask/ảnh
  gốc và hỏi mentor nếu chưa đủ bằng chứng. Theo dõi tại
  [P-002](problem-backlog.md#p-002).
- **Task 180 · Issue #3196:** Hướng đề xuất là chỉ mask phần `building` nhìn thấy, không tô xuyên
  qua cây; cần xác nhận trường hợp ảnh cụ thể. Theo dõi tại
  [P-003](problem-backlog.md#p-003).
- **Task 427 · Issues #14044, #14050, #14080:** cần thống nhất với reviewer:
  - áp dụng đúng ngưỡng thấy điểm ở §3.1;
  - không xóa skeleton bị che, dùng Occluded/Outside;
  - ảnh nhắm mắt/đóng miệng vẫn đặt đủ contour (§4).

  Theo dõi tại [P-006](problem-backlog.md#p-006).

## Mẫu để copy

```markdown
## QĐ-NNN

**Quyết định trong một dòng**

- **Ngày:** (ngày chốt; không suy đoán)
- **Người tham gia:** @ (chốt), @, @
- **Xuất phát từ:** [P-NNN](problem-backlog.md#p-nnn) | Họp tuần NN | Issue CVAT
- **Bối cảnh:** vì sao phải quyết định
- **Các phương án đã cân nhắc:**
  1. *Phương án* — ưu / nhược. Loại hoặc **Chọn.**
  2. *Phương án* — ưu / nhược. Loại hoặc **Chọn.**
- **Quyết định:** đủ rõ để người không dự họp vẫn làm đúng
- **Việc phải làm theo:**
  - [ ] việc (@người phụ trách)
- **Trạng thái:** Hiệu lực
```
