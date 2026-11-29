# Nhật ký tuần 03 · 23/11/2026 – 29/11/2026

*Báo cáo cuối tuần tổng hợp – Nhóm A-002 · Task 601 – 3D Cuboid*

**Lead chung:** Hoàng Kim Chi (`2A202603172`)

**Lead Task 601:** Dương Quốc Huy (`2A202603311`)

**Dữ liệu / task CVAT:**
- [Task 601 — 3D Cuboid](https://cvat.edufun.ai/tasks/601): 5 job × 40 frame = 200 frame, đánh số
  0–199. Toàn bộ là dữ liệu gốc, **không có pre-label**.
- Dữ liệu: LiDAR 32 tia + 6 camera đồng bộ thời gian, thu ngoài đường phố nước ngoài. Các chuỗi frame liên tiếp, 2 frame cách nhau 0,5 giây.
- Công cụ: CVAT 3D, đối chiếu view 3D, Top / Side / Front và view camera; gán dạng **Track** (Trackbox, nội suy giữa các keyframe).
- **Label (8 class, đều là Cuboid 3D):**

  | Nhóm nhãn | Class | Phạm vi cần vẽ |
  |---|---|---|
  | Vehicle | `Car`, `Truck`, `Trailer`, `Bus`, `Construction_vehicle` | ≤ 50 m |
  | Vulnerable road user | `Pedestrian`, `Two_wheels` | ≤ 40 m |
  | Static object | `Barrier` | ≤ 30 m |

  Attribute: `Occluded`, `Outside`. Không tạo, đổi tên hoặc gộp class ngoài guideline.
- **Guideline:** [3D_Cuboid_Annotation_Guideline_V1.docx](../3D_Cuboid_Annotation_Guideline_V1.docx).
- **Phương pháp:** gán nhãn và review thủ công trên CVAT; dùng một số tool được chia sẻ trên Discord để làm nhanh hơn.

## Tóm tắt nhanh

| Task | Annotation | Review | Sửa theo review | Nghiệm thu |
|---|---|---|---|---|
| 601 — 3D Cuboid | ✅ 200/200 frame | 🟡 5/5 job đang review chéo | ⬜ Chờ kết quả review | ⬜ Chưa job nào ở stage `acceptance` |

## Thành viên và phân công

| Thành viên | Vị trí | Task 601 — 3D Cuboid |
|---|---|---|
| Hoàng Kim Chi (`2A202603172`) | Lead chung · Annotator · Reviewer | Annotate #2497; review #2499; tổng hợp báo cáo |
| Nguyễn Đức Anh (`2A202604049`) | Annotator · Reviewer | Annotate #2498; review #2497 |
| Đặng Trung Hiếu (`2A202603248`) | Annotator · Reviewer | Annotate #2499; review #2498 |
| Lê Quang Khải (`2A202603237`) | Annotator · Reviewer | Annotate #2500; review #2501 |
| Dương Quốc Huy (`2A202603311`) | Lead Task 601 · Annotator · Reviewer | Annotate #2501; review #2500; chia job, phân công review, giải đáp guideline, nghiệm thu |

> **Nguyên tắc phân công review:** reviewer được chia ngẫu nhiên, mỗi người review 1 job, không ai
> review job do chính mình gán. Assignee trên CVAT phải khớp với bảng trên.

## Công việc

**Quy ước:** ✅ xong **và đã qua review** · 🟡 đang review hoặc cần sửa/kiểm tra lại · ⛔ bị chặn ·
⬜ chưa bắt đầu.

### Task 601 — 3D Cuboid

| # | Nội dung công việc | Annotator | Reviewer | Tiến độ ghi nhận | Ghi chú |
|---|---|---|---|---|---|
| 1 | [Job 2497 — frame 0–39](https://cvat.edufun.ai/tasks/601/jobs/2497) | Hoàng Kim Chi | Nguyễn Đức Anh | 🟡 40/40 frame; đang review chéo |  |
| 2 | [Job 2498 — frame 40–79](https://cvat.edufun.ai/tasks/601/jobs/2498) | Nguyễn Đức Anh | Đặng Trung Hiếu | 🟡 40/40 frame; đang review chéo |  |
| 3 | [Job 2499 — frame 80–119](https://cvat.edufun.ai/tasks/601/jobs/2499) | Đặng Trung Hiếu | Hoàng Kim Chi | 🟡 40/40 frame; đang review chéo |  |
| 4 | [Job 2500 — frame 120–159](https://cvat.edufun.ai/tasks/601/jobs/2500) | Lê Quang Khải | Dương Quốc Huy | 🟡 40/40 frame; đang review chéo |  |
| 5 | [Job 2501 — frame 160–199](https://cvat.edufun.ai/tasks/601/jobs/2501) | Dương Quốc Huy | Lê Quang Khải | 🟡 40/40 frame; đang review chéo |  |

**Tổng Task 601:**
- 200/200 frame có annotation đã lưu (100%).
- __ issue mở, __ issue resolved.
- __/5 job ở stage `acceptance`.

### Tổng hợp theo thành viên

| Thành viên | 3D Cuboid (frame có annotation) | Đã nghiệm thu |
|---|---:|---:|
| Hoàng Kim Chi | 40/40 | _/40 |
| Nguyễn Đức Anh | 40/40 | _/40 |
| Đặng Trung Hiếu | 40/40 | _/40 |
| Lê Quang Khải | 40/40 | _/40 |
| Dương Quốc Huy | 40/40 | _/40 |
| **Tổng** | **200/200** | **_/200** |

## Giải đáp guideline

Bảng dưới tóm tắt quy tắc trong guideline để annotator tự kiểm và reviewer dùng làm căn cứ tạo issue.

| Nhóm lỗi thường gặp | Quy tắc áp dụng (Guideline 3D Cuboid V1) |
|---|---|
| Nhầm class | §2.1: `Car` là xe chở người (sedan, SUV, van/minivan chở người, taxi). Bán tải, van chở hàng, đầu kéo → `Truck`. Phần được kéo (rơ-moóc, container) → `Trailer`. Xe tải chở đất đá → `Truck`, không phải `Construction_vehicle`. `Two_wheels` gồm cả xe và người ngồi trên xe; người trên xe không gán `Pedestrian`. Mannequin, tượng không gán `Pedestrian`. |
| Bỏ sót hoặc vẽ thừa ngoài phạm vi | §2, §7: Vehicle ≤ 50 m, Pedestrian/Two_wheels ≤ 40 m, Barrier ≤ 30 m. |
| Cuboid quá rộng, hụt điểm, lơ lửng hoặc chìm | §3: mỗi object một cuboid, bao trọn điểm LiDAR (cả phần chìa ra và phần bị che suy luận được), không bao dư. Đáy box chạm mặt đường. Kiểm trên Top, Side, Front và 6 mặt. |
| Sai số kích thước | §3: sai số cho phép trên Top/Side/Front là ±5% với Vehicle, ±10% với Pedestrian, Two_wheels và Barrier. Khi điểm thưa, đối chiếu bảng kích thước tham chiếu §4.3. |
| Sai hướng (yaw) hoặc ngược 180° | §3, §7: mũi tên đỏ chỉ đầu xe hoặc hướng chuyển động; bật orientation trên CVAT. Barrier lấy hướng theo bề ngang. Yaw đổi mượt khi rẽ, không nhảy giữa các keyframe. |
| Kích thước thay đổi trong cùng track | §4.1: đo L×W×H tại keyframe gần LiDAR, dày điểm, ít bị che nhất, rồi khóa kích thước. Sai lệch tối đa ±5% mỗi chiều. Ngoại lệ: hình dạng thực sự đổi (mở cửa, bốc dỡ hàng, người ngồi/cúi, ghép/tháo rơ-moóc). |
| Nội suy lệch khỏi điểm | §4.1: đặt keyframe vẽ tay ở lúc xuất hiện, bắt đầu/giữa/kết thúc rẽ, dừng/chạy lại, trước và sau đoạn bị che, lúc rời phạm vi. Nội suy phần còn lại, tua kiểm từng keyframe; lệch thì thêm keyframe. |
| Vật thưa điểm | §3: thấy khoảng 15–20% thể tích cuboid thì vẽ. Ít hơn thì chỉ vẽ khi đủ cơ sở nội suy từ frame lân cận, không thì bỏ qua. |
| `Occluded` / `Outside` sai | §3.1: `Occluded` khi vật còn trong scene nhưng bị che một phần hoặc tạm thời. `Outside` khi vật rời phạm vi hoặc không còn suy luận được, kết thúc track. Không bật cùng lúc cả hai. |
| Track ID sai | §4.2: giữ ID khi di chuyển liên tục, đứng yên, bị che hoặc mất điểm tạm thời ≤ 6 keyframe (nội suy, giữ kích thước, bật `Occluded`). Bị che > 6 keyframe, rời phạm vi hoặc không chắc danh tính → kết thúc track cũ, tạo track mới. Không tái sử dụng track_id. |

**Case chưa rõ (§5):** không đoán. Nhóm majority voting trước, sau đó tạo issue gửi mentor theo
đúng loại: `UNCERTAIN_CLASS`, `UNCERTAIN_SCOPE`, `ATTRIBUTE_CHECK`, `UNCERTAIN_TRACK`,
`LOW_VISIBILITY`.

**Edge case / quyết định mới:** <!-- TODO: ghi P-xxx / QĐ-xxx nếu có, link tới
[problem-backlog.md](../problem-backlog.md) và [so-quyet-dinh.md](../so-quyet-dinh.md) -->

## Tổng kết

- **So với báo cáo giữa tuần ([tuan-03-1.md](tuan-03-1.md)):** nhóm đã tiếp nhận Task 601, tìm hiểu
  LiDAR, Point Cloud, hệ tọa độ 3D và quy trình 3D Cuboid trên CVAT. Đến cuối tuần đã xác nhận Lead
  Task 601 (Dương Quốc Huy), chia 5 job cho 5 thành viên và chia reviewer chéo.
- **Đã làm:**
  - Đọc guideline 3D Cuboid V1; Lead Task 601 chia mỗi thành viên 1 job (#2497–#2501).
  - Hoàn thành gán nhãn dạng Track 200/200 frame (5/5 job) với 8 class; gán thủ công trên CVAT, có
    dùng thêm một số tool chia sẻ trên Discord để làm nhanh hơn.
- **Đang làm:**
  - Review chéo 5/5 job theo bảng phân công (#2497 Đức Anh, #2498 Hiếu, #2499 Chi, #2500 Huy,
    #2501 Khải), kiểm theo tiêu chí §7 của guideline.
  - Sau review, annotator sửa theo issue; Lead Task 601 nghiệm thu khi review đạt.
- **Qua review lần đầu:** đang review chéo, chưa có kết quả.
- **Edge case mới / đã chốt:** chưa chốt. Hai case đang vướng ghi ở mục dưới, cần nhóm majority
  voting trước khi ghi vào `problem-backlog.md`.

## Vướng mắc

- **Xe tải kéo thùng / rơ-moóc:** chưa thống nhất nên vẽ **2 cuboid riêng** (`Truck` cho đầu kéo +
  `Trailer` cho phần thùng được kéo) hay **gộp thành 1 cuboid `Truck`**.
  - Guideline §2.1 xếp đầu kéo vào `Truck` và phần được kéo (rơ-moóc, sơ-mi rơ-moóc, container) vào
    `Trailer`; §3 yêu cầu mỗi object một cuboid; §4.1 có nhắc ngoại lệ "đầu kéo ghép/tháo rơ-moóc".
    Như vậy guideline nghiêng về tách 2 cuboid.
  - Nhóm vẫn khó phân biệt xe tải thùng liền (1 `Truck`) với đầu kéo + thùng kéo rời (`Truck` +
    `Trailer`) khi điểm LiDAR thưa hoặc chỗ nối bị che. Cần thống nhất để các job làm giống nhau.
- **`Occluded` và `Outside`:** chưa thống nhất khi nào giữ track và bật `Occluded`, khi nào chuyển
  `Outside` và kết thúc track, nhất là:
  - Vật bị che gần ngưỡng 6 keyframe (§3.1, §4.2: ≤ 6 giữ ID và bật `Occluded`; > 6 kết thúc track).
  - Vật đi ra gần ngưỡng khoảng cách (Vehicle 50 m, Pedestrian/Two_wheels 40 m, Barrier 30 m) nhưng vẫn
    còn điểm LiDAR.
  - Vật vừa bị che vừa rời phạm vi: guideline không cho bật cùng lúc `Occluded` và `Outside` (§6).
- Review chéo chưa xong nên chưa có số issue và chưa có job nào được nghiệm thu.

## Câu hỏi cho mentor

Hiện tại nhóm chưa có câu hỏi cụ thể cho mentor. Nếu sau khi review chéo và majority voting vẫn chưa
thống nhất được hai case ở mục Vướng mắc, nhóm sẽ tạo issue theo §5 (`UNCERTAIN_CLASS`,
`ATTRIBUTE_CHECK`) và gửi mentor.

## Kế hoạch tuần sau

- Hoàn tất annotation dạng Track cho 5 job (#2497–#2501) và review chéo theo bảng phân công.
- Annotator tự kiểm theo checklist §6 trước khi submit: đúng 8 class; cuboid bao trọn điểm, đáy chạm
  đất, mũi tên đỏ chỉ đầu xe; `Occluded`/`Outside` không cùng bật; kích thước khóa ±5%; track_id không
  tái sử dụng; kiểm tra lại toàn bộ 2 lần.
- Reviewer kiểm theo tiêu chí §7: taxonomy và độ đầy đủ, độ chính xác cuboid, heading/yaw, độ ổn
  định kích thước, track ID và nội suy, tính nhất quán giữa các thành viên.
- Annotator sửa theo issue; reviewer kiểm tra lại rồi mới đánh dấu resolved. Lead chỉ nghiệm thu khi
  review đạt và mọi tồn đọng đã xử lý.
- Case chưa rõ: majority voting, ghi vào `problem-backlog.md` kèm link job/frame và loại issue §5,
  gửi mentor. Quyết định đã chốt ghi vào `so-quyet-dinh.md`.
