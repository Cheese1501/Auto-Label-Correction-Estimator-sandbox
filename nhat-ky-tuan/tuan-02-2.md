# Nhật ký tuần 02 · 16/11/2026 – 22/11/2026

*Báo cáo cuối tuần tổng hợp – Nhóm A-002 · Task 355 Human Pose & Task 427 Face Landmark*

**Lead chung:** Hoàng Kim Chi (`2A202603172`)

**Lead từng task:** Đặng Trung Hiếu (`2A202603248`) — Task 355 Human Pose; Lê Quang Khải
(`2A202603237`) — Task 427 Face Landmark.


**Dữ liệu / task CVAT:**
- [Task 355 — Human Pose](https://cvat.edufun.ai/tasks/355): 5 job × 30 ảnh = 150 ảnh (50 ảnh có
  pre-label, 100 ảnh gốc). Ảnh 960×540 chụp người lái trong cabin. Dùng label `person` với 17 keypoint
  (HumanPose-17).
- [Task 427 — Face Landmark (W2-FACE-G1-T1)](https://cvat.edufun.ai/tasks/427): 5 job × 30 frame =
  150 frame, đánh số 0–149 (50 có pre-label, 100 ảnh gốc). Dùng 7 skeleton với tổng 50 keypoint:
  `longmaytrai` (0–4), `longmayphai` (5–9), `songmui` (10–13), `mattrai` (14–21), `matphai` (22–29),
  `moingoai` (30–41), `moitrong` (42–49).
- Cả hai task chỉ gán nhãn người lái, không tạo label hoặc attribute mới. Trái/phải tính theo ảnh.
- **Phương pháp:** gán nhãn và review thủ công trên CVAT; **không xây dựng, sử dụng tool tự động trong tuần này**.

## Tóm tắt nhanh

| Task | Annotation | Review | Sửa theo review | Nghiệm thu |
|---|---|---|---|---|
| 355 — Human Pose | ✅ 150/150 ảnh | ✅ 5/5 job | ✅ Đã sửa hết | ✅ 5/5 job; **task hoàn tất** |
| 427 — Face Landmark | 🟡 142/150 frame có shape lưu | 🟡 Có nhận xét lưu ở 3/5 job | 🟡 54 issue mở, 0 resolved | ⬜ Chưa job nào ở stage `acceptance` |

## Thành viên và phân công

| Thành viên | Vị trí | Task 355 — Pose | Task 427 — Face |
|---|---|---|---|
| Hoàng Kim Chi (`2A202603172`) | Lead chung · Annotator · Reviewer | Annotate #1386; review #1388, #1390 | Annotate #1743; review #1744; tổng hợp tiến độ nhóm |
| Nguyễn Đức Anh (`2A202604049`) | Annotator · Reviewer | Annotate #1387; review #1389 | Annotate #1744; review #1745 |
| Đặng Trung Hiếu (`2A202603248`) | Lead Task 355 · Annotator · Reviewer | Annotate #1388; chia job, phân công review, giải đáp guideline, chốt Issues | Annotate #1745; review #1746 |
| Lê Quang Khải (`2A202603237`) | Lead Task 427 · Annotator · Reviewer | Annotate #1389; review #1387 | Annotate #1746; review #1747; điều phối sửa lỗi, thống nhất guideline, kiểm tra trước nghiệm thu |
| Dương Quốc Huy (`2A202603311`) | Annotator · Reviewer | Annotate #1390; review #1386 | Annotate #1747; review #1743 |

> **Nguyên tắc phân công review:** không ai review job do chính mình gán.
> - **Task 355:** Lead không review trong task mình lead, nên 5 job chia cho 4 reviewer (Chi nhận 2 job).
> - **Task 427:** mỗi người review 1 job, kể cả Lead. Assignee trên CVAT khớp với bảng trên.

## Công việc

**Quy ước:** ✅ xong **và đã qua review** · 🟡 đang review hoặc cần sửa/kiểm tra lại · ⛔ bị chặn ·
⬜ chưa bắt đầu.

### Task 355 — Human Pose

| # | Nội dung công việc | Annotator | Reviewer | Hoàn thành | Ghi chú |
|---|---|---|---|---|---|
| 1 | [Job 1386 — 30 ảnh](https://cvat.edufun.ai/tasks/355/jobs/1386) | Hoàng Kim Chi | Dương Quốc Huy | ✅ 30/30 | Đã review, sửa hết, nghiệm thu |
| 2 | [Job 1387 — 30 ảnh](https://cvat.edufun.ai/tasks/355/jobs/1387) | Nguyễn Đức Anh | Lê Quang Khải | ✅ 30/30 | Đã review, sửa hết, nghiệm thu |
| 3 | [Job 1388 — 30 ảnh](https://cvat.edufun.ai/tasks/355/jobs/1388) | Đặng Trung Hiếu | Hoàng Kim Chi | ✅ 30/30 | Đã review, sửa hết, nghiệm thu |
| 4 | [Job 1389 — 30 ảnh](https://cvat.edufun.ai/tasks/355/jobs/1389) | Lê Quang Khải | Nguyễn Đức Anh | ✅ 30/30 | Đã review, sửa hết, nghiệm thu |
| 5 | [Job 1390 — 30 ảnh](https://cvat.edufun.ai/tasks/355/jobs/1390) | Dương Quốc Huy | Hoàng Kim Chi | ✅ 30/30 | Đã review, sửa hết, nghiệm thu |

**Tổng Task 355:** 150/150 ảnh (100%). 5/5 job đã xong annotation, đã review, đã sửa theo review và
đã được Lead nghiệm thu.

### Task 427 — Face Landmark

Cột "frame có annotation" chỉ cho biết frame có ít nhất một shape được lưu. Con số này không có nghĩa
frame đã đủ 7 skeleton, đủ 50 điểm hay đạt chất lượng.

| # | Nội dung công việc | Annotator | Reviewer | Tiến độ ghi nhận | Ghi chú |
|---|---|---|---|---|---|
| 1 | [Job 1743 — frame 0–29](https://cvat.edufun.ai/tasks/427/jobs/1743) | Hoàng Kim Chi | Dương Quốc Huy | 🟡 `validation / in progress`; 30/30 frame có annotation | 6 issue mở trên 5 frame; cần rà vị trí và trạng thái keypoint |
| 2 | [Job 1744 — frame 30–59](https://cvat.edufun.ai/tasks/427/jobs/1744) | Nguyễn Đức Anh | Hoàng Kim Chi | 🟡 `validation / completed`; 22/30 frame có annotation | 34 issue mở trên 29 frame; cần bổ sung và chỉnh nhãn, chưa đủ căn cứ nghiệm thu |
| 3 | [Job 1745 — frame 60–89](https://cvat.edufun.ai/tasks/427/jobs/1745) | Đặng Trung Hiếu | Nguyễn Đức Anh | 🟡 `validation / new`; 30/30 frame có annotation | Chưa có issue/comment; cần xác nhận review và rà nhãn trùng ở frame 70 |
| 4 | [Job 1746 — frame 90–119](https://cvat.edufun.ai/tasks/427/jobs/1746) | Lê Quang Khải | Đặng Trung Hiếu | 🟡 `validation / new`; 30/30 frame có annotation | 14 issue mở trên 10 frame, dù state vẫn `new` |
| 5 | [Job 1747 — frame 120–149](https://cvat.edufun.ai/tasks/427/jobs/1747) | Dương Quốc Huy | Lê Quang Khải | 🟡 `validation / in progress`; 30/30 frame có annotation | Chưa có issue/comment; frame 131, 136, 142 còn nhãn trùng hoặc thiếu |

**Tổng Task 427:**
- 142/150 frame có annotation đã lưu (94,7% độ phủ shape).
- **54 issue mở, 0 issue resolved**, nằm trên 44 frame. Đây là số issue, chưa phải số lỗi đã được Lead
  xác nhận.
- 1/5 job đặt state `completed` (#1744) nhưng vẫn còn issue mở.
- Chưa có job nào ở stage `acceptance`.

### Tổng hợp theo thành viên

| Thành viên | Pose (đã nghiệm thu) | Face (frame có annotation) |
|---|---:|---:|
| Hoàng Kim Chi | 30/30 | 30/30 |
| Nguyễn Đức Anh | 30/30 | 22/30 |
| Đặng Trung Hiếu | 30/30 | 30/30 |
| Lê Quang Khải | 30/30 | 30/30 |
| Dương Quốc Huy | 30/30 | 30/30 |
| **Tổng** | **150/150** | **142/150** |

## Giải đáp guideline

### Task 355 — Human Pose (Lead: Hiếu)

| Lỗi | Quy tắc áp dụng (Guideline HumanPose-17) |
|---|---|
| Keypoint đặt sai vị trí | §2: đặt tại **tâm khớp**, không đặt ở mép. Ví dụ: chóp mũi kể cả khi mặt nghiêng; ống tai, không đặt ở dái tai; cổ tay ở nếp gấp, không đặt lên vành vô-lăng; háng là tâm khớp, không phải cạp quần. Sai số cho phép là ±5 px với điểm Visible và ±20 px với điểm Occluded. |
| Chưa đánh trạng thái keypoint | §3: điểm nào cũng phải có trạng thái. **Visible** khi thấy trực tiếp. **Occluded = 1** khi bị che nhưng suy ra được vị trí. **Outside = 1** khi điểm nằm ngoài khung hoặc không suy ra được. Không dùng Hidden thay Outside. |

Cả hai lỗi đã được sửa theo review. Task này không có edge case cần majority voting hoặc phải đẩy lên
mentor.

### Task 427 — Face Landmark (Lead: Khải)

Bảng dưới đây đối chiếu nhận xét của thành viên với guideline, làm căn cứ sửa và review lại. Chưa có
issue nào được chốt hoặc sửa xong.

| Nhóm lỗi / nhận xét thực tế | Quy tắc áp dụng (Guideline Facial Landmark-50) |
|---|---|
| Keypoint mắt, mày, môi chưa bám đường biên (#1744 frame 30, issue #14986–#14989 và các frame sau) | §2.1: mắt bám bờ mi; lông mày bám bờ trên, giữa lông và da trán; môi ngoài bám ranh giới môi đỏ với da; môi trong bám mép trong, nằm trong contour môi ngoài. Không đặt điểm vào giữa đám lông hoặc lên vật che. |
| Visible/Occluded chưa phù hợp (#1743 frame 3, 16; #1746 frame 94, 98, 110) | §3: Visible khi thấy trực tiếp; Occluded khi bị che nhưng còn căn cứ ước lượng; Outside khi ngoài ảnh hoặc không còn căn cứ. Quyết định theo từng điểm. |
| Thiếu skeleton hoặc chưa lưu annotation (#1744 frame 33, 48, 52) | §2, §3, §6: frame có mặt người lái phải đủ 7 skeleton và 50 điểm. Phần không xác định được thì dùng Outside, không bỏ nhóm nhãn. Frame không có mặt thì không cần label (§4). |
| Ngưỡng che khuất chưa thống nhất (#1746 frame 96–98) | §3.1: lông mày thấy từ 3/5 điểm vẫn đặt đủ 5 điểm, phần bị che chọn Occluded. Áp dụng tương tự: mắt từ 4/8, môi ngoài từ 6/12, môi trong từ 4/8, sống mũi từ 2/4. Dưới ngưỡng vẫn đặt đủ nếu có đủ bằng chứng; nếu không thì Outside cả skeleton. |
| Sống mũi sai vị trí (#1746 frame 95, 98; #1744 frame 40) | §2.1: 4 điểm chia đều dọc sống mũi. Điểm 10 ở đỉnh sống mũi, điểm 13 ở chân sống mũi phía trên lỗ mũi, chưa chạm chóp mũi. |
| Ảnh tối hoặc bị che (#1744 frame 36, 38–40, 46) | §3–§4: được chỉnh brightness/contrast/gamma để quan sát, nhưng trạng thái điểm phải dựa trên bằng chứng. Tăng sáng không tự chứng minh vị trí điểm. |
| Nhầm, trùng hoặc thiếu nhóm nhãn (#1747 frame 131, 136, 142) | §2, §7: đúng tên label, đủ từng nhóm, đúng ID 0–49, trái/phải theo ảnh. Đủ số lượng skeleton vẫn chưa đạt nếu có nhóm trùng mà nhóm khác bị thiếu. |

**Nhận xét cần Lead Task 427 làm rõ trước khi chốt:**
- Các câu như "không thấy không phải đánh" (#1746 frame 91, #14044) hay "không đánh nha" (frame 92,
  #14050) không có nghĩa là xóa skeleton bị che. Cần xác nhận ý reviewer là chọn Outside hay chỉnh trạng
  thái từng điểm.
- Câu "lông mày thấy đủ điểm mới đánh" (#1746 frame 96, #14080) cần sửa lại theo đúng ngưỡng 3/5 ở §3.1.
- Ảnh nhắm mắt hoặc đóng miệng vẫn cần đủ contour mắt và môi trong theo §4; các cặp điểm được phép nằm
  sát hoặc trùng nhau.
- Một số comment quá ngắn ("cái gì hay thế", "complete", "can u guess?") chưa nói rõ điểm nào sai và cần
  sửa gì. Reviewer cần bổ sung label/point ID, vị trí hoặc trạng thái cần sửa.

### Kiểm tra cấu trúc dữ liệu Task 427 (ngoài 54 issue)

Cần mở ảnh đối chiếu trước khi sửa. Các mục này chưa được tạo issue trên CVAT.

| Job / frame | Dữ liệu hiện tại | Việc cần kiểm tra |
|---|---|---|
| #1743 / 9 | 6 skeleton, 45 điểm; thiếu `longmayphai` | Bổ sung nhóm và trạng thái |
| #1744 / 33, 34, 47, 48, 52, 53, 58, 59 | Chưa có shape lưu | Xác định có mặt người lái không, nếu có thì hoàn thiện |
| #1744 / 39, 40, 44, 46, 56 | Chỉ có 3–6 skeleton/frame | Rà nhóm còn thiếu; frame 44 chưa có issue nào |
| #1745 / 70 | 9 skeleton, 70 điểm; `moingoai` và `moitrong` mỗi nhóm xuất hiện 2 lần | Xác định bản trùng |
| #1746 / 117 | 9 skeleton, 56 điểm; trùng nhóm mày/sống mũi, thiếu `moitrong` | Sửa taxonomy và bổ sung cho đủ |
| #1747 / 131 | Hai `matphai`, không có `mattrai` | Sửa nhóm và bộ ID |
| #1747 / 136 | Hai `longmaytrai`, không có `longmayphai` | Sửa nhóm và bộ ID |
| #1747 / 142 | 5 skeleton, 37 điểm; thiếu `longmayphai`, `matphai` | Bổ sung hai nhóm |

**Edge case / quyết định mới (cả hai task):** chưa có majority voting hoặc quyết định của mentor;
chưa tạo mục mới trong [problem-backlog.md](../problem-backlog.md) hay
[so-quyet-dinh.md](../so-quyet-dinh.md). Câu hỏi của reviewer Task 427 chưa được coi là quyết định
guideline đã chốt.

## Tổng kết

- **Task 355 — Human Pose: hoàn tất.** 150/150 ảnh đã gán, đã review, đã sửa theo review và đã được
  nghiệm thu. Lỗi thường gặp là keypoint đặt sai vị trí và thiếu trạng thái keypoint; cả hai đã sửa.
- **Task 427 — Face Landmark: chưa hoàn tất.**
  - 142/150 frame có annotation; một số frame còn thiếu hoặc trùng nhóm.
  - Có nhận xét review lưu ở 3/5 job; #1745 và #1747 chưa có issue/comment.
  - 54 issue vẫn mở; chưa job nào được nghiệm thu.
  - Cần ưu tiên: vị trí điểm trên bờ mi, mày, môi, sống mũi; trạng thái Visible/Occluded/Outside;
    skeleton thiếu hoặc trùng; nhận xét review phải rõ và khớp guideline.

## Vướng mắc

- **Task 355:** không có vướng mắc.
- **Task 427:**
  - #1744 đặt review `completed` trong khi còn 34 issue mở và 8 frame chưa có shape.
  - #1746 đã có 14 issue nhưng state vẫn là `new`, chưa phản ánh đúng hoạt động review.
  - Một số comment chưa rõ cách sửa, hoặc có thể bị hiểu khác guideline (phần bị che, ngưỡng thấy điểm).
  - #1745 và #1747 chưa có nội dung review lưu trên CVAT.

## Kế hoạch tuần sau

**Task 355**
- Task đã hoàn tất, sẵn sàng nhận task mới.
- Rút kinh nghiệm: tự kiểm theo checklist §6 trước khi submit (đủ 17 điểm, điểm nào cũng có trạng thái,
  R/L đúng, kiểm tra 2 lần).

**Task 427**
- **Đức Anh:** hoàn thiện #1744 theo 34 issue và các frame còn thiếu. **Chi** kiểm tra lại trước khi
  xác nhận đạt.
- **Chi:** xử lý phản hồi ở #1743. **Huy:** kiểm tra lại 6 issue và nhóm thiếu ở frame 9.
- **Khải:** đối chiếu 14 issue của #1746 với guideline, trao đổi lại các nhận xét chưa rõ với Hiếu,
  rà frame 117.
- **Đức Anh:** hoàn tất review #1745, chú ý frame 70. **Khải:** hoàn tất review #1747, chú ý frame 131,
  136, 142.
- Reviewer bổ sung mô tả cụ thể cho issue chưa rõ, kiểm tra lại sau khi sửa rồi mới đánh dấu resolved.
  Case chưa đủ căn cứ thì đưa nhóm hoặc mentor thống nhất theo §5.
- Annotator tự kiểm đủ 7 skeleton/50 điểm, trạng thái từng điểm, trái/phải và topology theo §6. Lead chỉ
  nghiệm thu khi review đạt và mọi tồn đọng đã xử lý.
