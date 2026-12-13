# Hướng dẫn demo ALCE với mentor (bản web trên Google Cloud)

Trang demo: `https://alce.34.21.145.113.sslip.io` (trang Công việc ở `/work`). Hướng dẫn này viết theo code giao diện trên nhánh `dev` của Hiếu (`frontend/src/studio/pages`); tôi chưa mở được trang thật vì mạng của phiên chặn tên miền này, nên nhãn nút trên màn hình có thể lệch đôi chút.

## 0. Chuẩn bị trước buổi demo (5 phút)

1. Mở sẵn 3 tab: trang chủ **Lô ảnh** (`/`), trang **Công việc** (`/work`), và CVAT (đã đăng nhập).
2. Vào **Công việc**, nhìn góc phải trên:
   - "CVAT đã kết nối, có quyền ghi" → nút **Gửi sang CVAT** dùng được.
   - "CVAT đã kết nối, chỉ đọc" → nút bị khóa; nhờ Hiếu chạy backend với `--cvat-write`.
   - "Chưa kết nối CVAT" → báo Hiếu kiểm lại máy chủ.
3. Chuẩn bị 3–5 ảnh đường phố **1280 × 720** (JPG/PNG), ví dụ ảnh BDD100K có người đi bộ và xe. Ảnh kích thước khác vẫn chạy nhưng sẽ có cảnh báo.
4. Chạy thử trọn luồng một lần trước khi gặp mentor. Nếu đã có task cũ, đừng gửi trùng một lô.

**Lưu ý quan trọng:** nút **Gửi sang CVAT** nằm ở trang **kế hoạch lô ảnh**, không nằm ở trang tải một ảnh (**Phân tích ảnh**). Muốn chuyển sang CVAT thì tải ảnh ở trang **Lô ảnh**.

## 1. Kịch bản demo (khoảng 5 phút) và câu nói gợi ý

| Bước | Bấm gì | Nói gì |
|---|---|---|
| **1. Mở bài** (30 s) | Chưa bấm, để trang Lô ảnh | "Khi để YOLO gán trước, nhãn máy còn gần 39% lỗi. Vấn đề không phải có kiểm hay không, mà là kiểm ảnh nào kỹ, ảnh nào lướt. ALCE đoán lỗi nằm ở đâu và chọn cách kiểm cho từng ảnh, sao cho cả lô còn ≤ 5% lỗi với ít thời gian nhất." |
| **2. Tạo lô** (40 s) | Trang **Lô ảnh** → kéo ảnh vào ô "Kéo ảnh hoặc thư mục vào đây" (hoặc **Chọn ảnh**; hoặc **Dùng 10 ảnh mẫu** nếu muốn chắc chắn chạy được) → chờ "Đang phân tích…" | "Em tải một lô ảnh. Hệ thống chạy YOLO, rồi Head A đoán khung nào sai, Head B1/B2 đoán vùng nào có vật bị sót. Toàn bộ chạy trên CPU." |
| **3. Kế hoạch lô** (60 s) | Trang lô mở ra. Chọn mục tiêu **≤ 5%**, sau đó bấm thử **≤ 10%** và **≤ 2%** | "Ở mục tiêu 5%, lỗi dự kiến giảm từ X% xuống Y%, tổng thời gian Z giây mô phỏng. Phần lớn ảnh được đề xuất Chỉnh sửa, ảnh quá tệ thì Gán từ đầu. [Đổi mục tiêu] Đòi chất lượng cao hơn thì nhiều ảnh phải vẽ lại hơn và tốn thời gian hơn: đây là đánh đổi người quản lý dự án gán nhãn tự chọn." Chỉ vào phần **So với cách xử lý khác**: "So với một cách kiểm chung cho mọi ảnh, ALCE rẻ hơn mà lỗi còn ít hơn." |
| **4. Soi một ảnh** (60 s) | Bấm vào một ảnh trong lưới → trang phân tích. Bật **Vùng nghi thiếu**, phóng to vào ô đánh số | "Các ô đánh số là vùng nghi có vật bị sót, người gán nhãn soi đúng chỗ đó thay vì quét cả ảnh. Bên phải: lỗi dự đoán theo loại (thiếu đối tượng, lệch khung, box thừa, sai lớp) và so sánh dùng nhãn AI với gán từ đầu. Ảnh này ALCE đề xuất Chỉnh sửa vì sửa rẻ hơn vẽ lại." Nếu có ảnh được đề xuất **Gán từ đầu**, mở thêm ảnh đó. |
| **5. Gửi sang CVAT** (40 s) | Quay lại trang lô → bấm **Gửi sang CVAT** (nút đổi thành "Đã gửi sang CVAT"). Dòng "Task CVAT" hiện số task, ví dụ "#97 Chỉnh sửa, n ảnh · #98 Gán từ đầu, m ảnh" | "Một nút bấm là tạo task trên CVAT, chia theo quyết định. ALCE chỉ ghi vào project sandbox, token nằm ở máy chủ, không ra trình duyệt." |
| **6. Mở CVAT** (40 s) | Trang **Công việc** → **Đồng bộ từ CVAT** → **Mở trong CVAT** ở task Chỉnh sửa → mở job | "Task Chỉnh sửa có sẵn khung của máy và các ô `alce_check_region` là vùng cần soi. Task Gán từ đầu chỉ có ảnh. Người gán nhãn làm xong, em bấm **Xuất nhãn** ở trang lô để lấy nhãn cuối; các ô vùng nghi sót bị loại khỏi nhãn cuối." |
| **7. Kết quả nghiên cứu** (40 s) | Trang **Nghiên cứu** | "Trên 10.000 ảnh kiểm tra, mục tiêu 5%: ALCE 169,8 giây/ảnh, lỗi 4,53%; một cách kiểm cố định 183,2 giây, lỗi 4,84%. Nhanh hơn 7%, và 11–17% ở hai mục tiêu còn lại. Thanh đứt nét là trường hợp biết trước đáp án, ALCE mới lấy được khoảng 30% phần tiết kiệm tối đa." |

## 2. Câu mentor có thể hỏi và cách trả lời

| Câu hỏi | Trả lời gợi ý |
|---|---|
| "Giây này là đo thật à?" | "Không ạ, là **giây mô phỏng**: tính từ nhãn chuẩn và đơn giá thao tác lấy theo các paper đo thời gian gán nhãn (vẽ một khung khoảng 7–25 s, xác nhận khoảng 1,6 s). Bước tiếp theo là đo thật trên CVAT." |
| "Mục tiêu 5% có đúng cho từng ảnh không?" | "Đúng cho **cả lô**. Vẫn có khoảng 10% số ảnh còn trên 10% lỗi. Đảm bảo theo từng ảnh là hướng phát triển." |
| "Sao không tự động bỏ qua ảnh tốt (không cho người xem)?" | "Nhóm đã thử: ngay 50 ảnh an toàn nhất vẫn còn khoảng 10% có lỗi, chưa đủ tin cậy. Nên ALCE luôn cho người kiểm, chỉ chọn kiểm kỹ hay lướt. Duyệt nhanh chỉ chiếm 0,1% ở mục tiêu 5%." |
| "Mô hình học có hơn dùng thẳng độ tin cậy của YOLO không?" | **Câu khó, trả lời thật.** Trên estimator_val, bản "rẻ toàn bộ" (chỉ dùng độ tin cậy YOLO, không học) ở mục tiêu 5% tốn 167,7 s so với 169,1 s của bản khóa; ở 10% là 105,5 s so với 101,3 s; ở 2% là 239,9 s so với 237,5 s. "Phần lợi lớn nhất đến từ việc **chọn cách kiểm theo từng ảnh** với ràng buộc chất lượng; head học giúp rõ hơn ở mục tiêu 10% và 2%. Khi thay bằng thông tin đúng tuyệt đối, chi phí giảm thêm tới khoảng 23 s, nên đoán lỗi chính xác hơn sẽ còn lợi." (Nguồn: `docs/V5_REVIEW_FINDINGS.md`, bảng workload trên estimator_val.) |
| "final_test có sạch không?" | "Đã dùng hai lần (P5 rồi V5-QC), nhóm ghi rõ trong báo cáo. Kết quả trên estimator_val gần như trùng (169,1 s so với 169,8 s), nên không có dấu hiệu khớp quá với tập test." |
| "Sao không dùng DINOv3 hay mô hình ngôn ngữ thị giác?" | "Đã thử, không hơn đặc trưng thủ công từ YOLO, mà chậm và cần GPU. Bản cuối chạy được trên CPU." |
| "Vì sao người đi bộ trọng số 1,5?" | "Với xe tự lái, bỏ sót người nguy hiểm hơn bỏ sót biển báo (Philion và cộng sự, CVPR 2020). 1,5 là giả định, có kiểm độ nhạy với 1,25 và 2,0." |
| "Ảnh không phải BDD thì sao?" | "Mô hình chỉ học trên BDD100K (1280 × 720). Ảnh khác kích thước vẫn chạy nhưng có cảnh báo; kết quả chưa được kiểm chứng ngoài BDD." |

## 3. Nếu có sự cố khi demo

- **Nút Gửi sang CVAT bị mờ:** di chuột lên nút để xem lý do ("CVAT chưa kết nối" hoặc "chỉ đọc"). Chuyển sang cho xem task đã tạo sẵn ở trang **Công việc** (#95, #96) rồi mở trong CVAT.
- **Phân tích lâu:** dùng **Dùng 10 ảnh mẫu** thay vì ảnh tự tải.
- **CVAT không mở:** dùng ảnh chụp trong slide 5 (trang phân tích ảnh, kế hoạch lô, công việc).

## 4. Kết quả kiểm tra trang demo thật (13/12/2026, 10:30 UTC)

- **Máy chủ:** chạy bình thường trên CPU, đúng protocol `v5-qc-protocol-1`, 24 file mô hình đã kiểm hash.
- **CVAT:** đã kết nối, **có quyền ghi** (CVAT 2.74.1, project `alce-sandbox-SIMULATED`, id 1). Hiện có 1 task (#2, Chỉnh sửa, từ "Lô 1 ảnh").
- **Ảnh mẫu BDD trên máy chủ bị lỗi:** mở các ảnh mẫu (ví dụ `c4528c24-144b8340`) trả lỗi 500, nên nút **Dùng 10 ảnh mẫu** và mục ảnh tiêu biểu nhiều khả năng không chạy. **Đừng dùng khi demo**; hãy tải ảnh lên.
- **Hai lô "Lô 1 ảnh" cũ** dùng ảnh 960 × 640 (có cảnh báo sai kích thước, 58 khung, 605 s). Không nên demo bằng lô này.
- **Đã tạo sẵn lô "Lô demo 5 ảnh BDD"** (5 ảnh 1280 × 720 trong `tests/fixtures/bdd/images` của repo, chưa gửi sang CVAT):

| Ảnh (thứ tự trong lô) | Tệp | Quyết định | Cách kiểm | Thời gian · lỗi dự đoán |
|---|---|---|---|---|
| 1 · đường đông 43 vật (ảnh A của slide 2) | `b7a8e795-06d17ead.jpg` | Chỉnh sửa | **dẫn hướng 10 vùng**, 8 vùng nghi sót | 374 s · 4,9% |
| 2 · 4 xe gần (ảnh B của slide 2) | `bfef4a55-c2edf3fa.jpg` | Chỉnh sửa | duyệt đều, 2 s/khung | 179 s · 2,1% |
| 3 · ban đêm | `ba087e53-ef362be0.jpg` | **Gán từ đầu** | quét 90 s, vẽ mọi vật | 206 s · 2,5% |
| 4 · trời mưa | `bf2fac72-133aa7bd.jpg` | Chỉnh sửa | duyệt đều | 140 s · 5,1% |
| 5 · ban đêm | `c64d742b-b58c8bc3.jpg` | Chỉnh sửa | dẫn hướng 3 vùng | 123 s · 3,9% |

Cả lô ở mục tiêu 5%: lỗi **33,0% → 3,9%**, tổng **1.022 s** (204 s/ảnh). So với một cách kiểm cho mọi ảnh: 1.040 s, lỗi 5,2%. Gán từ đầu toàn bộ: 1.583 s, lỗi 2,0%.

**Gợi ý luồng demo với lô này:** mở lô → đọc "33% → 3,9%, rẻ hơn mà lỗi ít hơn cách cố định" → mở **ảnh 1** (bật Vùng nghi thiếu, thấy 8 vùng đánh số) → mở **ảnh 3** (Gán từ đầu: ảnh đêm, nhãn máy sót nhiều) → bấm **Gửi sang CVAT** (tạo 2 task: Chỉnh sửa 4 ảnh, Gán từ đầu 1 ảnh) → **Công việc** → **Mở trong CVAT**.

## 5. CVAT: kiểm tra và cách dùng khi demo

**Kiểm tra (13/12, chỉ đọc):** CVAT `https://cvat.34.21.145.113.sslip.io` đăng nhập được; project `alce-sandbox-SIMULATED` (id 1) có đủ 10 lớp BDD cộng `alce_check_region` (vùng nghi sót) và `alce_guidance` (thẻ hướng dẫn). Task #2 (Chỉnh sửa, lô cũ 1 ảnh) có 58 khung máy và 1 thẻ hướng dẫn; job #2 đang "new", chưa giao ai.

**Trong một task ALCE có gì:**
- Khung nhãn máy (pedestrian, car…), mỗi khung có thuộc tính `alce_flag` (khung bị đánh dấu nghi sai hay không) và `alce_error_probability` (xác suất sai).
- Ô `alce_check_region` (chỉ ở ảnh "dẫn hướng vùng"): vùng nghi có vật bị sót, cần soi.
- Thẻ `alce_guidance` cho cả ảnh: quyết định, cách kiểm ("Duyệt đều: tìm vật thiếu khoảng 120 s, kiểm 2 s/box"), thời gian và lỗi dự đoán, mục tiêu.
- Task Gán từ đầu: chỉ có ảnh, không có khung.

**Các bước trong CVAT (khoảng 1 phút khi demo):**
1. Đăng nhập → **Projects** → `alce-sandbox-SIMULATED` → chọn task (tên dạng `alce-v5qc-<mã lô>-correction-t0.05-...`) → bấm **Job #...** để mở trình gán nhãn.
2. Bên phải là danh sách đối tượng: bấm một khung để xem `alce_flag` và `alce_error_probability`; thẻ `alce_guidance` nằm ở phần tag của ảnh.
3. Sửa nhãn: kéo góc khung để chỉnh, phím **N** để vẽ khung mới (chọn lớp trước), **Delete** để xóa, đổi lớp trong danh sách đối tượng. Soi trong các ô `alce_check_region` để tìm vật bị sót.
4. **Ctrl+S** để lưu. Xong thì Menu → **Finish the job** (hoặc đổi state sang completed).
5. Quay lại ALCE, trang lô → **Xuất nhãn**: nhãn cuối được tải về, các ô `alce_check_region` và thuộc tính `alce_*` bị loại.

Khi demo chỉ cần bước 1–3 (mở job, chỉ vào thẻ hướng dẫn, ô vùng nghi sót, sửa thử một khung). Không cần hoàn tất job.
