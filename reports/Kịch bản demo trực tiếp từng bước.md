# Kịch bản demo trực tiếp ALCE · từng bước, vừa bấm vừa nói

Dùng với web `https://alce.34.21.145.113.sslip.io` và CVAT `https://cvat.34.21.145.113.sslip.io` (đã kiểm ngày 13/12/2026). Tổng khoảng 6–7 phút. Cột "Màn hình" mô tả cái bạn sẽ thấy; số trong ngoặc là số thật lấy từ máy chủ lúc kiểm, có thể lệch nhẹ.

## A. Chuẩn bị (làm trước 10 phút)

1. Mở trình duyệt, đăng nhập web ALCE và CVAT một lần để trình duyệt nhớ mật khẩu.
2. Mở sẵn 3 tab theo thứ tự:
   - Tab 1: `https://alce.34.21.145.113.sslip.io/` (trang **Lô ảnh**).
   - Tab 2: `https://alce.34.21.145.113.sslip.io/work` (trang **Công việc**).
   - Tab 3: `https://cvat.34.21.145.113.sslip.io/tasks/3` (task Chỉnh sửa của lô demo).
3. Chép 3 ảnh BDD chưa dùng ra Desktop để tải lên trực tiếp (trong repo `tests/fixtures/bdd/images/`), ví dụ:
   - `c9736046-d8b9fd11.jpg` (ban ngày, mưa)
   - `c1f279ae-67dfd217.jpg` (ban đêm, sương mù)
   - `b37c5be2-b9164b91.jpg` (ban ngày, tuyết)
4. Phóng to trình duyệt 110–125% (Ctrl +) để mentor nhìn rõ chữ.
5. **Không bấm "Dùng 10 ảnh mẫu"** (ảnh mẫu trên máy chủ đang lỗi).

## B. Demo

### Bước 1 · Mở đầu (30 giây) · Tab 1, chưa bấm gì

**Nói:**
> "Em demo ALCE, công cụ giúp người gán nhãn quyết định nên kiểm nhãn máy kỹ đến đâu cho từng ảnh. Bối cảnh: YOLO gán trước cho ảnh xe tự lái, nhưng nếu không kiểm, nhãn máy còn khoảng 39% lỗi. Câu hỏi không phải có kiểm hay không, mà là ảnh nào kiểm kỹ, ảnh nào lướt, ảnh nào nên vẽ lại, để cả lô đạt chất lượng với ít thời gian nhất."

### Bước 2 · Tải lô mới trực tiếp (45 giây) · Tab 1

**Bấm:** kéo 3 ảnh từ Desktop vào ô **"Kéo ảnh hoặc thư mục vào đây"** (hoặc bấm **Chọn ảnh**, chọn 3 ảnh, Open).

**Màn hình:** nút đổi thành "Đang phân tích…" khoảng 3–5 giây, rồi tự mở trang kế hoạch của lô mới.

**Nói trong lúc chờ:**
> "Với mỗi ảnh, hệ thống chạy YOLO để có nhãn máy, rồi hai bộ ước lượng chạy: Head A đoán từng khung máy vẽ có sai không, Head B đoán vùng nào trong ảnh có vật bị máy bỏ sót. Tất cả chạy trên CPU, vài giây một ảnh."

### Bước 3 · Đọc kế hoạch lô (45 giây) · trang lô vừa mở

**Bấm:** kiểm nút mục tiêu ở góc phải trên đang chọn **≤ 5%**.

**Màn hình (từ trái sang):** "Lỗi nhãn" X% → Y%, "Công sức dự kiến" Z s, thanh "Quyết định" chia Chỉnh sửa / Gán từ đầu; bên dưới là "So với cách xử lý khác" và lưới ảnh.

**Nói (đọc đúng số trên màn hình):**
> "Lô 3 ảnh này, nhãn máy ban đầu có X% lỗi. Với mục tiêu cả lô còn không quá 5%, ALCE đề xuất cách kiểm cho từng ảnh, lỗi dự kiến còn Y%, tổng Z giây. [Chỉ phần So với cách xử lý khác] Nếu dùng một cách kiểm chung cho mọi ảnh thì tốn hơn; nếu vẽ lại toàn bộ thì tốn hơn nhiều. Các con số là giây mô phỏng, không phải thời gian đo trên người."

### Bước 4 · Gửi sang CVAT trực tiếp (30 giây) · trang lô

**Bấm:** nút **Gửi sang CVAT** (góc phải trên, màu xanh).

**Màn hình:** nút quay khoảng 10–15 giây rồi đổi thành **"Đã gửi sang CVAT"**; dòng "Task CVAT" dưới tiêu đề hiện mã task mới (ví dụ #5 Chỉnh sửa, n ảnh).

**Nói:**
> "Một nút bấm, ALCE tạo task trên CVAT, chia sẵn theo quyết định: ảnh cần sửa vào một task, ảnh cần vẽ lại vào task khác. ALCE chỉ được ghi vào project sandbox; token CVAT nằm trên máy chủ, không lộ ra trình duyệt."

Nếu nút bị mờ: di chuột lên nút đọc lý do, rồi nói "lô này em đã gửi trước" và chuyển sang Bước 5.

### Bước 5 · Lô demo chuẩn bị sẵn (45 giây) · Tab 1, trang Lô ảnh

**Bấm:** biểu tượng **Lô ảnh** ở thanh trái → chọn **"Lô demo 5 ảnh BDD"**.

**Màn hình:** lỗi **33,0% → 3,9%**, công sức **1.022 s**, Chỉnh sửa 4, Gán từ đầu 1. Phần so sánh: một cách cho mọi ảnh 1.040 s và lỗi 5,2%; gán từ đầu toàn bộ 1.583 s và lỗi 2,0%.

**Nói:**
> "Đây là lô 5 ảnh BDD em chuẩn bị, có cả ảnh đông, ảnh đêm, ảnh mưa. Lỗi giảm từ 33% xuống 3,9%. Điểm quan trọng: so với dùng một cách kiểm chung cho mọi ảnh, ALCE vừa nhanh hơn, vừa ít lỗi hơn, 3,9% so với 5,2%. Vì nó kiểm kỹ đúng ảnh khó và lướt ảnh dễ."

### Bước 6 · Soi ảnh đường đông (75 giây) · bấm ảnh đầu tiên trong lưới (374 s)

**Bấm:** ảnh có nhãn **374 s** → trang phân tích mở ra.

**Màn hình:** ảnh lớn với khung vàng (nhãn máy); bên phải: quyết định **Chỉnh sửa**, "Lỗi ban đầu", các dòng Thiếu đối tượng (≈ 12,6), Lệch khung (≈ 8,2), Box thừa (≈ 3,3), Sai lớp (≈ 0,5); thẻ "Dùng nhãn AI" so với "Gán từ đầu".

**Bấm:** nút **Vùng nghi thiếu** ở góc trên ảnh (bật lên) → các ô đứt nét đánh số 1, 2, 3… hiện ra. Lăn chuột để phóng to vào ô số 1.

**Nói:**
> "Ảnh này có hơn 40 vật, máy vẽ 39 khung. ALCE ước lượng máy còn sót khoảng 12 vật, và quan trọng là nó chỉ ra sót ở đâu: các ô đánh số này. Người gán nhãn không cần quét cả ảnh, chỉ soi đúng các ô theo thứ tự. [Chỉ bảng bên phải] Đây là lỗi dự đoán theo loại: thiếu vật nhiều nhất, sau đó là lệch khung. [Chỉ hai thẻ] So sánh dùng nhãn AI với vẽ lại: sửa rẻ hơn, nên ALCE đề xuất Chỉnh sửa, cụ thể là soi 10 vùng ưu tiên và kiểm mỗi khung khoảng 4 giây."

**Bấm (tùy chọn):** mở mục **"Cách thực hiện"** ở cột phải để đọc các bước cụ thể.

### Bước 7 · Soi ảnh ban đêm (45 giây) · mũi tên **›** sang ảnh, hoặc quay lại lưới chọn ảnh nhãn tím **206 s**

**Màn hình:** quyết định **Gán từ đầu**; nhãn máy chỉ vài khung (8 khung) trên ảnh tối.

**Nói:**
> "Ngược lại, ảnh ban đêm này máy chỉ vẽ 8 khung nhưng ALCE ước lượng ảnh có khoảng 12 vật, tức máy sót gần một nửa. Sửa từng chỗ còn lâu hơn vẽ lại, nên ALCE đề xuất gán từ đầu. Đây chính là chỗ đếm số vật làm sai: ảnh này vắng, trông dễ, nhưng thật ra là ảnh tốn công."

### Bước 8 · Trang Công việc (30 giây) · Tab 2 (hoặc biểu tượng **Công việc** ở thanh trái)

**Bấm:** **Đồng bộ từ CVAT** (góc phải trên).

**Màn hình:** "CVAT đã kết nối, có quyền ghi"; danh sách nhóm theo lô: "Lô demo 5 ảnh BDD" có **Chỉnh sửa #3 (4 ảnh)** và **Gán từ đầu #4 (1 ảnh)**, cộng task của lô vừa gửi ở Bước 4; cột trạng thái "Chưa bắt đầu", tiến độ 0/1 job.

**Nói:**
> "Trang này đọc trạng thái trực tiếp từ CVAT: task nào chưa làm, đang làm, xong, ai đang làm. Người quản lý dự án gán nhãn theo dõi ở đây."

### Bước 9 · Mở CVAT (75 giây) · bấm **Mở trong CVAT** ở dòng **Chỉnh sửa #3** (hoặc Tab 3)

**Bấm:** trong trang task #3 → bấm **Job #3** (mục Jobs phía dưới).

**Màn hình:** trình gán nhãn CVAT, frame 1/4 là ảnh đường đông: khung các lớp (car, pedestrian…) và **8 ô `alce_check_region`**; danh sách đối tượng ở cột phải.

**Nói và bấm:**
1. > "Đây là CVAT, công cụ gán nhãn mã nguồn mở. ALCE đưa sẵn khung của máy vào."
2. Bấm một ô `alce_check_region` trong danh sách bên phải: > "Đây là vùng nghi sót mà ALCE vừa chỉ trên web, giờ nằm ngay trong CVAT để người gán nhãn soi."
3. Bấm một khung car, chỉ thuộc tính `alce_error_probability`: > "Mỗi khung có xác suất sai ALCE ước lượng, để người gán nhãn ưu tiên kiểm khung đáng ngờ."
4. Mở phần tag của ảnh (thẻ `alce_guidance`): > "Thẻ hướng dẫn ghi cách kiểm, thời gian dự kiến và mục tiêu."
5. Sửa thử: kéo góc một khung cho khớp hơn, hoặc nhấn **N**, chọn lớp **car**, vẽ một khung mới; nhấn **Ctrl+S**: > "Người gán nhãn sửa như bình thường."
6. > "Làm xong thì bấm Finish the job. Bên ALCE bấm Xuất nhãn để lấy nhãn cuối; các ô vùng nghi sót tự bị loại, không lẫn vào dữ liệu."

**Không cần** bấm Finish khi demo.

### Bước 10 · Kết quả trên 10.000 ảnh (45 giây) · Tab 1 → biểu tượng **Nghiên cứu**

**Màn hình:** "Lỗi còn lại 4,53%", "Công sức mỗi ảnh 169,8 s", "So với một phương án cho mọi ảnh −13,4 s"; biểu đồ cột ba mục tiêu.

**Nói:**
> "Còn đây là kết quả trên 10.000 ảnh kiểm tra của BDD100K, chạy đúng một lần với phương pháp đã khóa. Ở mục tiêu 5%, ALCE tốn 169,8 giây mỗi ảnh, lỗi còn 4,53%; một cách kiểm cố định tốn 183,2 giây mà lỗi 4,84%. Nhanh hơn 7%, và nhanh hơn 11% và 17% ở mục tiêu 10% và 2%. [Chỉ cột đứt nét] Cột đứt nét là trường hợp biết trước đáp án; ALCE mới lấy được khoảng 30% phần tiết kiệm tối đa, nên vẫn còn chỗ cải thiện."

### Bước 11 · Kết (20 giây)

**Nói:**
> "Tóm lại, ALCE trả lời câu hỏi: trước khi mở ảnh, đoán được công sửa không? Đủ để chọn cách kiểm cho từng ảnh và chỉ đúng chỗ cần soi. Hạn chế lớn nhất là thời gian đang mô phỏng; bước tiếp theo nhóm em sẽ đo thời gian thật trên chính CVAT này. Em xin hết, mời anh góp ý."

## C. Nếu có sự cố

| Sự cố | Xử lý |
|---|---|
| Tải ảnh báo lỗi hoặc quá lâu | Bỏ qua Bước 2–4, đi thẳng Bước 5 (lô demo có sẵn) |
| Nút Gửi sang CVAT mờ | Di chuột xem lý do; nói "em đã gửi trước", sang Bước 8 |
| CVAT không mở | Dùng ảnh chụp ở slide 5 |
| Mentor hỏi số trên màn hình khác số trong slide | "Số trên web là của lô nhỏ vài ảnh; mục tiêu 5% đảm bảo trung bình cho tập lớn, lô nhỏ có thể lệch lên hoặc xuống." |

Câu hỏi khó và cách trả lời: xem mục 2 của `reports/Hướng dẫn demo với mentor.md`.

## D. Vật bị sót thật trong lô demo (đối chiếu nhãn chuẩn BDD, 13/12)

Ghép khung máy với nhãn chuẩn (IoU < 0,3 coi là sót):

| Ảnh | Nhãn chuẩn | Máy vẽ | Sót thật | ALCE đoán sót | Vật sót (cạnh, px) |
|---|---|---|---|---|---|
| 1 · đường đông `b7a8e795` | 43 | 39 | 8 | 12,6 | car 27, **người 25**, car 20, biển/đèn 8–14 |
| 2 · 4 xe gần `bfef4a55` | 21 | 21 | 1 | 3,0 | **người 31** |
| 3 · ban đêm `ba087e53` | 11 | 8 | 4 | 5,0 | biển/đèn 8–16 |
| 4 · mưa `bf2fac72` | 16 | 15 | 5 | 3,1 | car 19–22, đèn 9 |
| 5 · ban đêm `c64d742b` | 19 | 14 | 5 | 4,4 | **người 38**, biển 29–34, đèn 7–8 |

- Vật sót đều **rất nhỏ** (7–38 px trên ảnh 1280 × 720): mắt thường khó thấy, nên nhìn qua tưởng "không sót gì". Đây chính là loại lỗi người gán nhãn hay bỏ qua.
- ALCE đoán số vật sót cùng bậc nhưng **ước lượng thừa** ở ảnh 1 và 2, thiếu ở ảnh 4.
- **Khoảnh khắc nên demo:** ảnh 5 (frame 4/4 của task #3): một **người đi bộ trong bóng tối** bị máy bỏ sót, nằm trong vùng nghi sót ALCE khoanh. Trong CVAT: phóng to vùng giữa ảnh, chỉ người đi bộ cạnh cột đèn, nhấn **N**, chọn **pedestrian**, vẽ khung, **Ctrl+S**.
- Ảnh 1: người (bên trái, cạnh xe vàng) và xe con giữa ảnh bị sót, cũng nằm trong vùng khoanh.
- Lưu ý: 5 ảnh này có thể nằm trong tập huấn luyện YOLO (lấy từ thư mục test của repo, chưa kiểm), nên YOLO có thể làm tốt hơn bình thường trên chúng.
