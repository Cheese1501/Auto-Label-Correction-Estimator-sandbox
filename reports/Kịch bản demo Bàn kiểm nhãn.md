# Kịch bản demo với web "Bàn kiểm nhãn" · từng bước, vừa bấm vừa nói

Web: `http://127.0.0.1:8600` (chạy `python -m alce.review_desk.app`, xem `src/alce/review_desk/README.md`). Tổng khoảng 6–8 phút.

## A. Chuẩn bị (trước buổi demo 15 phút)

1. Chạy web, mở `http://127.0.0.1:8600`. Đăng nhập sẵn CVAT ở một tab khác.
2. Chuẩn bị **2 lô**:
   - **Lô đã sửa sẵn** (để chắc chắn có kết quả đẹp): tải 2–3 ảnh có đáp án, gửi sang CVAT, sửa xong, bấm giờ, lấy kết quả. Dùng khi phần sửa trực tiếp bị trục trặc.
   - **Lô sửa trực tiếp** trước mặt mentor: chọn **1 ảnh ít vật**, sót rõ (ví dụ `c9736046-d8b9fd11.jpg`, `bff7ed18-00774a1e.jpg` hoặc `ba087e53-ef362be0.jpg` trong `tests/fixtures/bdd/images`), để sửa trong 1–2 phút.
3. Tập sửa ảnh đó một lần để biết vật bị sót nằm ở đâu.
4. Phóng to trình duyệt 110–125%.

## B. Các bước

### Bước 1 · Giới thiệu (30 giây) · đứng ở đầu trang, khung "Web này làm gì?"

> "Bài toán của nhóm em: máy YOLO vẽ nhãn nháp, người phải kiểm lại, nhưng không biết ảnh nào cần kiểm kỹ. Web này làm 4 bước: tải ảnh, ALCE đề xuất cách làm cho từng ảnh, người sửa trên CVAT, rồi xem ngay kết quả sửa. Em demo trực tiếp một ảnh."

### Bước 2 · Tải ảnh (30 giây)

**Bấm:** kéo ảnh vào ô "Kéo 1–10 ảnh…" → bấm **Phân tích bằng ALCE** → chờ vài giây.

> "Em tải một ảnh BDD100K. Ảnh này có đáp án chuẩn, nên lát nữa em chấm được lỗi thật trước và sau khi sửa."

### Bước 3 · Đọc đề xuất (60 giây) · thẻ "Ảnh 1"

**Chỉ lần lượt:**
1. Ảnh bên trái: > "Khung cam là máy vẽ. Ô xanh đánh số là chỗ ALCE nghi máy bỏ sót."
2. Hộp màu **ALCE đề xuất**: > "Với ảnh này ALCE đề xuất *Chỉnh sửa nhãn máy*, và nói rõ phải làm gì: soi các ô xanh, quét ảnh khoảng N giây, kiểm từng khung."
3. Bảng **Vì sao?**: > "Máy vẽ X khung. ALCE đoán ảnh có khoảng Y vật, tức máy sót khoảng Z vật. Nếu không ai kiểm, lỗi khoảng P%."
4. Bảng hai dòng **Sửa nhãn máy / Vẽ lại từ đầu**: > "Sửa mất khoảng A giây, vẽ lại mất B giây. ALCE chọn cách rẻ hơn mà vẫn đạt chất lượng. Nếu một ảnh máy sai quá nhiều, dòng Vẽ lại sẽ được chọn."
5. Khung số trên cùng (Bước 2 của lô): > "Với cả lô, mục tiêu là sau khi kiểm còn không quá 5% lỗi với ít thời gian nhất. Các số giây ở đây là ALCE dự đoán."

### Bước 4 · Gửi sang CVAT và sửa (2–3 phút)

**Bấm:** **Gửi cả lô sang CVAT** → chờ đến khi hiện **Mở ảnh này trong CVAT**.

> "Một nút là việc được tạo trên CVAT, công cụ gán nhãn mà người làm dùng hằng ngày."

**Bấm:** **Bắt đầu bấm giờ**, rồi **Mở ảnh này trong CVAT** (mở tab mới, đúng ảnh này).

Trong CVAT, vừa làm vừa nói:
1. > "Trong CVAT có sẵn khung của máy và các ô xanh ALCE chỉ." (chỉ ô `alce_check_region`)
2. Phóng to ô xanh số 1, tìm vật bị sót → nhấn **N**, chọn lớp (car / pedestrian…), vẽ khung → > "Đây là vật máy bỏ sót, nằm đúng chỗ ALCE chỉ."
3. Quét ảnh, vẽ thêm vật còn thiếu; kéo cho khớp khung lệch; xóa khung thừa (chọn khung, phím **Delete**).
4. Nhấn **Ctrl+S** để lưu. > "Xong, em lưu lại."

Quay về tab web → bấm **Dừng bấm giờ**.

> "Em sửa mất khoảng T giây, đo bằng đồng hồ thật."

### Bước 5 · Xem kết quả (60 giây)

**Bấm:** **Lấy kết quả từ CVAT**.

**Chỉ lần lượt** phần **Bước 4 · Kết quả**:
1. > "Web đọc lại nhãn từ CVAT: em đã thêm a khung, chỉnh b khung, xóa c khung. ALCE đoán máy sót khoảng Z vật, em tìm thêm được a vật."
2. > "Thời gian em sửa thật là T giây, ALCE dự kiến khoảng A giây."
3. Bảng **Chấm bằng đáp án BDD**: > "Vì ảnh có đáp án, web chấm thật: nhãn máy sót m vật, lỗi P1%. Sau khi em sửa theo gợi ý, lỗi còn P2%."
4. Trên ảnh: bật **Sau khi sửa** (khung xanh lá, khung đậm là khung mới thêm), **Vẫn còn sót** (khung đỏ). > "Khung xanh lá đậm là những gì em vừa thêm; khung đỏ là vật vẫn còn sót, nếu có."

### Bước 6 · Kết (30 giây)

> "Tóm lại: ALCE không sửa thay người. Nó xem trước bản nháp của máy, chọn cách làm cho từng ảnh và chỉ chỗ cần soi. Người sửa theo gợi ý, và kết quả đo được ngay. Trên 10.000 ảnh có đáp án, cách chọn theo từng ảnh này nhanh hơn kiểm cố định khoảng 7% mà lỗi còn ít hơn. Hạn chế: số giây của ALCE là mô phỏng; đồng hồ trên web là bước đầu để đo thời gian thật."

## C. Nếu kết quả lỗi về 0%

Đây là kết quả **tốt nhất**, không phải lỗi của web: bạn đã sửa hết mọi vật bị sót và khung sai so với đáp án. Nói:

> "Sau khi sửa, lỗi về 0%: nhãn đã khớp hoàn toàn với đáp án chuẩn. Trước khi sửa, nhãn máy có P1% lỗi, sót m vật. ALCE đã chỉ đúng chỗ, và em làm hết trong T giây."

Mentor có thể hỏi: **"Sao ALCE dự đoán còn khoảng 6% mà thực tế về 0?"**

> "Con số của ALCE là trung bình cho một người kiểm trong thời gian giới hạn, theo mô phỏng: có xác suất bỏ qua vật rất nhỏ. Em sửa kỹ và có thể lâu hơn mức dự kiến, nên tìm ra hết. Đó cũng là lý do bên cạnh có đồng hồ: so thời gian thật với dự kiến cho thấy đánh đổi giữa thời gian và chất lượng. Ngoài ra lỗi trên web là cách đếm đơn giản, còn số của ALCE có trọng số theo mức nghiêm trọng."

Sau đó (không bắt buộc khi demo):
- Trong CVAT: Menu → **Finish the job** để đánh dấu ảnh đã xong. Bấm **Lấy kết quả từ CVAT** lần nữa: dòng tiêu đề kết quả hiện "(job đã hoàn tất)".
- Nhãn sau khi sửa nằm sẵn trong CVAT; đó là dữ liệu sạch để huấn luyện lại mô hình.
- Muốn có thêm ví dụ, tải ảnh khác và làm lại từ Bước 2.

## D. Câu hỏi khó (ngắn gọn)

| Câu hỏi | Trả lời |
|---|---|
| "Số giây của ALCE lấy từ đâu?" | "Mô phỏng theo đơn giá từ các paper đo thời gian gán nhãn; đồng hồ trên web là thời gian thật của em." |
| "Ảnh không có đáp án thì sao?" | "Vẫn có đề xuất, thay đổi và thời gian; chỉ không chấm được lỗi. Kết quả chấm trên 10.000 ảnh có đáp án nằm trong báo cáo." |
| "Mục tiêu 5% đúng cho từng ảnh không?" | "Cho cả lô. Ảnh khó có thể trên 5%, ảnh dễ dưới 5%." |
| "Một ảnh thì chứng minh được gì?" | "Một ảnh chỉ để minh họa quy trình. Bằng chứng chính là đánh giá trên 10.000 ảnh; bước tiếp theo là đo với nhiều người và nhiều ảnh bằng chính web này." |
