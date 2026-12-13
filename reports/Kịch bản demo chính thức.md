# Kịch bản demo chính thức · web "Bàn kiểm nhãn"

Thời lượng khoảng 7 phút. Hai ảnh dùng trong demo (trong `tests/fixtures/bdd/images`, đều có đáp án BDD):

| Ảnh | ALCE đề xuất (đã kiểm trên máy chủ 13/12) | Ghi chú |
|---|---|---|
| `c1f279ae-67dfd217.jpg` (đêm, sương, 18 vật) | **Chỉnh sửa**: soi 3 ô xanh, quét khoảng 60 s, kiểm 4 s/khung · 182 s · còn 6,3% | Máy vẽ 14 khung, sót 4 vật thật |
| `ba087e53-ef362be0.jpg` (đêm, 11 vật, chủ yếu biển báo nhỏ) | **Vẽ lại từ đầu**: quét khoảng 90 s, vẽ mọi vật · 206 s · còn 2,5% | Máy vẽ 8 khung, ALCE đoán sót khoảng 5 vật |

Lô 2 ảnh này: lỗi nhãn máy **40,9% → 4,6%** theo ALCE, tổng **387 s**. Kiểm cố định cho mọi ảnh rẻ hơn (311 s) nhưng còn **8,7%** lỗi, **không đạt** mục tiêu 5%.

## A. Chuẩn bị (làm trước 30 phút)

1. Chạy web: `python -m alce.review_desk.app`, mở `http://127.0.0.1:8600`. Đăng nhập CVAT ở tab khác.
2. **Lô dự phòng (làm trước, đầy đủ):** tải 2 ảnh trên → **Phân tích bằng ALCE** → **Gửi cả lô sang CVAT** → sửa cả 2 ảnh trong CVAT (bấm giờ), **Ctrl+S** → **Lấy kết quả từ CVAT**. Chụp màn hình phần kết quả. Lô này dùng để cho xem ảnh "Vẽ lại" và khi demo trực tiếp trục trặc.
   - Ảnh `ba087e53` (vẽ lại): vẽ 1 xe (giữa ảnh, x≈646–696, y≈293–335), các biển báo (lớn: x≈575, 909, 1080 phía trên; nhỏ quanh x≈650–840, y≈240–290) và 2 đèn nhỏ (x≈644–656, y≈242–260). Xem ảnh đáp án `dapan_ba087e53-ef362be0.jpg`.
3. **Tập sửa ảnh `c1f279ae` một lần** để nhớ 4 vật máy bỏ sót (ảnh đáp án `dapan_c1f279ae-67dfd217.jpg`):
   - xe con nhỏ bên trái, sát xe trắng (x≈228–277, y≈318–363), nằm trong ô xanh bên trái;
   - xe con nhỏ giữa ảnh, sau vạch qua đường (x≈606–643, y≈321–352);
   - xe tải nhỏ ngay bên phải nó (x≈692–723, y≈310–352);
   - biển báo rất nhỏ (x≈636–648, y≈304–316).
4. Trước khi vào buổi demo: tải lại trang web (F5) và **không** để sẵn lô nào đang mở; chuẩn bị file `c1f279ae-67dfd217.jpg` trên Desktop.
5. Phóng to trình duyệt 110–125%.

## B. Demo

### 1 · Mở đầu (30 giây) · đầu trang

> "Bài toán của nhóm em: máy YOLO gán nhãn nháp cho ảnh xe tự lái, người phải kiểm lại. Nhưng ảnh nào cũng kiểm kỹ thì tốn, kiểm lướt thì sót lỗi. ALCE xem trước bản nháp và đề xuất cách làm cho từng ảnh. Em demo trên web này, đi đủ 4 bước ở trên: tải ảnh, ALCE đề xuất, sửa trên CVAT, xem kết quả."

### 2 · Lô dự phòng: hai cách xử lý khác nhau (60 giây)

**Bấm:** mở lô dự phòng (tải 2 ảnh lại nếu cần; hoặc dùng ảnh chụp).

Chỉ khung số của lô:
> "Lô hai ảnh này, nếu không ai kiểm thì nhãn máy sai khoảng 41%. Theo cách ALCE đề xuất, lỗi còn khoảng 4,6%. Nếu kiểm mọi ảnh cùng một cách thì rẻ hơn một chút nhưng còn 8,7% lỗi, không đạt mục tiêu 5%."

Chỉ thẻ ảnh 2 (màu tím, **Vẽ lại từ đầu**):
> "Ảnh đêm này máy chỉ vẽ 8 khung, ALCE đoán máy sót khoảng 5 vật. Sửa từng chỗ không đáng, nên ALCE bảo bỏ nhãn máy, vẽ lại từ đầu. Trên CVAT ảnh này chỉ có ảnh trống."

Chỉ bảng kết quả của ảnh 2:
> "Em đã vẽ lại; web chấm bằng đáp án: trước X% lỗi, sau Y%."

### 3 · Demo trực tiếp: tải ảnh (30 giây)

**Bấm:** kéo `c1f279ae-67dfd217.jpg` vào ô tải → **Phân tích bằng ALCE**.

> "Giờ em làm trực tiếp một ảnh. Ảnh chụp ban đêm, có sương và đèn chói."

### 4 · Đọc đề xuất (60 giây)

Chỉ ảnh:
> "Khung cam là 14 khung máy vẽ. Ba ô xanh đánh số là chỗ ALCE nghi máy bỏ sót."

Chỉ hộp **ALCE đề xuất**:
> "ALCE đề xuất chỉnh sửa nhãn máy, theo ba bước: soi kỹ ba ô xanh, quét cả ảnh khoảng một phút, kiểm từng khung khoảng 4 giây."

Chỉ bảng **Vì sao?**:
> "ALCE đoán ảnh có khoảng 18 vật, máy sót khoảng 5. Nếu không ai kiểm, lỗi khoảng 37%."

Chỉ hai dòng **Sửa nhãn máy / Vẽ lại**:
> "Sửa mất khoảng 182 giây, còn khoảng 6% lỗi. Vẽ lại mất 263 giây, còn 2,5%. Vẽ lại tốn thêm 81 giây chỉ để bớt chưa tới một vật nhỏ, nên ALCE chọn sửa. ALCE không chọn cách nhanh nhất hay sạch nhất, mà cách đổi được nhiều chất lượng nhất cho mỗi giây, để cả lô đạt 5%."

(Nếu mentor hỏi về 6,3% > 5%: "Mục tiêu 5% tính cho cả lô; ảnh khó có thể trên, ảnh dễ bù lại.")

### 5 · Gửi sang CVAT và sửa (2 phút)

**Bấm:** **Gửi cả lô sang CVAT**.
> "Một nút là việc được tạo trên CVAT."

**Bấm:** **Bắt đầu bấm giờ** → **Mở ảnh này trong CVAT** (tab mới).

Trong CVAT:
1. > "CVAT có sẵn 14 khung của máy và ba ô xanh của ALCE."
2. Phóng to ô xanh bên trái → nhấn **N**, chọn **car**, vẽ khung xe con nhỏ cạnh xe trắng.
   > "Đây là chiếc xe máy bỏ sót, nằm đúng trong ô ALCE chỉ."
3. Quét giữa ảnh, sau vạch qua đường → **N**, **car**, vẽ xe nhỏ; **N**, **truck**, vẽ xe tải bên phải.
   > "Hai xe ở xa này nằm ngoài ô xanh; đó là lý do ALCE vẫn dặn quét cả ảnh."
4. (Nếu thấy) **N**, **traffic sign**, vẽ biển báo rất nhỏ.
5. **Ctrl+S**.
   > "Em lưu lại."

Quay về web → **Dừng bấm giờ**.
> "Em mất khoảng T giây, đo bằng đồng hồ thật."

### 6 · Kết quả (60 giây)

**Bấm:** **Lấy kết quả từ CVAT**.

Chỉ phần **Bước 4 · Kết quả**:
> "Web đọc lại nhãn từ CVAT: em đã thêm 3–4 khung, các khung máy đúng thì giữ nguyên. ALCE đoán máy sót khoảng 5 vật."
> "Thời gian thật T giây, ALCE dự kiến 182 giây."

Chỉ bảng **Chấm bằng đáp án BDD**:
> "Ảnh có đáp án nên web chấm thật: nhãn máy đúng 13 trên 18 vật, sót 5, lỗi khoảng 33%. Sau khi em sửa theo gợi ý: đúng 17, sót 1, lỗi khoảng 17%." (đọc đúng số trên màn hình)

Bật lớp **Sau khi sửa** và **Vẫn còn sót**:
> "Khung xanh đậm là những gì em vừa thêm. Khung đỏ là vật vẫn còn sót, ở đây là một biển báo rất nhỏ; đúng loại lỗi ALCE đã tính là có thể lọt."

(Nếu lỗi về 0%: "Em đã sửa hết; nhãn khớp hoàn toàn với đáp án.")

### 7 · Kết (30 giây)

> "Tóm lại: ALCE không sửa thay người. Nó xem trước bản nháp của máy, quyết định ảnh nào sửa, ảnh nào vẽ lại, và chỉ chỗ cần soi. Người làm theo gợi ý và thấy kết quả ngay. Trên 10.000 ảnh có đáp án, cách chọn theo từng ảnh nhanh hơn kiểm cố định khoảng 7% mà lỗi còn ít hơn. Hạn chế: số giây của ALCE là mô phỏng; đồng hồ trên web là bước đầu để đo thời gian thật với người gán nhãn. Em xin hết."

## C. Câu hỏi khó

| Câu hỏi | Trả lời |
|---|---|
| "Số giây lấy từ đâu?" | "Mô phỏng theo đơn giá từ các paper đo thời gian gán nhãn (vẽ một khung khoảng 7–25 s, xác nhận khoảng 1,6 s). Đồng hồ trên web là thời gian thật." |
| "Sao dự đoán còn 6% mà thực tế khác?" | "Dự đoán là trung bình cho người kiểm trong thời gian giới hạn; người kiểm kỹ hơn có thể tìm hết. Lỗi trên web là đếm đơn giản, số của ALCE có trọng số mức nghiêm trọng." |
| "Ảnh không có đáp án thì sao?" | "Vẫn có đề xuất, thay đổi và thời gian; chỉ không chấm được lỗi." |
| "Một ảnh chứng minh được gì?" | "Chỉ minh họa quy trình. Bằng chứng chính là kết quả trên 10.000 ảnh; bước tiếp theo là đo nhiều người, nhiều ảnh bằng chính web này." |
| "Vì sao ảnh đêm kia phải vẽ lại?" | "Máy sót gần một nửa số vật; sửa từng chỗ không rẻ hơn vẽ mới mà kết quả kém hơn." |
