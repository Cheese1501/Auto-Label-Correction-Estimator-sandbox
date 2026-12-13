# Kịch bản video demo ALCE (theo phong cách bài giảng AI.20K)

Dec 13, 2026 · @Cheesy

> Nội dung đã điền theo dự án ALCE. Các chỗ còn trong \[ngoặc vuông\] là phần chờ kết quả cuối hoặc thông tin nhóm. Thời lượng gợi ý: 6–8 phút.

## 1. Phong cách video bài giảng (rút ra từ Day 23, Day 24)

Các video Day 23 (Cabin-Data-QC) và Day 24 (Point cloud / cuboid) dùng chung một khuôn:

- **Video hoạt hình kể chuyện, không quay người thật.** Hai nhân vật cố định: một trưởng nhóm giao việc và một kỹ sư trẻ thực hiện. Mỗi video mở bằng một tình huống "sự cố" cụ thể (ghế trẻ em đặt ngược ở ghế S4, xe phía trước bị đọc là "đang lùi").
- **Khung hình 16:9 nền trắng.** Góc trên trái là tiêu đề cảnh có đánh số ("0.1 · …", "4.7 · …"), có nhãn chương nhỏ phía trên ("04 · QC TỰ ĐỘNG"); góc trên phải là logo.
- **Bố cục hai panel.** Panel trái nền xanh navy: bối cảnh truyện, nhân vật, đồng hồ giờ và thẻ lịch (Thứ Hai… Thứ Sáu). Panel phải nền đen kiểu terminal: màn hình hệ thống, chữ monospace, các tag màu (đỏ = lỗi, xanh = đúng, vàng = ghi chú).
- **Bong bóng thoại** có nhãn tên nhân vật, kèm lồng tiếng. Câu ngắn, đời thường.
- **Câu hỏi khởi động**: 3 lựa chọn A/B/C, đồng hồ "Dừng lại nghĩ · 5 giây", sau đó lộ đáp án kèm giải thích, kết bằng câu móc: "Vì sao? Cùng xem trong buổi này."
- **"Hồ sơ" xuyên suốt**: một thẻ checklist 5 ô được điền dần sau mỗi phần — đây là sợi chỉ nối cả video.
- **Bản đồ chặng**: thanh tiến trình 5 bước, mỗi bước gắn với một ngày trong tuần; bước đang làm được tô sáng.
- **Cảnh "trầm tư"**: các bong bóng suy nghĩ của kỹ sư nêu ra những câu hỏi mà video sẽ trả lời.
- **Phần kỹ thuật**: danh sách đánh số có icon + sơ đồ minh hoạ bên phải; khối "Thử ngay · N phút" có bảng dữ liệu mẫu, lệnh chạy trong terminal và kết quả thật.
- **Thanh chuyển cảnh** ở đáy: "VỪA XONG … → GIỜ …".
- **Kết video**: ô trong hồ sơ được điền bằng số liệu cụ thể (VD: "quét 20.000 clip → 1.100 cờ → người xem…").

## 2. Nhân vật và hồ sơ dự án

- **Anh Kiên (mentor)** — người đặt bài toán, hỏi câu khó.
- **Minh** — đại diện nhóm, người giải bài toán và chạy demo.
- **Hồ sơ dự án ALCE** — 5 ô, điền dần qua video:
  1. Bài toán
  2. Dữ liệu
  3. Giải pháp
  4. Demo
  5. Kết quả

## 3. Kịch bản chi tiết

### Phần 0 · Mở đầu (≈ 1:30)

**0.1 · Ảnh đông thì sửa nhanh, ảnh vắng lại sửa lâu (0:00–0:25)**

- Trái: 8:15 sáng Thứ Hai, buổi gặp mentor ở phòng lab. Minh và anh Kiên ở hai góc, giữa là laptop đang mở bài thực hành sửa nhãn máy.
- Phải: bảng ghi lại thời gian Minh tự sửa nhãn máy, kèm "độ khó" tính theo số vật trong ảnh:
  - Ảnh 30 xe, nhãn máy đúng hết → Minh sửa hết **1 phút**, nhưng độ khó ghi "**Khó**", tag đỏ "[lỗi]".
  - Ảnh 4 xe, máy bỏ sót cả 4 → Minh sửa hết **5 phút**, nhưng độ khó ghi "**Dễ**", tag đỏ "[lỗi]".
- Thoại **anh Kiên**: "Minh xem này. Em mất một phút cho ảnh 30 xe, mà mất năm phút cho ảnh chỉ có 4 xe. Vậy mà cách đếm số vật lại bảo ảnh 30 xe mới là khó."
- Chữ trên màn: "Chưa từng thấy: ảnh nào nhãn máy **sai**, chỉ thấy ảnh nào **đông**."

**0.2 · Khởi động: ảnh nào tốn công sửa hơn? (0:25–0:50)**

- Câu hỏi: "Máy đã gán nhãn trước. Ảnh nào người gán nhãn phải sửa lâu hơn?"
  - A. Ảnh 30 xe, nhãn máy đúng hết (cách đếm độ đông)
  - B. Ảnh 4 xe, máy bỏ sót cả 4 ✓
  - C. Như nhau, ảnh nào cũng phải sửa hết
- Đồng hồ "Dừng lại nghĩ · 5 giây" → lộ đáp án B. Giải thích:
  - Ảnh A chỉ cần lướt qua xác nhận, gần như không phải sửa.
  - Ảnh B phải vẽ lại cả 4 khung, tốn công như gán từ đầu.
- Câu móc: "Vì sao đếm số vật lại chọn A? Cùng xem trong video này."

**0.3 · Anh Kiên giao việc (0:50–1:10)**

- Trái: phòng lab, thanh lịch Thứ Hai → Thứ Sáu, ô Thứ Sáu viền đỏ.
- Phải: thẻ "HỒ SƠ DỰ ÁN ALCE" với 5 ô còn trống, tag "Demo · Thứ Sáu".
- Thoại **anh Kiên**: "Thứ Sáu nhóm mình demo ALCE. Em làm đủ năm ô thì sẽ trả lời được câu hỏi sáng nay."
- Thoại **Minh**: "Dạ, em nhận."

**0.4 · Minh trầm tư (1:10–1:20)**

- 4 bong bóng suy nghĩ lần lượt hiện:
  - "Đo 'công sửa' bằng gì để không bị lệ thuộc vào độ đông?"
  - "Lấy nhãn máy và nhãn đúng ở đâu để học?"
  - "Mô hình nào đoán được công sửa trước khi người mở ảnh?"
  - "Làm sao chứng minh nó không chỉ đang đếm số vật?"
- Bên phải, các câu hỏi bay vào đúng ô của hồ sơ.

**0.5 · Bản đồ năm chặng (1:20–1:30)**

- Thanh tiến trình: Bài toán → Dữ liệu → Giải pháp → Demo → Kết quả → 🏁 Demo Thứ Sáu.
- Năm thẻ xanh navy hiện lần lượt, mỗi thẻ một dòng:
  - **Thứ Hai:** định nghĩa công sửa E.
  - **Thứ Ba:** dựng dữ liệu từ BDD100K.
  - **Thứ Tư:** mô hình và luật an toàn.
  - **Thứ Năm:** chạy thử trên web.
  - **Thứ Sáu:** báo cáo số liệu.
- Băng tóm tắt: "HÔM NAY · ALCE — đoán trước mỗi ảnh tốn bao nhiêu công sửa, để người gán nhãn đặt công đúng chỗ."

### Phần 1 · Bài toán (≈ 0:45)

**1.1 · Thứ Hai: công sửa thật sự là gì?**

- Trái: ảnh Times Square với 47 khung tô màu. Số liệu lớn:
  - "47 khung · ≈ 8 phút vẽ tay"
  - "100.000 ảnh ≈ 5.400 giờ công — ai vẽ?"
- Phải: bài toán dạng input → output:
  - **Input:** ảnh + nhãn máy YOLO.
  - **Output:** chỉ số công sửa **E ∈ [0, 1]**, mức Low / Medium / High, và đề xuất **Giữ nguyên / Sửa / Gán lại**.
  - Hai mốc của E: E = 0 là nhãn máy đúng hết; E = 1 là sửa tốn như vẽ lại từ đầu.
  - Chỉ số đánh giá chính:
    - Spearman của E;
    - QWK của mức;
    - AUROC ảnh xấu và AUROC ảnh sót người đi bộ.
- Thoại **Minh**: "Nếu làm tay thì mất khoảng 8 phút một ảnh. Sửa nhãn máy nhanh hơn gấp đôi, nhưng 99% ảnh có ít nhất một lỗi, và cứ 4 ảnh thì gần 1 ảnh sót người đi bộ."
- Kết cảnh: ô ① Bài toán được điền "Đoán E (công sửa, 0–1) trước khi mở ảnh → Giữ / Sửa / Gán lại".

### Phần 2 · Dữ liệu (≈ 1:00)

**2.1 · Thứ Ba: dữ liệu từ đâu?**

- Trái: nguồn dữ liệu là BDD100K (public, ảnh camera xe ở Mỹ). Các ca khó: ban đêm, mưa, phố đông người, vật nhỏ ở xa.
- Phải: bảng tóm tắt:

  | Tập | Số ảnh | Vai trò |
  |---|---|---|
  | estimator_train | 11.963 | học mô hình |
  | estimator_val | 3.972 | chọn ngưỡng |
  | calibration | 3.926 | hiệu chỉnh độ tin cậy |
  | final_test | 10.000 | khóa, chạy một lần |

  Dưới bảng: "10 lớp · mức Low / Medium / High: 22% / 64% / 14%".
- Danh sách đánh số có icon:
  1. Fine-tune YOLO26s trên BDD100K (mAP50 0,53).
  2. Cho YOLO gán trước mọi ảnh.
  3. So nhãn máy với nhãn đúng (ghép cặp Hungarian): thêm, xóa, chỉnh, đổi lớp.
  4. Tính E theo số giây trong các paper đo thời gian gán nhãn.
  5. Chia tập theo chuyến đi để không rò rỉ.
- Thanh chuyển cảnh: "VỪA XONG bài toán → GIỜ dữ liệu."
- Kết cảnh: ô ② Dữ liệu điền "29.861 ảnh BDD100K · 10 lớp · nhãn máy YOLO26s · chia tập theo chuyến đi".

### Phần 3 · Giải pháp (≈ 1:15)

**3.1 · Thứ Tư: pipeline ALCE**

- Sơ đồ khối từng bước hiện ra:
  1. Ảnh
  2. YOLO 640 px (nhãn máy)
  3. Ý kiến thứ hai: cùng YOLO nhìn lại ở 1280 px [và trên ảnh lật ngang]
  4. LightGBM: E, mức, nguy cơ sót người
  5. Luật an toàn: nguy cơ sót người > 10% thì không bao giờ giữ nguyên; E ≥ 0,7 thì gán lại từ đầu
  6. Web + CVAT
- Trái: Minh giải thích, mỗi khối sáng lên khi được nhắc tới.
  - Thoại **Minh**: "Chỗ hai lần nhìn không khớp nhau, như khung mà bản 1280 px thấy còn nhãn máy thì không, thường là vật bị bỏ sót."

**3.2 · Câu hỏi giữa video**

- **Anh Kiên** hỏi: "Sao không cho một mô hình lớn nhìn ảnh rồi chấm luôn?"
  - A. Mô hình ngôn ngữ–thị giác 4B chấm từng khung
  - B. Thêm đặc trưng DINOv3
  - C. Cho chính YOLO nhìn lại ở 1280 px ✓
- Dừng lại nghĩ · 5 giây → đáp án C. Lý do, nhóm đã thử cả ba:
  - Mô hình 4B tốn khoảng 49 giây GPU mỗi ảnh và không thêm tín hiệu.
  - DINOv3 chậm gấp 4 lần mà không hơn.
  - YOLO 1280 px chỉ khoảng 22 ms mỗi ảnh, và đưa AUROC phát hiện sót người từ 0,85 lên 0,89.
- Kết cảnh: ô ③ Giải pháp được điền "YOLO 640 + ý kiến thứ hai 1280 px → LightGBM → E + luật an toàn".

### Phần 4 · Demo trực tiếp (≈ 2:00) — phần quan trọng nhất

**4.1 · Thứ Năm · Thử ngay: chạy web ALCE trên ảnh BDD100K**

- Bố cục "Thử ngay": trái là ảnh đầu vào kèm nhãn máy; phải là terminal và giao diện web ALCE.
- Các bước đánh số trên màn:
  1. Mở web ALCE (`alce serve`, trang "Phân tích ảnh").
  2. Chọn một ảnh BDD100K hoặc bấm "Tải ảnh lên".
  3. Chạy `alce compare-variants --candidate B8_second_opinion` trong terminal (cảnh ngắn, chỉ lướt qua dòng `"decision": "keep candidate"`).
  4. Xem kết quả: E, mức, đề xuất xử lý, nguy cơ sót người, dự kiến số khung cần thêm/chỉnh. Sau đó bấm "Chuyển sang CVAT".
- Chèn quay màn hình thật vào panel phải, có tag vàng "kết quả chạy thật trên estimator_val".
- Phóng to 2–3 khoảnh khắc đáng giá:
  - Ảnh trông ổn nhưng có **một người đi bộ bị sót**: cảnh báo đỏ, ảnh không được giữ nguyên.
  - Ảnh nhãn máy **sai quá nhiều**: E ≥ 0,7, đề xuất gán lại từ đầu.
- Quay lại đúng **sự cố mở màn ở 0.1**, tag chuyển từ đỏ sang xanh:
  - Ảnh 30 xe đúng hết → E thấp, mức Low.
  - Ảnh 4 xe bị sót hết → E cao.
- Kết cảnh: ô ④ Demo được điền "Web phân tích từng ảnh + gửi việc sang CVAT".

### Phần 5 · Kết quả & checkpoint (≈ 1:00)

**5.1 · Thứ Sáu: báo cáo kết quả**

- Panel số liệu:

  | Chỉ số | Trước | Sau |
  |---|---|---|
  | Tương quan với độ đông khi cùng mức hỏng | 1,00 (giây cũ) | **0,01–0,10** (E) |
  | AUROC tách ảnh tốt / tệ của E dự đoán | — | **0,98** |
  | AUROC phát hiện sót người | 0,85 (B5) | **0,89** (B8) |
  | QWK mức effort | 0,45 | **0,49** |

  [CHỜ: thêm kết quả B9 (ảnh lật) và số trên final_test]
- Một biểu đồ cột đơn giản: E trung bình theo số vật trong ảnh, ở cùng một mức hỏng. Cột E đứng ngang, cột "giây cũ" tăng dần.

**5.2 · Ô ⑤ của hồ sơ**

- Hồ sơ hiện đầy đủ 5 ô, mỗi ô một dòng số liệu cụ thể. Ô ⑤: "E không lệ thuộc độ đông · bắt ảnh sót người AUROC 0,89 · tự động giữ nguyên ở rủi ro 5%: chưa đạt".
- Thoại **anh Kiên**: "Giờ thì trả lời được câu hỏi sáng Thứ Hai rồi. Ảnh đông mà đúng không còn bị coi là khó."
- Thoại **Minh**: "Nhưng vẫn còn hai chỗ chưa được.
  - Tự động giữ nguyên ở rủi ro dưới 5% thì chưa đạt: ngay 50 ảnh an toàn nhất vẫn còn khoảng 10% có lỗi.
  - E đang tính bằng số giây lấy từ paper, chưa đo trên người thật.

  Bước tiếp theo, nhóm em sẽ thêm tín hiệu về vật bị sót, và đo thời gian sửa thật trên CVAT."
- Màn kết: ALCE · Auto-Label Correction Estimator, thành viên [tên các thành viên], repo `github.com/Cheese1501/Auto-Label-Correction-Estimator-sandbox`.

## 4. Ghi chú dựng video

- **Công cụ**: dựng cảnh hoạt hình bằng PowerPoint / Canva (hiệu ứng xuất hiện từng phần) hoặc trang HTML + screen record; ghép trong CapCut / DaVinci Resolve.
- **Lồng tiếng**: dùng 2 giọng TTS tiếng Việt (một giọng nam cho anh Kiên, một giọng cho Minh tùy nhóm chọn) hoặc tự thu; luôn có phụ đề.
- **Nhịp**: mỗi cảnh 10–25 giây, mỗi lần chỉ hiện một ý mới; giữ bố cục 2 panel cố định để người xem không bị rối.
- **Màu sắc**: nền trắng, panel navy và đen; đỏ = lỗi, xanh lá = đạt, vàng = ghi chú.
- **Font**: sans-serif đậm cho tiêu đề, monospace cho terminal và dữ liệu.
- **Đánh số cảnh** (0.1, 0.2, 1.1…) giúp ghép và sửa dễ hơn.

## 5. Checklist trước khi dựng

- [x] Viết 1 câu mô tả dự án và 1 "sự cố mở màn" cụ thể.
- [ ] Chuẩn bị 1 file dữ liệu mẫu nhỏ để demo: chọn 5 ảnh trên estimator_val (ảnh 30 xe đúng hết, ảnh 4 xe sót hết, ảnh sót người đi bộ, ảnh E ≥ 0,7, một ảnh dễ). Không lấy từ final_test.
- [ ] Quay màn hình demo thật (2–3 lần, chọn bản mượt nhất). Trước đó cần kiểm web hiển thị mức theo E và đề xuất Giữ nguyên / Sửa / Gán lại.
- [x] Có ít nhất 3 con số kết quả để điền vào hồ sơ.
- [ ] Viết lời thoại đầy đủ rồi mới tạo giọng đọc.
