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
  - **Thứ Hai:** công sửa thật sự nằm ở đâu.
  - **Thứ Ba:** dựng dữ liệu từ BDD100K.
  - **Thứ Tư:** đoán lỗi và chọn cách kiểm.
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
  - **Output:** lỗi nằm ở đâu (khung nào sai, vùng nào sót vật) và **cách kiểm cho từng ảnh**: **Duyệt nhanh / Chỉnh sửa / Gán từ đầu**.
  - Ràng buộc: cả lô ảnh sau khi kiểm còn **không quá 5% lỗi**.
  - Chỉ số đánh giá chính: thời gian kiểm trung bình mỗi ảnh (giây mô phỏng) và tỉ lệ lỗi còn lại của cả lô.
- Thoại **Minh**: "Nếu làm tay thì mất khoảng 8 phút một ảnh. Sửa nhãn máy nhanh hơn, nhưng 99% ảnh có ít nhất một lỗi, và cứ 4 ảnh thì gần 1 ảnh sót người đi bộ. Vậy kiểm ảnh nào kỹ, ảnh nào lướt?"
- Kết cảnh: ô ① Bài toán được điền "Đoán lỗi ở đâu trước khi mở ảnh → chọn cách kiểm rẻ nhất mà cả lô vẫn ≤ 5% lỗi".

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

  Dưới bảng: "10 lớp · nhãn YOLO chưa kiểm còn 38,8% lỗi (có trọng số mức nghiêm trọng)".
- Danh sách đánh số có icon:
  1. Fine-tune YOLO26s trên BDD100K (mAP50 0,53).
  2. Cho YOLO gán trước mọi ảnh.
  3. So nhãn máy với nhãn đúng (ghép cặp Hungarian): thêm, xóa, chỉnh, đổi lớp.
  4. Đánh dấu từng lỗi để làm đáp án học: khung thừa, khung lệch, sai lớp, vật bị sót và vị trí của nó.
  5. Chia tập theo chuyến đi để không rò rỉ.
- Thanh chuyển cảnh: "VỪA XONG bài toán → GIỜ dữ liệu."
- Kết cảnh: ô ② Dữ liệu điền "29.861 ảnh BDD100K · 10 lớp · nhãn máy YOLO26s · chia tập theo chuyến đi".

### Phần 3 · Giải pháp (≈ 1:15)

**3.1 · Thứ Tư: pipeline ALCE**

- Sơ đồ khối từng bước hiện ra:
  1. Ảnh + nhãn máy YOLO26s
  2. **Head A**: khung nào sai? (xác suất lỗi của từng khung)
  3. **Head B1 + B2**: vùng nào sót vật, sót mấy vật? (bản đồ theo lưới vùng)
  4. **Gộp lỗi + chọn phương án**: 1 trong 513 cách kiểm (quét bao lâu, soi mỗi khung bao lâu, soi thêm mấy vùng, hay gán từ đầu), lấy cách tốn ít thời gian nhất mà cả lô vẫn ≤ 5% lỗi
  5. Web + CVAT
- Trái: Minh giải thích, mỗi khối sáng lên khi được nhắc tới.
  - Thoại **Minh**: "Thay vì đoán một con số độ khó cho cả ảnh, tụi em đoán lỗi nằm ở đâu. Lỗi bỏ sót là lỗi nhìn nhãn máy không bao giờ thấy, nên phải có head riêng để đoán vùng nào có vật bị sót."

**3.2 · Câu hỏi giữa video**

- **Anh Kiên** hỏi: "Sao không cho một mô hình lớn nhìn ảnh rồi chấm luôn?"
  - A. Mô hình ngôn ngữ–thị giác chấm từng khung
  - B. Thêm đặc trưng ảnh DINOv3
  - C. Đặc trưng đơn giản từ chính YOLO, đoán theo từng khung và từng vùng ✓
- Dừng lại nghĩ · 5 giây → đáp án C. Lý do, nhóm đã thử cả ba:
  - Mô hình ngôn ngữ–thị giác tốn hàng chục giây GPU mỗi ảnh và chưa thêm tín hiệu rõ.
  - DINOv3 không hơn đặc trưng đơn giản ở head nào, nên bản khóa không dùng.
  - Đặc trưng từ YOLO rẻ, chạy được trên CPU, và đủ để chọn cách kiểm cho từng ảnh.
- Kết cảnh: ô ③ Giải pháp được điền "Head A (khung sai) + B1/B2 (vùng sót) → chọn 1/513 cách kiểm, lô ≤ 5% lỗi".

### Phần 4 · Demo trực tiếp (≈ 2:00) — phần quan trọng nhất

**4.1 · Thứ Năm · Thử ngay: chạy web ALCE trên ảnh BDD100K**

- Bố cục "Thử ngay": trái là ảnh đầu vào kèm nhãn máy; phải là giao diện web ALCE V5.
- Các bước đánh số trên màn:
  1. Mở trang **Kế hoạch lô ảnh**, chọn một lô ảnh mẫu BDD và mục tiêu chất lượng **5%**.
  2. Xem kế hoạch của cả lô: lỗi ban đầu → lỗi sau kế hoạch, tổng thời gian mô phỏng, phân bổ Chỉnh sửa / Gán từ đầu / Duyệt nhanh.
  3. Bấm vào một ảnh → trang **Kiểm tra ảnh**: khung bị đánh dấu nghi sai, vùng nghi sót vật, và phương án được chọn.
  4. Bấm **Tạo task CVAT cho lô** → mở CVAT, thấy task kèm vùng cần soi (`alce_check_region`).
- Chèn quay màn hình thật vào panel phải, có tag vàng "giây mô phỏng, không phải giờ đo".
- Phóng to 2–3 khoảnh khắc đáng giá:
  - Ảnh trông ổn nhưng có **một người đi bộ bị sót**: vùng đó được tô, ảnh được đưa vào Chỉnh sửa có dẫn hướng vùng.
  - Ảnh nhãn máy **sai quá nhiều**: đề xuất Gán từ đầu, vì sửa còn lâu hơn vẽ lại.
- Quay lại đúng **sự cố mở màn ở 0.1**, tag chuyển từ đỏ sang xanh:
  - Ảnh 30 xe đúng hết → ít khung bị nghi, kiểm nhanh.
  - Ảnh 4 xe bị sót hết → nhiều vùng nghi sót, kiểm kỹ hoặc gán từ đầu.
- Kết cảnh: ô ④ Demo được điền "Kế hoạch cho cả lô + soi từng ảnh + gửi task sang CVAT".

### Phần 5 · Kết quả & checkpoint (≈ 1:00)

**5.1 · Thứ Sáu: báo cáo kết quả**

- Panel số liệu (10.000 ảnh kiểm tra, mục tiêu 5%):

  | Cách làm | Thời gian/ảnh (mô phỏng) | Lỗi còn lại của lô |
  |---|---|---|
  | Gán tay toàn bộ | 271,2 s | 1,98% |
  | Một cách kiểm cho mọi ảnh | 183,2 s | 4,84% |
  | **ALCE (chọn riêng từng ảnh)** | **169,8 s** | **4,53%** |
  | Biết trước đáp án (cận trên) | 138,7 s | 4,63% |

- Một biểu đồ cột đơn giản: mức giảm thời gian so với một cách kiểm cố định ở ba mục tiêu: −11% (10%), −7% (5%), −17% (2%).

**5.2 · Ô ⑤ của hồ sơ**

- Hồ sơ hiện đầy đủ 5 ô, mỗi ô một dòng số liệu cụ thể. Ô ⑤: "Mục tiêu 5%: 169,8 s/ảnh, lỗi 4,53% · nhanh hơn cách kiểm cố định 7% · đạt cả ba mục tiêu 10% / 5% / 2%".
- Thoại **anh Kiên**: "Giờ thì trả lời được câu hỏi sáng Thứ Hai rồi. Ảnh đông mà đúng thì lướt, ảnh vắng mà sai thì soi kỹ."
- Thoại **Minh**: "Nhưng vẫn còn hai chỗ chưa được.
  - Thời gian là mô phỏng, tính từ nhãn gốc và đơn giá trong các paper, chưa đo trên người thật.
  - Mục tiêu 5% chỉ đúng cho cả lô: vẫn có khoảng 10% số ảnh còn trên 10% lỗi. So với trường hợp biết trước đáp án, ALCE mới lấy được khoảng 30% phần tiết kiệm tối đa.

  Bước tiếp theo, nhóm em sẽ thêm tín hiệu về vật bị sót, như cho YOLO nhìn lại ảnh ở 1280 px, và đo thời gian sửa thật trên CVAT."
- Màn kết: ALCE · Auto-Label Correction Estimator, thành viên [tên các thành viên], repo [link repo nhóm].

## 4. Ghi chú dựng video

- **Công cụ**: dựng cảnh hoạt hình bằng PowerPoint / Canva (hiệu ứng xuất hiện từng phần) hoặc trang HTML + screen record; ghép trong CapCut / DaVinci Resolve.
- **Lồng tiếng**: dùng 2 giọng TTS tiếng Việt (một giọng nam cho anh Kiên, một giọng cho Minh tùy nhóm chọn) hoặc tự thu; luôn có phụ đề.
- **Nhịp**: mỗi cảnh 10–25 giây, mỗi lần chỉ hiện một ý mới; giữ bố cục 2 panel cố định để người xem không bị rối.
- **Màu sắc**: nền trắng, panel navy và đen; đỏ = lỗi, xanh lá = đạt, vàng = ghi chú.
- **Font**: sans-serif đậm cho tiêu đề, monospace cho terminal và dữ liệu.
- **Đánh số cảnh** (0.1, 0.2, 1.1…) giúp ghép và sửa dễ hơn.

## 5. Checklist trước khi dựng

- [x] Viết 1 câu mô tả dự án và 1 "sự cố mở màn" cụ thể.
- [ ] Chuẩn bị 1 file dữ liệu mẫu nhỏ để demo: chọn 5 ảnh (ảnh 30 xe đúng hết, ảnh 4 xe sót hết, ảnh sót người đi bộ, ảnh được đề xuất Gán từ đầu, một ảnh dễ) từ bộ ảnh tiêu biểu của web V5.
- [ ] Quay màn hình demo thật (2–3 lần, chọn bản mượt nhất). Quay trên máy có bản V5 (artifact V5 chỉ có trên máy Hiếu): web V5 phải hiển thị quyết định v5-qc ở mục tiêu 5%, và CVAT phải chạy.
- [x] Có ít nhất 3 con số kết quả để điền vào hồ sơ.
- [ ] Viết lời thoại đầy đủ rồi mới tạo giọng đọc.
