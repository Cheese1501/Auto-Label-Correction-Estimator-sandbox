# Kịch bản video demo ALCE (bản nháp để duyệt)

- **Thời lượng dự kiến:** khoảng 6 phút 30 giây.
- **Giọng:** một người đọc, chậm, rõ.
- **Hình:** quay màn hình web demo, xen vài khung hình từ slide.
- Chỗ ghi **[CHỜ]** là con số hoặc màn hình chỉ chốt được sau khi có kết quả cuối (B8/B9, `final_test`).
- Chỗ ghi **[CHỌN ẢNH]** là ảnh cần chọn trước khi quay, xem phần "Chuẩn bị trước khi quay" ở cuối.

---

## Cảnh 1. Mở đầu (0:00 – 0:35)

**Hình:** ảnh Times Square với 47 khung. Các khung hiện dần từng cái một, có bộ đếm tăng dần ở góc. Sau đó hiện chữ "≈ 8 phút / ảnh".

**Lời thoại:**
> Đây là một bức ảnh bình thường trong bộ dữ liệu xe tự lái BDD100K. Để dạy máy nhìn đường, có người phải vẽ khung quanh từng vật: từng người đi bộ, từng chiếc xe, từng biển báo.
>
> Riêng ảnh này có 47 khung, tức khoảng tám phút vẽ tay. Cả bộ dữ liệu có một trăm nghìn ảnh như vậy.

---

## Cảnh 2. Vấn đề (0:35 – 1:15)

**Hình:** slide 2. Các thanh thời gian hiện lần lượt, rồi đến ô "thực tế của nhóm".

**Lời thoại:**
> Cách quen thuộc để làm nhanh hơn là cho máy vẽ trước, người chỉ sửa. Các nghiên cứu đo được rằng sửa một khung có sẵn chỉ tốn khoảng một nửa thời gian vẽ mới, còn bấm "đúng" hay "sai" thì nhanh hơn nhiều lần.
>
> Nhưng nhãn máy không phải lúc nào cũng đúng. Khi nhóm cho YOLO gán trước gần ba mươi nghìn ảnh, 99% ảnh có ít nhất một lỗi, và gần một phần tư số ảnh bỏ sót người đi bộ.
>
> Vậy câu hỏi là: trước khi người gán nhãn mở một ảnh, mình có đoán được ảnh đó tốn bao nhiêu công sửa không?

---

## Cảnh 3. Cách ALCE làm (1:15 – 2:05)

**Hình:** sơ đồ pipeline chạy từ trái sang phải:

> Ảnh → YOLO gán trước → "ý kiến thứ hai" (YOLO 1280 px, ảnh lật) → LightGBM → **E** + mức Low/Medium/High + nguy cơ sót người → Giữ nguyên / Sửa / Gán lại → CVAT

**Lời thoại:**
> ALCE nhận một ảnh và nhãn máy vừa gán. Ngoài lần chạy chính, nhóm cho cùng mô hình nhìn ảnh thêm vài lần: ở độ phân giải cao hơn, và trên ảnh lật ngang. Chỗ nào các lần nhìn không khớp nhau thường là chỗ máy đang bỏ sót.
>
> Từ đó, một mô hình LightGBM đoán ra chỉ số công sửa E, từ 0 đến 1. E bằng 0 nghĩa là nhãn máy đúng hết, không phải sửa. E bằng 1 nghĩa là sửa tốn công như vẽ lại từ đầu.
>
> Dựa trên E và nguy cơ sót người đi bộ, hệ thống đề xuất giữ nguyên, sửa, hay gán lại từ đầu, rồi tạo việc trên CVAT cho người gán nhãn.

**Ghi chú:** nếu nhóm không chọn B8/B9, bỏ ý "nhìn ảnh thêm vài lần" và sửa sơ đồ. **[CHỜ]**

---

## Cảnh 4. Demo: một ảnh dễ (2:05 – 2:40)

**Hình:** trang **Phân tích ảnh** → chọn ảnh **[CHỌN ẢNH A: E thấp, mức Low]**. Bật/tắt lớp phủ nhãn máy, rồi chỉ vào ô E, ô mức và ô đề xuất.

**Lời thoại:**
> Đây là trang phân tích. Bên trái là ảnh với nhãn máy. Bên phải là phần ALCE đánh giá.
>
> Với ảnh này, E dự đoán chỉ khoảng [__], mức thấp: nhãn máy gần như đúng hết, người gán chỉ cần lướt qua.
>
> Màn hình cũng cho biết dự kiến phải sửa gì: thêm bao nhiêu khung, chỉnh bao nhiêu khung.

---

## Cảnh 5. Demo: ảnh đông nhưng đúng (2:40 – 3:15). Cảnh quan trọng nhất.

**Hình:** chọn **[CHỌN ẢNH B: rất đông vật (> 25), E thấp]**. Đặt cạnh **[CHỌN ẢNH C: ít vật nhưng sai nhiều, E cao]**.

**Lời thoại:**
> Đây là điều nhóm muốn sửa so với bản đầu. Ảnh này rất đông, hơn [__] vật. Cách đo cũ sẽ coi nó là ảnh khó nhất.
>
> Nhưng nhãn máy ở đây gần như đúng, nên E vẫn thấp.
>
> Ngược lại, ảnh bên cạnh chỉ có vài vật nhưng máy bỏ sót gần hết, nên E cao. ALCE đo công sửa, không đo độ đông.

---

## Cảnh 6. Demo: sót người đi bộ (3:15 – 3:45)

**Hình:** chọn **[CHỌN ẢNH D: có người đi bộ bị sót, p_critical_miss cao]**. Phóng to vào chỗ người bị sót, chỉ vào cảnh báo.

**Lời thoại:**
> Ảnh này trông khá ổn, nhưng máy đã bỏ sót một người đi bộ ở đây.
>
> Với xe tự lái, đây là lỗi nguy hiểm nhất. Vì vậy ALCE có một luật cứng: hễ nguy cơ sót người vượt 10%, ảnh không bao giờ được giữ nguyên, dù các chỉ số khác có tốt đến đâu.

---

## Cảnh 7. Demo: ảnh quá tệ, gán lại từ đầu (3:45 – 4:10)

**Hình:** chọn **[CHỌN ẢNH E: E dự đoán ≥ 0,7]**. Chỉ vào đề xuất "Gán nhãn từ đầu".

**Lời thoại:**
> Còn với ảnh này, nhãn máy sai quá nhiều. E dự đoán trên 0,7, nên hệ thống đề xuất bỏ nhãn máy và vẽ lại từ đầu: người gán đỡ mất công kiểm từng khung sai.

---

## Cảnh 8. Tải ảnh của mình lên (4:10 – 4:35)

**Hình:** bấm **Tải ảnh lên** → chọn một ảnh đường phố ngoài bộ dữ liệu → chờ kết quả.

**Lời thoại:**
> ALCE cũng chạy trên ảnh mới, chưa có nhãn gốc. Tải ảnh lên, vài giây sau đã có nhãn máy, chỉ số E và đề xuất xử lý.

**Ghi chú:** API hiện chưa chạy bước YOLO 1280 px. Nếu nhóm chọn B8/B9 thì phải nối bước đó vào API trước khi quay cảnh này. **[CHỜ]**

---

## Cảnh 9. Cả lô và CVAT (4:35 – 5:15)

**Hình:**
1. Trang **Tổng quan**: số ảnh theo từng luồng, tổng giây dự kiến.
2. Bấm **Chuyển sang CVAT**.
3. Mở CVAT: task đã có sẵn nhãn máy.

**Lời thoại:**
> Ở quy mô cả lô, ALCE chia ảnh thành từng luồng và ước tính tổng công.
>
> Một nút bấm là tạo việc trên CVAT: ảnh cần sửa được nạp sẵn nhãn máy, ảnh cần gán lại thì để trống. Người gán nhãn mở ra là làm được ngay.

---

## Cảnh 10. Kết quả, nói thẳng cả phần chưa làm được (5:15 – 6:10)

**Hình:** trang **Kết quả thí nghiệm**. Ba biểu đồ lần lượt:
1. E theo số vật khi cùng mức hỏng: đường phẳng, so với đường công thức cũ đi lên.
2. B5 so với B8 (và B9) **[CHỜ]**: các thanh AUROC kèm khoảng tin cậy.
3. Đường risk–coverage.

**Lời thoại:**
> Ba kết quả chính.
>
> Một: khi làm hỏng cùng một tỉ lệ vật, E gần như không đổi dù ảnh có bao nhiêu vật, còn cách đo cũ tăng đều theo độ đông.
>
> Hai: cho mô hình nhìn ảnh thêm lần ở độ phân giải cao giúp phát hiện ảnh sót người đi bộ tốt hơn rõ rệt, AUROC từ 0,85 lên 0,89. [CHỜ: thêm kết quả lật ảnh và final_test]
>
> Ba, và nhóm muốn nói thẳng: việc tự động giữ nguyên ảnh với rủi ro dưới 5% thì nhóm chưa làm được. Ngay cả nhóm ảnh an toàn nhất vẫn còn khoảng 10% ảnh có lỗi. Vì vậy hiện tại ALCE vẫn đưa người kiểm mọi ảnh, nhưng cho họ biết trước ảnh nào cần chú ý.

---

## Cảnh 11. Kết (6:10 – 6:30)

**Hình:** lại ảnh Times Square. Lần này mỗi khung tô màu theo mức E dự đoán, kèm tên nhóm.

**Lời thoại:**
> Gán nhãn sẽ luôn cần con người. Điều ALCE làm là giúp người đặt công sức vào đúng chỗ: ảnh nào lướt qua, ảnh nào cần sửa kỹ, ảnh nào nên vẽ lại. Cảm ơn mọi người đã theo dõi.

---

## Chuẩn bị trước khi quay

1. **Chốt mô hình:** B5, B8 hay B9. Cảnh 3, 8, 10 phụ thuộc vào việc này.
2. **Kiểm web dùng mô hình mới:**
   - Nhãn đề xuất phải là "Giữ nguyên / Sửa / Gán từ đầu", không còn "AI hỗ trợ" của bản V3.
   - Mức hiển thị phải lấy từ E, không lấy từ độ đông.
3. **Chọn 5 ảnh mẫu A–E** trên `estimator_val` hoặc `calibration`, **không** lấy từ `final_test`:
   - A: E thấp, ít lỗi.
   - B: rất đông (> 25 vật) nhưng E thấp.
   - C: ít vật nhưng sót nhiều, E cao.
   - D: có người đi bộ bị sót.
   - E: E dự đoán ≥ 0,7.

   Claude có thể lọc sẵn danh sách ảnh ứng viên từ file dự đoán khi có dữ liệu.
4. **Dựng CVAT** để quay cảnh 9. Nếu chưa dựng được, quay màn hình đã chụp trước và nói rõ trong lời thoại.
5. **Kiểm lại các con số trích từ paper** bằng PDF gốc (Su 2012, Adhikari 2018, Papadopoulos 2016).
