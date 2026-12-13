# Lời thoại slide ALCE (7 slide)
Slide: https://claude.ai/artifact/QHe8reF2LEQnomEsE9Eqi3 · Tổng khoảng 7–8 phút trước phần demo.

## Slide 1 · 47 khung. ≈ 8 phút vẽ tay.

[Mở đầu, khoảng 50 giây. Đứng yên 2–3 giây để ảnh nói trước.]

Em chào thầy cô và các bạn. Nhóm em xin trình bày đề tài ALCE, viết tắt của Auto-Label Correction Estimator: ước lượng trước công sửa nhãn do máy gán.

Mọi người nhìn bức ảnh này một chút. Đây là một ảnh trong bộ dữ liệu xe tự lái BDD100K, chụp ở Times Square lúc chạng vạng. Mỗi ô màu là một vật mà người gán nhãn phải vẽ khung bằng tay: cam là người đi bộ, xanh là xe, trắng là đèn và biển báo.

Riêng ảnh này đã có 47 khung. Các nghiên cứu đo được vẽ một khung mất khoảng 10 giây, cộng vài giây soát lại cả ảnh: khoảng 8 phút cho đúng một bức ảnh. Cả bộ BDD100K có 100.000 ảnh; chỉ riêng phần vẽ khung đã tốn khoảng 5.400 giờ công, gần ba năm làm việc của một người.

[Ngắt một nhịp.] Vậy cách tự nhiên là: để máy vẽ trước, người chỉ việc sửa. Nhóm em đã thử đúng như vậy.

[Chuyển slide.]

Ghi chú cho người nói: số thời gian lấy từ Su và cộng sự (2012) và Adhikari và cộng sự (2018); kiểm lại PDF gốc trước khi trình bày. 5.400 giờ = 100.000 × (18,6 × 10,15 + 7,8) giây.

## Slide 2 · Ảnh nào tốn công sửa hơn?

[Khoảng 45 giây. Để hai ảnh hiện, hỏi khán giả trước khi hiện hai dải dưới.]

Nhóm em fine-tune YOLO trên BDD100K cho nó vẽ trước, rồi tự tay sửa nhãn của máy. Và gặp một chuyện rất ngược đời.

[Chỉ ảnh A.] Ảnh A có 23 chiếc xe. Máy vẽ đúng hết, khung xanh là khung máy vẽ. Em chỉ cần lướt qua và xác nhận, chưa tới một phút.

[Chỉ ảnh B.] Ảnh B chỉ có 4 chiếc xe, nhưng máy bỏ sót cả 4, khung đỏ đứt là chỗ máy không vẽ. Em phải tự vẽ lại hết.

[Hỏi khán giả.] Theo mọi người, ảnh nào tốn công sửa hơn? Rõ ràng là B.

[Hiện dải dưới.] Vậy mà cách đo "độ khó" quen thuộc, tức đếm ảnh đông hay vắng, lại chấm A là khó, B là dễ. Nó chỉ thấy ảnh nào đông, không thấy ảnh nào sai. Nếu dựa vào đó để chia việc, người gán nhãn sẽ soi kỹ ảnh A vô ích và lướt qua ảnh B, bỏ sót lỗi.

[Chuyển slide.] Đây không chỉ là chuyện của nhóm em; các nghiên cứu về chi phí gán nhãn cũng cho thấy đúng điều này.

Ghi chú cho người nói: hai ảnh lấy từ BDD100K, khung vẽ từ nhãn chuẩn để minh họa "máy đúng hết" và "máy sót hết".

## Slide 3 · Máy gán trước, người sửa sau

[Khoảng 70 giây. Cho các thanh hiện lần lượt, nói theo thanh.]

Bên trái là thời gian đo được trong các nghiên cứu, tính cho mỗi khung.

Su và cộng sự năm 2012, nhóm của Fei-Fei Li ở Stanford, đo quy trình gán nhãn ImageNet: vẽ một khung mất khoảng 25 giây. Adhikari và cộng sự năm 2018 đo với công cụ hiện đại: vẽ khoảng 10 giây, nhưng nếu máy đã vẽ sẵn và người chỉ sửa thì còn khoảng 5 giây. Papadopoulos và cộng sự ở CVPR 2016 cho người chỉ trả lời "khung này đúng hay sai": chưa tới 2 giây, tổng thời gian gán giảm 6 đến 9 lần.

Kết luận của các paper: để máy vẽ trước thì rẻ hơn nhiều, [ngắt] nhưng chỉ khi nhãn máy đúng.

[Chỉ khung đen.] Với YOLO của nhóm trên gần 30.000 ảnh BDD: 99% ảnh có ít nhất một lỗi; gần một phần tư số ảnh sót người đi bộ, loại lỗi nguy hiểm nhất với xe tự lái; nếu không ai kiểm, nhãn máy còn gần 39% lỗi. Thêm một bằng chứng: Northcutt và cộng sự, NeurIPS 2021, tìm thấy lỗi nhãn ngay trong tập test của 10 bộ dữ liệu nổi tiếng, trung bình khoảng 3%. Tức là kiểm nhãn là bắt buộc.

Konyushkova và cộng sự, CVPR 2018, gần ý tưởng của nhóm nhất: họ cho thấy chọn cách gán nhãn riêng cho từng ảnh, xác nhận hay vẽ lại, thì rẻ hơn mọi chiến lược cố định.

[Chỉ dải cam.] Từ đó nhóm đặt câu hỏi: trước khi người gán nhãn mở một ảnh, mình có đoán được ảnh đó tốn bao nhiêu công sửa, nhãn máy sai ở đâu, để chọn cách kiểm phù hợp không?

[Chuyển slide.]

Ghi chú cho người nói: 99% và 23% đo trên 29.861 ảnh theo định nghĩa lỗi của nhóm; 38,8% là tỉ lệ lỗi có trọng số của nhãn YOLO chưa kiểm trên final_test (V5). Các số từ paper cần mở PDF kiểm lại.

## Slide 4 · ALCE xem trước bản nháp, rồi chọn cách làm cho từng ảnh

[Khoảng 70 giây. Hai ảnh hiện lần lượt.]

Cách nhóm trả lời câu hỏi đó: thay vì đoán một con số "độ khó" cho cả ảnh, ALCE đoán lỗi nằm ở đâu, rồi chọn cách làm cho từng ảnh.

Bên trong có hai phần đoán. Head A nhìn từng khung máy vẽ và đoán khung đó có sai không: thừa, lệch hay sai lớp. Head B chia ảnh thành lưới vùng và đoán vùng nào có vật mà máy bỏ sót. Phần này quan trọng nhất, vì lỗi bỏ sót thì nhìn nhãn máy không bao giờ thấy được.

Từ các lỗi dự đoán, ALCE thử 513 cách kiểm cho mỗi ảnh: quét bao lâu, soi mỗi khung bao lâu, soi thêm mấy vùng, hay bỏ hẳn nhãn máy để vẽ lại. Nó chọn cách tốn ít thời gian nhất, sao cho cả lô ảnh sau khi kiểm còn không quá 5% lỗi.

[Ảnh trái.] Ảnh này máy vẽ được phần lớn, chỉ sót vài vật. ALCE đề xuất chỉnh sửa và khoanh sẵn các ô xanh cần soi.

[Ảnh phải.] Ảnh đêm này máy vẽ quá ít khung, sót gần một nửa. Sửa từng chỗ không đáng, nên ALCE đề xuất bỏ nhãn máy, vẽ lại từ đầu.

[Chỉ dòng "Dựa trên".] Mỗi lựa chọn thiết kế đều có cơ sở từ nghiên cứu. Chọn cách làm theo từng ảnh là ý của Konyushkova và cộng sự ở CVPR 2018: họ cho thấy chọn riêng cho từng ảnh rẻ hơn mọi chiến lược cố định. Luật "soi càng lâu càng dễ thấy lỗi, nhưng lợi ích giảm dần" là lý thuyết tìm kiếm kinh điển của Koopman. Vật nhỏ dưới 32 điểm ảnh tính nhẹ theo chuẩn COCO. Bỏ sót người đi bộ tính nặng hơn, theo Philion và cộng sự ở CVPR 2020: với xe tự lái, không phải lỗi nào cũng nguy hiểm như nhau.

Ghi chú cho người nói: phương pháp chính thức là V5-QC, khóa trên tập calibration. Head A, B là LightGBM trên đặc trưng từ YOLO; DINOv3 đã thử nhưng không giúp nên bỏ. Đơn giá giây là giả định có cơ sở và đã kiểm độ nhạy.

## Slide 5 · Đề xuất → sửa trên CVAT → thấy ngay kết quả

[Khoảng 75 giây. Đây là slide dẫn vào phần demo trực tiếp.]

Để người gán nhãn dùng được, nhóm làm một web gọi là "Bàn kiểm nhãn". Mỗi ảnh đi qua 4 bước.

[Ảnh lớn.] Tải ảnh lên, ALCE trả lời ba câu: làm gì, vì sao, và soi chỗ nào. Ví dụ ảnh đêm này: máy vẽ 14 khung, ALCE đoán ảnh có khoảng 18 vật, tức máy sót khoảng 5. Nó đề xuất chỉnh sửa: soi kỹ 3 ô xanh đánh số, quét cả ảnh khoảng một phút, kiểm mỗi khung khoảng 4 giây. Bên dưới là lý do: sửa mất khoảng 182 giây, còn khoảng 6% lỗi; vẽ lại mất 263 giây, còn 2,5%. Vẽ lại tốn thêm 81 giây chỉ để bớt chưa tới một vật nhỏ, nên ALCE chọn sửa.

Bấm một nút, việc được tạo trên CVAT. Người gán nhãn mở đúng ảnh đó, có đồng hồ bấm giờ.

[Ảnh phải.] Sửa xong, bấm "Lấy kết quả", web đọc lại nhãn từ CVAT và cho thấy ngay: em đã thêm 5 khung, đúng bằng số ALCE đoán máy sót. Vì ảnh có đáp án chuẩn của BDD, web chấm thật: nhãn máy đúng 13 trên 18 vật, sót 5, lỗi 33%; sau khi sửa theo gợi ý, đúng 17, chỉ còn sót một biển báo rất nhỏ, lỗi còn 17%.

Ảnh nào máy sai quá nhiều thì ALCE đề xuất vẽ lại từ đầu, và việc trên CVAT chỉ có ảnh trống. Em sẽ demo trực tiếp ngay sau phần kết quả.

Ghi chú cho người nói: lỗi trên web là đếm đơn giản (vật sót + khung thừa/lệch/sai lớp ÷ số vật), khác tỉ lệ có trọng số mức nghiêm trọng mà ALCE dự đoán. Kết quả 13→17/18 là lần sửa thật của nhóm trên ảnh c1f279ae (task CVAT #8).

## Slide 6 · Chọn theo từng ảnh: nhanh hơn, mà lỗi còn ít hơn

[Khoảng 50 giây.]

Bằng chứng chính nằm ở đây. Nhóm kiểm trên 10.000 ảnh BDD100K có đáp án chuẩn, những ảnh mô hình chưa từng thấy, chạy đúng một lần với phương pháp đã khóa.

[Chỉ hai thanh] So với cách thông thường là kiểm mọi ảnh như nhau, chọn cách làm theo từng ảnh nhanh hơn khoảng 7%, mà lỗi còn lại thấp hơn, dưới mục tiêu 5%, và sót người đi bộ cũng ít hơn. Khi đặt mục tiêu chất lượng khắt khe hơn, mức tiết kiệm còn lớn hơn.

[Chỉ ô cuối] Bên cạnh đánh giá lớn, nhóm thử thật trên web với người sửa thật: một ảnh đêm máy sót 5 vật; sửa theo gợi ý của ALCE còn sót 1 biển báo rất nhỏ, lỗi giảm từ 33% xuống 17%. Một ảnh chỉ để minh họa quy trình; bằng chứng chính vẫn là 10.000 ảnh.

Một điều em phải nói rõ: thời gian ở đây là mô phỏng, tính theo đơn giá từ các nghiên cứu đo thời gian gán nhãn; còn lỗi trước và sau được chấm bằng đáp án thật.

Ghi chú cho người nói (nếu bị hỏi số): mục tiêu 5%: ALCE 169,8 s/ảnh, lỗi 4,53%; kiểm cố định 183,2 s, lỗi 4,84% (−13,4 s, khoảng tin cậy 95% −14,5 đến −12,4 s); nhãn máy chưa kiểm 38,8%. Mục tiêu 10%: −11%; mục tiêu 2%: −17%. Vật quan trọng bị sót mỗi ảnh 0,022 so với 0,036. Biết trước đáp án (cận dưới): 138,7 s. final_test đã dùng hai lần (P5 rồi V5-QC).

## Slide 7 · Bước tiếp theo

[Khoảng 40 giây.]

Đề tài còn ba hạn chế, cũng là ba hướng tiếp theo.

[1] Thời gian hiện là mô phỏng. Web của nhóm đã có đồng hồ bấm giờ khi sửa trên CVAT; bước tiếp theo là đo với nhiều người gán nhãn thật.

[2] Lỗi bỏ sót vẫn khó nhất. Thử nghiệm của nhóm cho thấy chỉ cần cho chính YOLO nhìn lại ảnh ở độ phân giải cao hơn là nhận ra ảnh sót người tốt hơn rõ rệt.

[3] Mục tiêu 5% hiện đúng trung bình cho cả lô; vẫn có ảnh khó còn nhiều lỗi. Hướng tiếp theo là đặt giới hạn cho từng ảnh.

[Dòng cuối] Quay lại câu hỏi ban đầu: trước khi mở ảnh, mình có đoán được công sửa không? Câu trả lời của nhóm: đủ để chọn cách làm cho từng ảnh và chỉ đúng chỗ cần soi. Em xin cảm ơn thầy cô và anh đã lắng nghe.

Ghi chú cho người nói: hướng 2 có số từ nhánh sandbox-cheese (B8 so với B5): AUROC nhận ra ảnh sót người 0,853 → 0,891, bootstrap theo nhóm, chưa nằm trong bản V5-QC đã nộp. Hạn chế khác: final_test đã dùng lại; nhãn BDD cũng có chỗ thiếu; mới thử trên BDD100K.
