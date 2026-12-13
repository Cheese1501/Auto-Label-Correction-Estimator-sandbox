# Bộ ảnh demo: từ dễ đến khó

Bảy ảnh lấy từ tập **final_test** (thuộc bộ val của BDD100K, 10.000 ảnh), dùng khi
trình diễn ALCE. Mục tiêu đặt ở mức chính: **lỗi còn lại ≤ 5%**.

Ảnh nằm trong thư mục `docs/demo/images/`. Thư mục này **không đưa lên Git**, vì
quyền phân phối ảnh BDD100K chưa được xác minh. Cũng **không tải các ảnh này lên bản
online** (GCP).

## Cách chọn (minh bạch)

Đây là ảnh **chọn tay cho demo**, không phải mẫu đại diện. Mỗi ảnh phải thỏa đủ ba điều kiện:

1. Quyết định của ALCE trùng với quyết định oracle, tức là phương án tốt nhất khi đã biết nhãn thật.
2. Lỗi còn lại thực tế sau phương án ≤ 5%.
3. Giây dự đoán lệch so với giây thực tế (mô phỏng trên nhãn thật) không quá 15%.

Có 2.763 trên 10.000 ảnh thỏa cả ba. Trong nhóm đó, tôi chọn ảnh theo độ khó và điều
kiện chụp: ngày, đêm, tuyết, đông xe. Kết quả tổng thể, gồm cả các ảnh hệ thống đoán
sai, nằm ở trang **Nghiên cứu** của ALCE. Khi trình bày, nói rõ đây là ví dụ minh họa,
không phải độ chính xác chung.

## Danh sách ảnh

Giây là **giây mô phỏng** theo mô hình công việc V5, không phải thời gian đo trên người thật.

| # | Ảnh | Bối cảnh | Nhãn thật / nhãn AI / vật có lỗi | ALCE quyết định | Dự đoán: giây · lỗi còn lại | Thực tế: giây · lỗi còn lại | Gán từ đầu (dự đoán) |
|---|---|---|---|---|---|---|---|
| 1 | `c45e3dc0-3517e269` | Ngày, phố | 5 / 5 / 1 | Duyệt nhanh | 10 s · 4,1% | 11 s · 0,0% | 70 s |
| 2 | `c8fa732b-fbdaa989` | Ngày, cao tốc | 6 / 5 / 1 | Chỉnh sửa | 41 s · 5,0% | 41 s · 0,6% | 104 s |
| 3 | `c0ca172c-5f15e9fb` | Đêm, phố | 17 / 12 / 11 | Chỉnh sửa | 139 s · 3,7% | 139 s · 3,1% | 252 s |
| 4 | `b9fde896-2829683e` | Tuyết, phố | 19 / 17 / 6 | Chỉnh sửa | 126 s · 6,5% | 126 s · 2,9% | 270 s |
| 5 | `bcea7303-fc913f70` | Ngày, ngã tư đông xe | 33 / 24 / 15 | Chỉnh sửa | 278 s · 3,9% | 278 s · 3,1% | 426 s |
| 6 | `c690ecdd-1dd0cb93` | Đêm, phố | 22 / 21 / 22 | Gán từ đầu | 340 s · 0,9% | 339 s · 0,7% | 340 s |
| 7 | `b2046bcf-8bc6a044` | Tuyết, phố đông xe | 36 / 31 / 23 | Gán từ đầu | 478 s · 1,0% | 477 s · 1,0% | 478 s |

Gợi ý câu chuyện khi demo:

- **Ảnh 1–2 (dễ).** Nhãn AI gần đúng, nên ALCE chỉ cần duyệt nhanh, rẻ hơn gán từ đầu khoảng 2,5 đến 7 lần.
- **Ảnh 3–5 (trung bình).** Nhãn AI sai một phần (thiếu vật, lệch khung). ALCE chỉ ra các vùng cần xem, và chỉnh sửa vẫn rẻ hơn gán từ đầu khoảng 35–55%.
- **Ảnh 6–7 (khó).** Gần như mọi vật đều có lỗi. ALCE tự nhận ra rằng sửa nhãn AI không đáng, nên đề xuất gán từ đầu, và nhãn thật xác nhận đây là lựa chọn đúng.

Một ý nhỏ ở ảnh 4: lỗi dự đoán 6,5% cao hơn mục tiêu 5%. Điều này không sai, vì mục
tiêu được tính **cho cả lô**, nên ảnh này được các ảnh khác bù lại.

## Lô demo trên máy

Bảy ảnh đã được tạo sẵn thành lô **"Demo: từ dễ đến khó (7 ảnh BDD100K)"** trên API local
(`batch-4069deb2207d`). Tổng lô ở mục tiêu 5%:

- ALCE: 1.412 s, lỗi còn lại dự đoán 2,7%. Nhãn AI chưa duyệt là 30,1%.
- Gán từ đầu tất cả: 1.952 s, lỗi 2,4%. ALCE tiết kiệm khoảng 28% thời gian.
- Một phương án cố định cho mọi ảnh: 1.283 s, lỗi 4,8%. Phương án này rẻ hơn ALCE ở lô
  này nhưng sát mục tiêu hơn. Lô demo có 2/7 ảnh khó, nhiều hơn hẳn so với tỉ lệ thật
  (khoảng 9%), nên ALCE dồn công cho các ảnh khó. Nếu bị hỏi, trả lời như vậy, đừng giấu.

Nếu lô bị xóa, tạo lại bằng lệnh:

```
POST /v5/batches/sample
{"name": "Demo: từ dễ đến khó (7 ảnh BDD100K)",
 "image_ids": ["c45e3dc0-3517e269", "c8fa732b-fbdaa989", "c0ca172c-5f15e9fb",
               "b9fde896-2829683e", "bcea7303-fc913f70", "c690ecdd-1dd0cb93",
               "b2046bcf-8bc6a044"]}
```

Lô tạo theo cách này dùng ảnh trong tập final_test, nên bật được **chế độ đánh giá** để
so với nhãn thật. Nếu kéo thả file từ `docs/demo/images/` vào ô tải ảnh, ALCE vẫn phân tích
bình thường nhưng không có nhãn thật đi kèm.
