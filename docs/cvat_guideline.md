# Hướng dẫn gán nhãn CVAT cho pilot — BẢN NHÁP (P0-T5)

> Trạng thái: **nháp**. Chốt ở P0-T7 / P3-T1 (I9). Sau khi chốt, mọi thay đổi phải ghi mục 13 của `PROJECT_PLAN.md`, và ảnh đã đo trước thay đổi **không** được trộn với ảnh đo sau.
> Các chỗ đánh dấu ⚠ là điểm nhóm cần quyết.

## 1. Mục đích

Pilot đo **mất bao nhiêu giây để người sửa xong một ảnh**. Số giây này là nhãn thật để huấn luyện và kiểm tra mô hình T_sửa / T_vẽ_mới. Vì vậy:
- Làm **đúng như khi gán nhãn thật**: không cố làm nhanh, không cố làm kỹ quá mức.
- **Không làm việc khác** khi đang mở job (điện thoại, chat, tab khác). Cần nghỉ thì làm xong ảnh hiện tại rồi mới nghỉ.

## 2. Giao thức đo

| Quy tắc | Giá trị |
|---|---|
| Đơn vị đo | **50 ảnh/job**. Thời gian **từng ảnh** lấy từ log sự kiện CVAT: tính từ lúc chuyển tới ảnh đó tới lúc chuyển đi (sự kiện `change:frame`) |
| Thứ tự | Ảnh trong job đã xếp sẵn theo thứ tự ngẫu nhiên của `pilot_manifest.csv`. Làm **lần lượt từ ảnh đầu**, chuyển ảnh bằng phím **F** (sau) / **D** (trước); không nhảy cóc, không bỏ qua ảnh |
| Lưu | **Ctrl+S** sau mỗi ảnh (hoặc vài ảnh). Hết 50 ảnh: Save → Menu → **Finish the job** |
| Khởi động | 20 ảnh đầu tiên của mỗi người **không tính** (làm quen công cụ) |
| Khoảng nghỉ | Khoảng không có sự kiện > 60 s bị loại khỏi thời gian làm việc |
| Phiên | ≤ 60 phút, sau đó nghỉ ≥ 10 phút ⚠ |
| Hai nhánh | **Correct**: có sẵn pre-label YOLO, sửa lại cho đúng. **Manual**: ảnh trống, vẽ từ đầu |
| Ảnh "cả 2 nhánh" | Người làm nhánh Manual **chưa từng thấy** ảnh đó ở nhánh Correct (phân người khác) ⚠ chốt ở P3-T1 |
| Ảnh làm đôi (15%) | Hai người làm độc lập cùng một ảnh cùng nhánh, dùng để đo nhiễu giữa người |
| Quay lại ảnh trước | Được phép nếu nhớ ra còn sót; thời gian được cộng dồn đúng vào ảnh đó |
| Nghỉ | Làm **xong ảnh đang mở** rồi mới nghỉ. Nếu lỡ nghỉ giữa chừng, khoảng > 60 s không có thao tác sẽ tự bị loại |

Mỗi người chạy CVAT trên máy của mình (localhost). Mọi người phải dùng **cùng phiên bản CVAT (2.74.1)** và **bật analytics**, nếu không sẽ không có log thời gian.

## 3. Lớp đối tượng (10 lớp BDD)

`pedestrian, rider, car, truck, bus, train, motorcycle, bicycle, traffic light, traffic sign`

| Lớp | Ghi chú |
|---|---|
| pedestrian | Người đi bộ, đứng, ngồi (không ngồi trên xe) |
| rider | Người **đang ngồi trên** xe đạp hoặc xe máy. Vẽ **2 box riêng**: `rider` cho người, `bicycle`/`motorcycle` cho xe. YOLO không có lớp rider nên sẽ gán người đó là `pedestrian`: phải **đổi lớp** sang `rider` |
| car / truck / bus / train | Theo cách hiểu thông thường. Xe bán tải (pickup) = `car` ⚠ theo quy ước BDD |
| motorcycle / bicycle | Cả xe đang dựng (không có người) |
| traffic light | Cả cụm đèn, kể cả đèn nhìn từ phía sau |
| traffic sign | Mọi biển báo giao thông. YOLO chỉ nhận biển *stop*, nên phần lớn biển báo phải **vẽ thêm** |

Không gán nhãn: lane, vùng đi được, đối tượng khác (cây, cột, động vật…).

## 4. Quy tắc box

1. **Ngưỡng kích thước (I6)**: đối tượng có **cạnh ngắn < 10 px** trên ảnh gốc 1280×720 là vùng bỏ qua.
   - Không vẽ box mới cho nó.
   - Nếu pre-label đã có box nằm trên nó thì **để nguyên**, không xóa, không sửa.
   - Mẹo: 10 px gần bằng bề rộng một chữ số trên thanh trạng thái CVAT ở zoom 100% ⚠ cần tìm cách ước lượng dễ hơn.
2. **Box bao sát phần nhìn thấy** của đối tượng ⚠ VERIFY: nhãn BDD 2018 vẽ theo phần nhìn thấy hay cả phần bị che?
3. **Bị che / bị cắt ở mép ảnh**: vẫn vẽ nếu phần nhìn thấy đạt ngưỡng 10 px. Không cần gán thuộc tính occluded/truncated.
4. **Đám đông** (nhiều người hoặc xe chồng lên nhau): vẽ từng đối tượng, không vẽ một box cho cả nhóm.

## 5. Nhánh Correct — sửa pre-label

Pre-label là box của YOLO26 (head o2o, conf ≥ 0.25). Box thuộc lớp COCO không có trong BDD **không** được import. Với mỗi ảnh:

| Thấy gì | Làm gì |
|---|---|
| Box không có đối tượng (FP) hoặc box trùng lặp | Xóa |
| Đối tượng chưa có box (FN) | Vẽ mới, chọn đúng lớp |
| Box đúng đối tượng nhưng lệch hoặc rộng/hẹp rõ rệt | Kéo lại cạnh. Ngưỡng: lệch nhìn thấy được ở zoom 100% (≈ IoU < 0.75) ⚠ |
| Box đúng vị trí nhưng sai lớp | Đổi lớp (vd person → rider) |
| Box gần đúng (lệch vài px) | **Để nguyên**, không mất thời gian chỉnh pixel |

Trình tự gợi ý: nhìn toàn ảnh ở zoom vừa khung, xóa/sửa box sai, rồi quét trái → phải tìm đối tượng còn thiếu, phóng to vùng xa nếu cần.

## 6. Nhánh Manual — vẽ từ đầu

Ảnh không có box nào. Vẽ mọi đối tượng thuộc 10 lớp theo mục 3–4, cùng trình tự quét như trên.

## 7. Câu hỏi còn mở (chốt ở P0-T7 / P3-T1)

- [ ] Phiên ≤ 60 phút và nghỉ bao lâu giữa các phiên
- [ ] BDD vẽ box theo phần nhìn thấy hay toàn bộ đối tượng (đọc tài liệu BDD và xem 20 ảnh fixture)
- [ ] Quy ước pickup/van/SUV thuộc `car` hay `truck` (theo BDD)
- [ ] Cách người gán nhãn ước lượng ngưỡng 10 px nhanh và nhất quán
- [ ] Ngưỡng "lệch rõ rệt" cần sửa: mô tả bằng ví dụ ảnh
- [ ] Ảnh "cả 2 nhánh": phân công để người làm Manual chưa thấy ảnh (mục 14)
- [ ] Mỗi người một CVAT local: kiểm tra mọi máy cùng phiên bản và có bật analytics (spike S4)
- [ ] Ngưỡng coi một ảnh là "bị lướt qua" (không thao tác, hoặc thời gian quá ngắn) để loại khỏi dữ liệu
