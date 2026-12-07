# Hướng dẫn gán nhãn CVAT cho pilot — v1 (chốt P0-T7, 2026-12-06)

> Trạng thái: **quy tắc đã chốt** ở P0-T7. P3-T1 chỉ bổ sung **ảnh ví dụ** và kết quả **vòng gán thử chung**, rồi khóa guideline (I9).
> Sau khi khóa, mọi thay đổi phải ghi mục 13 của `PROJECT_PLAN.md`, và ảnh đo trước thay đổi **không** được trộn với ảnh đo sau.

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
| Khởi động = vòng gán thử chung | 20 ảnh **giống nhau cho cả 5 người**, lấy ngoài pilot (từ `stage1_ids`), làm trước khi đo; **không tính** vào dữ liệu. Dùng để so cách làm giữa các người và bổ sung guideline trước khi khóa |
| Khoảng nghỉ | Khoảng không có sự kiện > 60 s bị loại khỏi thời gian làm việc |
| Nghỉ | **Không** giới hạn cứng độ dài phiên hay số phiên mỗi ngày. Thấy mệt hoặc mất tập trung thì nghỉ (làm xong ảnh đang mở trước) |
| Dừng giữa job | Xong ảnh đang mở → Ctrl+S → đóng. Quay lại: mở job, nhảy ngay tới ảnh còn dở (gõ số ảnh), không lướt xem lại ảnh đã làm |
| Hai nhánh | **Correct** (75% ảnh): có sẵn pre-label YOLO, sửa lại cho đúng. **Manual** (25% ảnh): ảnh trống, vẽ từ đầu |
| Người đo | Cả 5 thành viên, chia đều |
| Ảnh "cả 2 nhánh" (10%) | Người làm nhánh Manual **khác** người làm nhánh Correct (không nhớ ảnh) |
| Ảnh làm đôi (15%) | Hai người làm độc lập cùng một ảnh cùng nhánh, dùng để đo nhiễu giữa người |
| Quay lại ảnh trước | Được phép nếu nhớ ra còn sót; thời gian được cộng dồn đúng vào ảnh đó |
| Nghỉ | Làm **xong ảnh đang mở** rồi mới nghỉ. Nếu lỡ nghỉ giữa chừng, khoảng > 60 s không có thao tác sẽ tự bị loại |
| Ảnh bị lướt qua | Ảnh có thời gian < 3 s **và** không có thao tác nào bị loại khỏi dữ liệu (kiểm lại ngưỡng ở P3-T4) |

Mỗi người chạy CVAT trên máy của mình (localhost). Mọi người phải dùng **cùng phiên bản CVAT (2.74.1)** và **bật analytics**, nếu không sẽ không có log thời gian.

## 3. Lớp đối tượng (10 lớp BDD)

`pedestrian, rider, car, truck, bus, train, motorcycle, bicycle, traffic light, traffic sign`

| Lớp | Ghi chú |
|---|---|
| pedestrian | Người đi bộ, đứng, ngồi (không ngồi trên xe) |
| rider | Người **đang ngồi trên** xe đạp hoặc xe máy. Vẽ **2 box riêng**: `rider` cho người, `bicycle`/`motorcycle` cho xe. YOLO không có lớp rider nên sẽ gán người đó là `pedestrian`: phải **đổi lớp** sang `rider` |
| car / truck / bus / train | Theo cách hiểu thông thường. **Xe bán tải (pickup) = `truck`** (giống COCO/YOLO); SUV, van chở người = `car` |
| motorcycle / bicycle | Cả xe đang dựng (không có người) |
| traffic light | Cả cụm đèn, kể cả đèn nhìn từ phía sau |
| traffic sign | Mọi biển báo giao thông. YOLO chỉ nhận biển *stop*, nên phần lớn biển báo phải **vẽ thêm** |

Không gán nhãn: lane, vùng đi được, đối tượng khác (cây, cột, động vật…).

## 4. Quy tắc box

1. **Ngưỡng kích thước (I6)**: đối tượng có **cạnh ngắn < 10 px** trên ảnh gốc 1280×720 là vùng bỏ qua.
   - Không vẽ box mới cho nó.
   - Nếu pre-label đã có box nằm trên nó thì **để nguyên**, không xóa, không sửa.
   - Ảnh ví dụ vật đúng 10 px: bổ sung ở P3-T1.
2. **Box ôm TOÀN BỘ vật, kể cả phần bị che** (ước lượng chỗ vật kết thúc phía sau vật che). Đây là cách BDD vẽ: đã kiểm trên ảnh fixture, ví dụ xe đậu sau xe khác có box kéo ra sau xe che, xe sau đống tuyết có box xuống tới bánh xe bị che. Box YOLO thường chỉ ôm phần nhìn thấy, nên vật bị che nhiều thường phải **nới box ra**.
3. **Bị cắt ở mép ảnh**: box dừng ở mép ảnh. Vật bị che vẫn vẽ nếu nhận ra được nó là gì. **Không** gán thuộc tính occluded/truncated.
4. **Đám đông** (nhiều người hoặc xe chồng lên nhau): vẽ từng đối tượng, không vẽ một box cho cả nhóm.

## 5. Nhánh Correct — sửa pre-label

Pre-label là box của YOLO26 (head o2o, conf ≥ 0.25). Box thuộc lớp COCO không có trong BDD **không** được import. Với mỗi ảnh:

| Thấy gì | Làm gì |
|---|---|
| Box không có đối tượng (FP) hoặc box trùng lặp | Xóa |
| Đối tượng chưa có box (FN) | Vẽ mới, chọn đúng lớp |
| Box đúng đối tượng nhưng lệch hoặc rộng/hẹp rõ rệt | Kéo lại cạnh. Ngưỡng: lệch **nhìn thấy rõ ở zoom vừa khung** (≈ IoU < 0.75). Ảnh ví dụ: bổ sung ở P3-T1 |
| Box đúng vị trí nhưng sai lớp | Đổi lớp (vd person → rider) |
| Box gần đúng (lệch vài px) | **Để nguyên**, không mất thời gian chỉnh pixel |

Trình tự gợi ý: nhìn toàn ảnh ở zoom vừa khung, xóa/sửa box sai, rồi quét trái → phải tìm đối tượng còn thiếu, phóng to vùng xa nếu cần.

## 6. Nhánh Manual — vẽ từ đầu

Ảnh không có box nào. Vẽ mọi đối tượng thuộc 10 lớp theo mục 3–4, cùng trình tự quét như trên.

## 7. Việc còn lại trước khi khóa (P3-T1)

- [ ] Ảnh ví dụ lấy từ nhãn BDD: vật bị che, vật 10 px, rider + xe, pickup, box lệch cần sửa / không cần sửa
- [ ] Vòng gán thử chung 20 ảnh: so kết quả giữa 5 người, bổ sung guideline chỗ làm khác nhau
- [ ] Mỗi người kiểm CVAT local: bản 2.74.1, analytics chạy (`docker ps` có `cvat_clickhouse`, `cvat_vector`)
