# Hướng dẫn cho thành viên — chuẩn bị và gán nhãn pilot

> Dành cho: 5 người đo pilot (hieu, huy, chi, ducanh, khai), mỗi người làm trên máy của mình.
> Quy tắc gán nhãn: `docs/cvat_guideline.md` (đọc trước khi gán).
> Cần giúp: gửi ảnh chụp màn hình + lệnh đã chạy vào nhóm chat.

## Tổng quan
Với mỗi ảnh, cần biết người gán nhãn thực sự bỏ ra bao nhiêu giây làm việc cho riêng ảnh đó
| Bước | Việc | Thời gian |
|---|---|---|
| 1–4 | Cài đặt, kiểm tra CVAT, nhận gói ảnh | ~30 phút, một lần |
| 5 | Chạy thử 10 ảnh rồi xóa | 5 phút |
| 6 | Tạo task thật | 5 phút |
| 7 | **Vòng khởi động**: 20 ảnh chung, làm trước hạn lead báo | ~20–30 phút |
| 8 | **Đo pilot**: 6 job × ~50 ảnh, chỉ bắt đầu khi lead báo guideline đã khóa | ~17–21 giờ, chia nhiều phiên |

## 1. Cài repo

Cần: Git, Python ≥ 3.11, Docker Desktop.

```
git clone <địa chỉ repo>        # hoặc: git pull  nếu đã có
cd <thư mục repo>
python -m venv .venv
.venv\Scripts\activate          # Windows; macOS/Linux: source .venv/bin/activate
pip install -e ".[pilot]"
alce --help                     # thấy danh sách lệnh là được
```

## 2. Kiểm tra CVAT trên máy mình

CVAT phải là bản **2.74.1** và **bật analytics** (có analytics mới có log thời gian).
Bật Docker Desktop, chạy CVAT như mọi khi, mở http://localhost:8080 và đăng nhập được.

## 3. Tạo access token và file `.env`

1. Trong CVAT: bấm tên tài khoản (góc phải) → **Profile** → **Access tokens** → tạo token mới, **bỏ tick "Read only"**.
2. Tạo file `.env` ở thư mục gốc repo (file này **không** bị commit) với nội dung:
   ```
   ALCE_CVAT_URL=http://localhost:8080
   ALCE_CVAT_ACCESS_TOKEN=<token vừa tạo>
   ```
3. Kiểm tra:
   ```
   alce cvat check
   ```
   Kết quả đúng: `OK: CVAT 2.74.1, analytics on, logged in as '...'`.
   Nếu báo `PROBLEM`: chụp màn hình gửi nhóm, **chưa** làm tiếp.

## 4. Nhận gói ảnh

Lead gửi file `<tên>.zip` (khoảng 15 MB). Giải nén vào thư mục **`outputs\pilot_packages\` bên trong repo** (tạo thư mục nếu chưa có). Thư mục `outputs/` không bị commit, nên ảnh không lọt lên Git.

Code **không tự tìm** gói ảnh: các lệnh bên dưới nhận đường dẫn qua `--package`.

Kiểm tra: trong `outputs\pilot_packages\<tên>\` phải thấy **`package.json` nằm ngay bên trong**, cùng `prelabels.json`, `manifest.csv`, `warmup\`, `correct\`, `manual\`.
Windows "Extract All" hay tạo thừa một tầng (`<tên>\<tên>\`): nếu vậy, chuyển nội dung lên một tầng.
**Không** đổi tên hay xóa file trong đó.

## 5. Chạy thử (10 ảnh) rồi xóa

```
alce cvat setup --package outputs\pilot_packages\<tên> --limit 10
```
Mở một link job in ra, thấy ảnh và box là được. Sau đó xóa:
```
alce cvat delete --package outputs\pilot_packages\<tên> --test
```
Lệnh chỉ xóa task tên `alce-pilot-<tên>-...-test`, không đụng task khác trong CVAT của bạn.

## 6. Tạo task thật

```
alce cvat setup --package outputs\pilot_packages\<tên>
```
Tạo 3 task:

| Task | Nội dung | Job |
|---|---|---|
| `alce-pilot-<tên>-warmup` | 20 ảnh khởi động, có box YOLO | 1 |
| `alce-pilot-<tên>-correct` | ảnh nhánh **Correct**, có box YOLO, sửa lại | 4 |
| `alce-pilot-<tên>-manual` | ảnh nhánh **Manual**, ảnh trống, vẽ từ đầu | 2 |

Lưu lại danh sách link job lệnh in ra.

## 7. Vòng khởi động (làm trước)

- Làm job của task **warmup**: 20 ảnh, giống nhau cho cả 5 người.
- Mục đích: làm quen và để nhóm so cách làm của mọi người. Thời gian **không** tính vào dữ liệu.
- Xong: **Save** → **Menu → Finish the job**, báo lead.

## 8. Đo pilot (chỉ khi lead báo bắt đầu)

**Thứ tự job** (xen kẽ để không làm một nhánh liền một mạch):

> correct 1 → correct 2 → manual 1 → correct 3 → correct 4 → manual 2

Trong mỗi job:
1. Làm **lần lượt từ ảnh đầu**, chuyển ảnh bằng **F** (sau) / **D** (trước). Không nhảy cóc, không bỏ ảnh.
2. **Ctrl+S** sau mỗi ảnh hoặc vài ảnh.
3. Hết job: Save → **Menu → Finish the job**.

Quy tắc đo:
- Mỗi phiên (một lần ngồi làm liên tục) **≤ 60 phút**, sau đó nghỉ **≥ 10 phút** rồi mới làm phiên sau. Một ngày làm bao nhiêu phiên cũng được, ai xong sớm thì nghỉ sớm.
- Muốn nghỉ thì **làm xong ảnh đang mở** rồi mới nghỉ.
- Không làm việc khác khi đang mở job: không điện thoại, không chat, không tab khác.
- Làm đúng như gán nhãn thật: không cố nhanh, không cố kỹ quá mức.
- Nhắc lại quy tắc dễ sai nhất: **box ôm toàn bộ vật, kể cả phần bị che**; pickup = `truck`; người đi xe = `rider` + box xe riêng; vật < 10 px bỏ qua.

**Dừng giữa job và làm tiếp** (hết phiên, mệt, có việc):
1. Làm xong ảnh đang mở (việc gấp thì dừng ngay cũng được, thỉnh thoảng thôi).
2. **Ctrl+S**, rồi ghi lại số ảnh đang làm (ví dụ "correct 2, ảnh 23"). **Không** bấm Finish the job.
3. Đóng tab.
4. Khi quay lại: mở lại link job, **nhảy ngay** tới ảnh còn dở bằng cách gõ số ảnh vào ô số khung hình ở thanh trên, nhấn Enter. Không lướt xem lại các ảnh đã làm (vài giây xem lại sẽ bị tính vào các ảnh đó).

Thời gian đi vắng tự bị loại (khoảng không thao tác > 60 s); ảnh đang dở được cộng tiếp đúng vào ảnh đó.

## 9. Xuất thời gian gửi lead

Khi lead yêu cầu (thường là cuối mỗi ngày làm, và lần cuối khi xong cả 6 job):
```
alce cvat export-times --package outputs\pilot_packages\<tên>
```
- Lệnh tải log sự kiện từ CVAT của bạn vào `outputs\cvat_events\` (file này có **email**, **không** gửi đi), rồi tính số giây từng ảnh vào `outputs\cvat_times_<tên>.parquet`.
- Gửi lead **chỉ** file `cvat_times_<tên>.parquet` (không chứa email).
- Mỗi job in ra "per-image sum" và "CVAT working_time": hai số phải gần nhau (lệch vài giây). Lệch nhiều thì báo lead.
- Ảnh đang mở của job **chưa** Finish được đánh dấu `in_progress` và chưa tính; lần xuất sau (khi đã làm tiếp) nó sẽ được tính. Xuất lại bao nhiêu lần cũng được, file mới thay file cũ.
- Thêm `--show-images` để xem số giây từng ảnh.

### Kiểm tra bằng đồng hồ bấm tay (P3-T4, chỉ người được lead nhờ)

1. `alce cvat setup --package outputs\pilot_packages\<tên> --limit 10` (nếu chưa có task `-test`).
2. Mở job của `alce-pilot-<tên>-correct-test`, làm 10 ảnh như thật. Mỗi ảnh bấm đồng hồ: **bắt đầu** khi ảnh hiện ra, **dừng** ngay lúc bấm F sang ảnh sau; ghi lại giây từng ảnh (frame 0–9). Hết 10 ảnh: Save → Finish the job.
3. `alce cvat export-times --package outputs\pilot_packages\<tên> --test --show-images`
4. Gửi lead bảng 2 cột: đồng hồ / số lệnh in ra, cho 10 ảnh. Đạt khi tổng lệch ≤ 10%.
5. Xóa: `alce cvat delete --package outputs\pilot_packages\<tên> --test`.

Lead gộp file của cả nhóm: đặt các `cvat_times_<tên>.parquet` vào `outputs\cvat_times\` rồi chạy `alce pilot merge-times` → `outputs\cvat_times.parquet`.

## Lỗi thường gặp

| Thông báo | Cách xử lý |
|---|---|
| `CVAT credentials missing` | Chưa có `.env` hoặc chưa lưu (Ctrl+S) |
| `403 Forbidden` khi setup | Token đang "Read only": tạo token mới bỏ tick đó |
| `PROBLEM: CVAT version …` | Cài đúng CVAT 2.74.1 |
| `PROBLEM: analytics is off` | Chạy CVAT kèm phần analytics (có container `cvat_clickhouse`, `cvat_vector`) |
| Lỗi không tìm thấy `package.json` | Sai đường dẫn `--package`, hoặc giải nén thừa một tầng thư mục (xem bước 4) |
| `tasks already exist` | Đã tạo rồi. Muốn làm lại: `alce cvat delete --package outputs\pilot_packages\<tên>` (**mất** phần đã gán), hỏi lead trước |
