# Hướng dẫn cho thành viên — chuẩn bị và gán nhãn pilot

> Dành cho: 5 người đo pilot (hieu, huy, chi, ducanh, khai), mỗi người làm trên máy của mình.
> Quy tắc gán nhãn: `docs/cvat_guideline.md` (đọc trước khi gán).
> Cần giúp: gửi ảnh chụp màn hình + lệnh đã chạy vào nhóm chat.

## Tổng quan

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

Lead gửi file `<tên>.zip` (khoảng 15 MB). Giải nén ra một thư mục cố định, ví dụ `C:\alce\pilot\`, sẽ được `C:\alce\pilot\<tên>\` gồm `warmup\`, `correct\`, `manual\`, `prelabels.json`, `package.json`.
**Không** đổi tên hay xóa file trong đó.

## 5. Chạy thử (10 ảnh) rồi xóa

```
alce cvat setup --package C:\alce\pilot\<tên> --limit 10
```
Mở một link job in ra, thấy ảnh và box là được. Sau đó xóa:
```
alce cvat delete --package C:\alce\pilot\<tên> --test
```
Lệnh chỉ xóa task tên `alce-pilot-<tên>-...-test`, không đụng task khác trong CVAT của bạn.

## 6. Tạo task thật

```
alce cvat setup --package C:\alce\pilot\<tên>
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
- Mỗi phiên **≤ 60 phút**, nghỉ **≥ 10 phút**.
- Muốn nghỉ thì **làm xong ảnh đang mở** rồi mới nghỉ.
- Không làm việc khác khi đang mở job: không điện thoại, không chat, không tab khác.
- Làm đúng như gán nhãn thật: không cố nhanh, không cố kỹ quá mức.
- Nhắc lại quy tắc dễ sai nhất: **box ôm toàn bộ vật, kể cả phần bị che**; pickup = `truck`; người đi xe = `rider` + box xe riêng; vật < 10 px bỏ qua.

Xuất thời gian để gửi lead: lệnh sẽ có ở P3-T4, hướng dẫn bổ sung sau.

## Lỗi thường gặp

| Thông báo | Cách xử lý |
|---|---|
| `CVAT credentials missing` | Chưa có `.env` hoặc chưa lưu (Ctrl+S) |
| `403 Forbidden` khi setup | Token đang "Read only": tạo token mới bỏ tick đó |
| `PROBLEM: CVAT version …` | Cài đúng CVAT 2.74.1 |
| `PROBLEM: analytics is off` | Chạy CVAT kèm phần analytics (có container `cvat_clickhouse`, `cvat_vector`) |
| `tasks already exist` | Đã tạo rồi. Muốn làm lại: `alce cvat delete --package …` (**mất** phần đã gán), hỏi lead trước |
