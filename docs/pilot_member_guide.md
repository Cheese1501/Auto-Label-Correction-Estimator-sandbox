# Hướng dẫn pilot — lead và thành viên

> Dành cho: lead (phần A) và 5 người đo pilot (hieu, huy, chi, ducanh, khai), mỗi người làm trên máy của mình (phần B).
> Quy tắc gán nhãn: `docs/cvat_guideline.md` (đọc trước khi gán).
> Cần giúp: gửi ảnh chụp màn hình + lệnh đã chạy vào nhóm chat.

## Tổng quan

Mục tiêu: với mỗi ảnh, biết người gán nhãn thực sự bỏ ra bao nhiêu giây làm việc cho riêng ảnh đó.

| Ai | Bước | Việc | Thời gian |
|---|---|---|---|
| Lead | A1–A3 | Tạo 5 file zip, gửi từng người | ~15 phút, một lần |
| Mọi người | B1–B4 | Cài đặt, kiểm tra CVAT, nhận gói ảnh | ~30 phút, một lần |
| Mọi người | B5 | Chạy thử 10 ảnh rồi xóa | 5 phút |
| Mọi người | B6 | Tạo task thật | 5 phút |
| Mọi người | B7 | **Vòng khởi động**: 20 ảnh chung, làm trước hạn lead báo | ~20–30 phút |
| Lead | A4 | Xem vòng khởi động, khóa guideline, báo bắt đầu | — |
| Mọi người | B8 | **Đo pilot**: 6 job × ~50 ảnh, chỉ bắt đầu khi lead báo | ~17–21 giờ, chia nhiều phiên |
| Mọi người | B9 | Xuất file thời gian, gửi lead | 2 phút mỗi lần |
| Lead | A5 | Gộp file thời gian của cả nhóm | 5 phút |

**Mọi lệnh `alce ...` chạy trong terminal, tại thư mục gốc repo, sau khi đã bật venv.**
Mỗi lần mở terminal mới:
```
cd <thư mục repo>
.venv\Scripts\activate          # dòng lệnh hiện "(.venv)" ở đầu là được
```

---

# Phần A — Lead

Lead làm A1–A3 một lần, trước khi thành viên bắt đầu. Nếu lead cũng là người đo thì làm thêm cả phần B như mọi người (bỏ qua B4, xem A3).

## A1. Kiểm tra máy lead có đủ dữ liệu

Lệnh tạo gói đọc 4 thứ. Kiểm tra từng cái:

| Cần | Ở đâu | Kiểm tra |
|---|---|---|
| Ảnh BDD val | `data\bdd100k\images\100k\val\` | `dir data\bdd100k\images\100k\val \| more`: thấy nhiều file `.jpg` |
| Box YOLO | `outputs\yolo_preds.parquet` | `dir outputs\yolo_preds.parquet`. Chưa có: chạy `alce yolo inference --device cuda` |
| Manifest (ảnh nào giao cho ai) | `configs\pilot_manifest.csv` | Đã commit sẵn trong repo, **không** tạo lại |
| Gói Python cho pilot | venv | `pip install -e ".[pilot]"` |

> **Không chạy `alce pilot manifest`.** Manifest chỉ tạo một lần (đã tạo 2026-12-06) và bị khóa bằng sha256 trong `configs/data.yaml`. Chạy lại sẽ báo `exists` và dừng. Sửa tay file này thì mọi lệnh sau báo `sha256 ... != frozen sha256`.

## A2. Tạo 5 file zip

Xem đã có chưa:
```
dir outputs\pilot_packages
```
Nếu đã thấy `chi.zip`, `ducanh.zip`, `hieu.zip`, `huy.zip`, `khai.zip` (mỗi file ~15 MB) thì **bỏ qua bước này**, sang A3.

Chưa có thì chạy:
```
alce pilot package
```
Lệnh làm cho từng người trong danh sách `pilot.annotators` (`configs/data.yaml`):
1. Tạo thư mục `outputs\pilot_packages\<tên>\`, chép vào đó ảnh của người đó (đã đánh số theo thứ tự làm) chia thành `warmup\`, `correct\`, `manual\`, kèm `prelabels.json` (box YOLO), `manifest.csv`, `package.json`.
2. Nén thư mục đó thành `outputs\pilot_packages\<tên>.zip`.

Kết quả đúng (mất khoảng 1–2 phút):
```
hieu: outputs/pilot_packages/hieu.zip (15 MB)
huy: outputs/pilot_packages/huy.zip (15 MB)
chi: outputs/pilot_packages/chi.zip (15 MB)
ducanh: outputs/pilot_packages/ducanh.zip (15 MB)
khai: outputs/pilot_packages/khai.zip (15 MB)
```

Chỉ làm lại gói của một người (ví dụ zip của huy bị hỏng):
```
rmdir /s /q outputs\pilot_packages\huy      # cmd; PowerShell: Remove-Item -Recurse -Force outputs\pilot_packages\huy
del outputs\pilot_packages\huy.zip
alce pilot package --annotator huy
```
Gói tạo lại giống hệt gói cũ (cùng manifest), nên người đó chưa tạo task thì cứ dùng gói mới.

Lỗi hay gặp:

| Thông báo | Cách xử lý |
|---|---|
| `... exists; remove it to rebuild` | Thư mục `<tên>` đã có. Đã có zip thì không cần làm lại. Muốn làm lại: xóa thư mục + zip như trên |
| `FileNotFoundError: ...jpg` | Thiếu ảnh BDD val, hoặc sai đường dẫn `bdd_images` trong `configs/paths.yaml` |
| Không đọc được `yolo_preds.parquet` | Chạy `alce yolo inference --device cuda` trước |
| `sha256 ... != frozen sha256` | `configs/pilot_manifest.csv` bị sửa: `git checkout configs/pilot_manifest.csv` |

## A3. Gửi gói cho từng người

- Mỗi người **chỉ nhận zip của mình** (`huy.zip` cho huy, ...). Gửi qua Google Drive hoặc chat nhóm.
- **Không** commit zip hay thư mục `outputs\` lên Git (ảnh BDD không được đưa lên repo).
- Gửi kèm link tới file hướng dẫn này, và hạn làm vòng khởi động (B7).
- Lead cũng là người đo: **không** cần giải nén gì, thư mục `outputs\pilot_packages\<tên lead>\` đã có sẵn từ A2. Làm phần B, bỏ qua B4.

## A4. Sau vòng khởi động: khóa guideline, báo bắt đầu đo

1. Khi cả 5 người báo xong warmup: mỗi người mở task `alce-pilot-<tên>-warmup` trên CVAT của mình, chụp hoặc chia sẻ màn hình vài ảnh để cả nhóm so cách vẽ box. Chỗ nào làm khác nhau thì thống nhất và ghi vào `docs/cvat_guideline.md`.
2. Commit guideline, báo nhóm "guideline đã khóa, bắt đầu đo". Từ lúc này **không** sửa guideline nữa (bất biến I9).
3. Mỗi cuối ngày làm, nhắc mọi người chạy B9 và gửi file.

## A5. Gộp thời gian cả nhóm

1. Tạo thư mục `outputs\cvat_times\` (nếu chưa có), chép vào đó các file thành viên gửi: `cvat_times_hieu.parquet`, `cvat_times_huy.parquet`, ... (giữ nguyên tên file). File của lead nằm sẵn ở `outputs\cvat_times_<tên lead>.parquet` sau khi chạy B9: chép vào cùng thư mục.
2. Chạy:
   ```
   alce pilot merge-times
   ```
3. Kết quả đúng: mỗi file một dòng `cvat_times_<tên>.parquet: <số> rows`, rồi bảng tổng hợp, và file `outputs\cvat_times.parquet`.

Chạy lại bao nhiêu lần cũng được (mỗi ngày gộp một lần khi có file mới); file mới thay file cũ.

| Thông báo | Nghĩa | Cách xử lý |
|---|---|---|
| `no cvat_times_*.parquet in ...` | Thư mục trống hoặc sai tên file | Kiểm tra bước 1 |
| `<file>: exported from another pilot manifest` | Người đó dùng gói cũ/khác | Hỏi người đó đã giải nén zip nào |
| `<file>: comes from -test tasks, not the pilot` | Người đó xuất từ task chạy thử (`--test`) | Bảo họ chạy lại B9 **không** có `--test` |
| `<file>: N rows not in the pilot manifest` | File lẫn ảnh không thuộc pilot | Báo trong nhóm, kiểm tra cùng người đó |

---

# Phần B — Thành viên (mọi người đo, kể cả lead)

## B1. Cài repo

Cần: Git, Python ≥ 3.11, Docker Desktop.

Code pilot nằm ở nhánh **`dev`** (nhánh `main` chưa có), nên phải clone đúng nhánh:
```
git clone -b dev https://github.com/HieuGit05/Auto-Label-Correction-Estimator.git
cd Auto-Label-Correction-Estimator
git branch --show-current       # phải in ra: dev
python -m venv .venv            # chỉ lần đầu
.venv\Scripts\activate          # Windows; macOS/Linux: source .venv/bin/activate
pip install -e ".[pilot]"
alce --help                     # thấy danh sách lệnh (config, bdd, yolo, ..., pilot, cvat) là được
```
`alce` báo "not recognized": quên bật venv (dòng lệnh phải có `(.venv)` ở đầu).
Đã clone từ trước: `git checkout dev`, `git pull`, rồi chạy lại `pip install -e ".[pilot]"`.
Không có quyền clone: báo lead thêm tài khoản GitHub của bạn vào repo.
Thành viên chỉ chạy lệnh, **không** commit hay push gì.

## B2. Kiểm tra CVAT trên máy mình

CVAT phải là bản **2.74.1** và **bật analytics** (có analytics mới có log thời gian).
Bật Docker Desktop, chạy CVAT như mọi khi, mở http://localhost:8080 và đăng nhập được.

## B3. Tạo access token và file `.env`

1. Trong CVAT: bấm tên tài khoản (góc phải) → **Profile** → **Access tokens** → tạo token mới, **bỏ tick "Read only"**. Copy token (chỉ hiện một lần).
2. Tạo file `.env` ở thư mục gốc repo (cùng chỗ với `pyproject.toml`; file này **không** bị commit). Cách dễ: mở VS Code, New File, dán nội dung dưới, lưu tên `.env`.
   ```
   ALCE_CVAT_URL=http://localhost:8080
   ALCE_CVAT_ACCESS_TOKEN=<token vừa tạo>
   ```
   Dùng Notepad thì khi lưu chọn "Save as type: All files", nếu không sẽ thành `.env.txt`.
3. Kiểm tra:
   ```
   alce cvat check
   ```
   Kết quả đúng: `OK: CVAT 2.74.1, analytics on, logged in as '<tài khoản của bạn>'`.
   Nếu báo `PROBLEM`: chụp màn hình gửi nhóm, **chưa** làm tiếp.

## B4. Nhận gói ảnh (lead bỏ qua bước này)

Lead gửi file `<tên>.zip` (khoảng 15 MB).

1. Tạo thư mục `outputs\pilot_packages\` **bên trong repo** nếu chưa có. Thư mục `outputs/` không bị commit, nên ảnh không lọt lên Git.
2. Giải nén zip vào đó. Trong zip đã có sẵn thư mục `<tên>\`, nên cách chắc nhất: chuột phải zip → Extract All → ô đích gõ `<thư mục repo>\outputs\pilot_packages` (bỏ phần tên mà Windows tự thêm vào cuối).
3. Kiểm tra: phải có `outputs\pilot_packages\<tên>\package.json` (**`package.json` nằm ngay bên trong** thư mục `<tên>`), cùng `prelabels.json`, `manifest.csv`, `warmup\`, `correct\`, `manual\`.
   Nếu thấy `outputs\pilot_packages\<tên>\<tên>\package.json` (thừa một tầng): chuyển nội dung tầng trong lên một tầng.

**Không** đổi tên hay xóa file trong đó. Code **không tự tìm** gói ảnh: các lệnh bên dưới nhận đường dẫn qua `--package`.

Trong các lệnh dưới, thay `<tên>` bằng tên của bạn: `hieu`, `huy`, `chi`, `ducanh` hoặc `khai`. Ví dụ với huy: `--package outputs\pilot_packages\huy`.

## B5. Chạy thử (10 ảnh) rồi xóa

```
alce cvat setup --package outputs\pilot_packages\<tên> --limit 10
```
Lệnh tạo 3 task thử tên `alce-pilot-<tên>-warmup-test`, `...-correct-test`, `...-manual-test`, mỗi task 10 ảnh. In ra dạng:
```
alce-pilot-huy-warmup-test: task 12, 10 images, 1 jobs, 85 pre-label boxes
  job 1: http://localhost:8080/tasks/12/jobs/20
...
```
Mở một link `job`, thấy ảnh và (với warmup/correct) box là được. Manual không có box, đúng như vậy.
Sau đó xóa:
```
alce cvat delete --package outputs\pilot_packages\<tên> --test
```
In ra `deleted 3 task(s): [...]`. Lệnh chỉ xóa task tên `alce-pilot-<tên>-...-test`, không đụng task khác trong CVAT của bạn.

## B6. Tạo task thật

```
alce cvat setup --package outputs\pilot_packages\<tên>
```
Mất vài phút (tải ảnh lên CVAT). Tạo 3 task:

| Task | Nội dung | Job |
|---|---|---|
| `alce-pilot-<tên>-warmup` | 20 ảnh khởi động, có box YOLO | 1 |
| `alce-pilot-<tên>-correct` | ảnh nhánh **Correct**, có box YOLO, sửa lại | 4 |
| `alce-pilot-<tên>-manual` | ảnh nhánh **Manual**, ảnh trống, vẽ từ đầu | 2 |

Mỗi task in một dòng tóm tắt và các dòng `job N: http://localhost:8080/tasks/.../jobs/...`.
**Copy toàn bộ phần in ra vào một file ghi chú** để biết link correct 1, correct 2, manual 1, ... Quên thì vào CVAT → **Tasks** → mở task → danh sách job xếp theo thứ tự.

Báo `tasks already exist`: đã tạo rồi, không cần tạo lại.

## B7. Vòng khởi động (làm trước)

- Làm job của task **warmup**: 20 ảnh, giống nhau cho cả 5 người.
- Mục đích: làm quen và để nhóm so cách làm của mọi người. Thời gian **không** tính vào dữ liệu.
- Xong: **Save** → **Menu → Finish the job**, báo lead.

## B8. Đo pilot (chỉ khi lead báo bắt đầu)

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

## B9. Xuất thời gian gửi lead

Khi lead yêu cầu (thường là cuối mỗi ngày làm, và lần cuối khi xong cả 6 job). CVAT phải đang chạy.
```
alce cvat export-times --package outputs\pilot_packages\<tên>
```
- Lệnh tải log sự kiện từ CVAT của bạn vào `outputs\cvat_events\` (file này có **email**, **không** gửi đi), rồi tính số giây từng ảnh vào `outputs\cvat_times_<tên>.parquet`.
- Gửi lead **chỉ** file `outputs\cvat_times_<tên>.parquet` (không chứa email).
- Mỗi job in ra "per-image sum" và "CVAT working_time": hai số phải gần nhau (lệch vài giây). Lệch nhiều thì báo lead.
- Ảnh đang mở của job **chưa** Finish được đánh dấu `in_progress` và chưa tính; lần xuất sau (khi đã làm tiếp) nó sẽ được tính. Xuất lại bao nhiêu lần cũng được, file mới thay file cũ.
- Thêm `--show-images` để xem số giây từng ảnh.

### Kiểm tra bằng đồng hồ bấm tay (P3-T4, chỉ người được lead nhờ)

1. `alce cvat setup --package outputs\pilot_packages\<tên> --limit 10` (nếu chưa có task `-test`).
2. Mở job của `alce-pilot-<tên>-correct-test`, làm 10 ảnh như thật. Mỗi ảnh bấm đồng hồ: **bắt đầu** khi ảnh hiện ra, **dừng** ngay lúc bấm F sang ảnh sau; ghi lại giây từng ảnh (frame 0–9). Hết 10 ảnh: Save → Finish the job.
3. `alce cvat export-times --package outputs\pilot_packages\<tên> --test --show-images`
4. Gửi lead bảng 2 cột: đồng hồ / số lệnh in ra, cho 10 ảnh. Đạt khi tổng lệch ≤ 10%.
5. Xóa: `alce cvat delete --package outputs\pilot_packages\<tên> --test`.

File xuất với `--test` **không** gửi lead làm dữ liệu pilot (lệnh gộp sẽ từ chối). Sau khi thử, chạy lại B9 không có `--test` để ghi đè.

## Lỗi thường gặp (thành viên)

| Thông báo | Cách xử lý |
|---|---|
| `alce` is not recognized | Chưa bật venv: `.venv\Scripts\activate` |
| `CVAT credentials missing` | Chưa có `.env`, chưa lưu, hoặc lưu nhầm thành `.env.txt` |
| `403 Forbidden` khi setup | Token đang "Read only": tạo token mới bỏ tick đó |
| `PROBLEM: CVAT version …` | Cài đúng CVAT 2.74.1 |
| `PROBLEM: analytics is off` | Chạy CVAT kèm phần analytics (có container `cvat_clickhouse`, `cvat_vector`) |
| Không kết nối được `localhost:8080` | Docker Desktop hoặc CVAT chưa chạy |
| Lỗi không tìm thấy `package.json` | Sai đường dẫn `--package`, hoặc giải nén thừa một tầng thư mục (xem B4) |
| `tasks already exist` | Đã tạo rồi. Muốn làm lại: `alce cvat delete --package outputs\pilot_packages\<tên>` (**mất** phần đã gán), hỏi lead trước |
| `no tasks named ... in this CVAT` (export-times) | Chưa tạo task thật (B6), hoặc thừa/thiếu `--test` |
