# Hướng dẫn chạy `build_targets.ipynb` trên Kaggle (cho người mới)

Notebook này tính lại nhãn huấn luyện (`targets.parquet`, schema 3.1: effort E, mức
Low/Medium/High, lỗi có trọng số) bằng code nhánh `sandbox`. Nó dùng lại pre-label mà bạn cùng nhóm
đã chạy sẵn, nên **không cần GPU, không cần ảnh BDD, không cần token/secret**. Chạy mất vài phút.

## Bước 0. Kiểm tra trước (làm một lần)

- Đăng nhập Kaggle bằng **tài khoản của bạn**.
- Tài khoản phải đã xác minh số điện thoại (Settings → Phone verification), nếu không Kaggle không
  cho bật Internet. Bạn đã chạy được notebook có Internet trước đây thì bỏ qua bước này.
- Bạn phải xem được notebook `ngtrungh2005/alce-predict-and-features` (bạn đã fork được thì đã có
  quyền).

## Bước 1. Tải file notebook về máy

1. Mở https://github.com/Cheese1501/Auto-Label-Correction-Estimator-sandbox/blob/sandbox/kaggle/build_targets.ipynb
2. Bấm nút **Download raw file** (biểu tượng mũi tên tải xuống, góc phải phía trên khung code).
   Máy lưu file `build_targets.ipynb`.

## Bước 2. Tạo notebook trên Kaggle từ file đó

1. Vào https://www.kaggle.com/code → bấm **+ New Notebook**.
2. Trong notebook trống vừa mở: menu **File → Import Notebook** → kéo thả (hoặc chọn) file
   `build_targets.ipynb` vừa tải → **Import**. Các ô code hiện ra thay cho ô trống.
3. Bấm vào tên notebook ở góc trái trên (dạng "notebookxxxx") và đổi thành `alce-build-targets`.

## Bước 3. Cài đặt phiên chạy (khung bên phải, mục **Session options** / **Settings**)

- **Accelerator**: chọn **None** (chỉ CPU; không tốn quota GPU).
- **Internet**: bật **On** (để tải code từ GitHub và cài thư viện).
- Không cần thêm Secrets.

## Bước 4. Gắn dữ liệu đầu vào (Input)

1. Khung bên phải → **Input** → **+ Add Input**.
2. Ô tìm kiếm: gõ `alce-predict-and-features`. Ở bộ lọc phía trên kết quả chọn **Notebooks**
   (có nơi ghi là "Code" hoặc "Notebook Output").
3. Chọn đúng notebook của **ngtrungh2005** (bản đã chạy xong ngày 08/12) → bấm dấu **+** / **Add**.
   **Không** chọn bản fork của bạn (`schemecheese/alce-predict-and-features`): bản đó chưa chạy nên
   không có dữ liệu.
4. Đóng hộp thoại. Mục Input giờ có `alce-predict-and-features`. Chỉ gắn **một** input này
   (không cần gắn bộ ảnh BDD).

## Bước 5. Chạy thử

- Bấm **Run All** (thanh công cụ phía trên, hoặc menu **Run → Run all**).
- Chờ các ô chạy lần lượt (ô đang chạy có vòng xoay; xong có số thứ tự `[1]`, `[2]`...).
- Ô "The step itself" in ra số ảnh mỗi tập, ví dụ `estimator_train: ... images`.
- Ô cuối cùng trước bước dọn dẹp in ra hai bảng: **tỷ lệ Low/Medium/High theo từng tập** và
  **thống kê theo tập** (effort trung bình, tỷ lệ `bad`, `critical_miss`, tỷ lệ phải quét lại...).

Nếu một ô báo lỗi (chữ đỏ), xem bảng "Lỗi thường gặp" bên dưới.

## Bước 6. Lưu kết quả lâu dài (bắt buộc)

Chạy thử ở bước 5 **không giữ lại file** khi đóng phiên. Để có `targets.parquet` dùng cho bước sau:

1. Bấm **Save Version** (góc phải trên).
2. Chọn **Save & Run All (Commit)** → **Save**.
3. Kaggle chạy lại toàn bộ notebook ở chế độ nền (vài phút). Theo dõi ở góc trái dưới hoặc trang
   notebook → tab **Versions**.
4. Khi xong (trạng thái *Successful* / dấu tích xanh): mở notebook → tab **Output**. Phải thấy
   `data/targets/targets.parquet` (cùng `data/predictions/`, `data/manifests/`,
   `data/targets/ground_truth.parquet`).

## Bước 7. Gửi lại cho nhóm / cho Claude

- Chép hai bảng ở ô kiểm tra (bước 5) gửi vào cuộc trò chuyện, **hoặc** chỉ cần báo "đã chạy xong":
  Claude đọc được trạng thái và danh sách file output qua API Kaggle (chỉ đọc).
- **Không** chụp hay dán token/khóa API vào chat.
- Bước sau (huấn luyện LightGBM) sẽ gắn output của notebook `alce-build-targets` này làm Input.

## Lỗi thường gặp

| Thông báo lỗi | Nguyên nhân | Cách sửa |
|---|---|---|
| `expected one 'data/predictions' ... found 0` | Chưa gắn Input, hoặc gắn nhầm bản fork chưa chạy | Làm lại bước 4, chọn bản của `ngtrungh2005` |
| `expected one ... found 2` | Gắn hai input cùng có pre-label | Ở mục Input, bấm ⋮ cạnh input thừa → Remove |
| `failed: git clone ...` | Internet đang tắt | Bước 3: bật Internet On, rồi Run All lại |
| `targets schema 3.0` hoặc khác `3.1` | Code cũ (nhánh khác) đã chạy | Kiểm tra ô Settings: `BRANCH = "sandbox"` |
| Ô `alce --help` lỗi `No such file or directory` | Cài thư viện thất bại | Thêm ô mới, gõ `print(install_log)` để xem lỗi, gửi cho Claude |
| Phiên bị ngắt giữa chừng | Mạng/Kaggle | Bấm **Run All** lại; notebook luôn làm lại từ đầu |
