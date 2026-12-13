# Hướng dẫn chạy `train_estimator.ipynb` trên Kaggle (cho người mới)

Notebook này huấn luyện LightGBM (các biến thể B4–B7) để đoán chất lượng pre-label, `p_bad`, số thao
tác sửa và **mới:** effort E và mức Low/Medium/High. Code lấy từ nhánh `sandbox`. Chỉ cần CPU.

**Vì sao không dùng GPU:** LightGBM cài sẵn trên Kaggle chỉ chạy CPU (bản GPU phải tự build lại);
dữ liệu ở đây nhỏ (~12.000 ảnh) nên GPU gần như không nhanh hơn, lại làm kết quả khó lặp lại; phiên
GPU của Kaggle cũng chỉ có 4 nhân CPU như phiên CPU. Chọn GPU chỉ tốn quota.

## Bước 0. Điều kiện

- Notebook `alce-build-targets` của bạn đã **Save Version** thành công (tab Output có
  `data/targets/targets.parquet`).
- Bạn xem được notebook `ngtrungh2005/alce-predict-and-features` (chứa đặc trưng DINOv3).

## Bước 1. Tải file notebook về máy

1. Mở https://github.com/Cheese1501/Auto-Label-Correction-Estimator-sandbox/blob/sandbox/kaggle/train_estimator.ipynb
2. Bấm **Download raw file** (mũi tên tải xuống, góc phải trên khung code).

## Bước 2. Tạo notebook trên Kaggle

1. https://www.kaggle.com/code → **+ New Notebook**.
2. **File → Import Notebook** → chọn file `train_estimator.ipynb` → **Import**.
3. Đổi tên notebook (góc trái trên) thành `alce-train-estimator`.

## Bước 3. Cài đặt phiên (khung bên phải)

- **Accelerator: None**.
- **Internet: On**.
- Không cần Secrets.

## Bước 4. Gắn **hai** input

Khung bên phải → **Input** → **+ Add Input**, bộ lọc **Notebooks**, thêm lần lượt:

1. `alce-build-targets` — **của bạn** (`schemecheese`). Đây là nhãn mới (schema 3.2).
2. `alce-predict-and-features` — **của `ngtrungh2005`** (bản đã chạy ngày 08/12). Đây là đặc trưng.
   Không chọn bản fork của bạn (chưa chạy, không có dữ liệu).

Input của `ngtrungh2005` cũng chứa một `targets.parquet` **cũ**; notebook tự nhận ra (đọc số phiên bản
schema) và chỉ dùng bản 3.2 của bạn, nên không cần xóa gì.

## Bước 5. Chạy thử nhanh (khuyên làm)

Huấn luyện đủ 4 biến thể có thể mất từ khoảng nửa giờ đến vài giờ (chưa đo được trên dữ liệu
thật). Để bắt lỗi sớm:

1. Ở ô "Settings" (ô code đầu tiên), sửa `VARIANTS = ""` thành `VARIANTS = "B5_operation"`.
2. Bấm **Run All**. Ô "Pick the inputs" in ra `targets found: {... '3.2' ...}`, số phần đặc trưng mỗi
   tập và danh sách nhóm đặc trưng (phải có `dinov3_global`, có thể có `dinov3_dense`).
3. Ô "The step itself" chạy lâu nhất; xong sẽ in thời gian (`train-estimator took ... minutes`).
4. Ô "Summary" in bảng chỉ số và ma trận nhầm lẫn của B5.

Nếu chạy thử thành công: sửa lại `VARIANTS = ""` (để huấn luyện tất cả).

## Bước 6. Chạy thật và lưu (bắt buộc)

1. **Save Version** → **Save & Run All (Commit)** → **Save**.
2. Có thể đóng trình duyệt; Kaggle chạy nền (tối đa 12 giờ). Xem tiến độ ở tab **Versions**.
3. Khi xong (*Successful*): tab **Output** phải có `models/estimator/<biến thể>/` với
   `estimator.pkl`, `metrics.json`, `out_of_fold_estimator_train.parquet`,
   `predictions_estimator_val.parquet`, `predictions_calibration.parquet`,
   `predictions_final_test.parquet`.

## Bước 7. Báo lại

Nhắn "xong" trong cuộc trò chuyện: Claude đọc log và kết quả qua API Kaggle (chỉ đọc) và giải thích.
Không dán token/khóa API vào chat.

## Đọc bảng kết quả (ô "Summary", đo trên `estimator_val`)

| Cột | Nghĩa | Tốt khi |
|---|---|---|
| `E_mae` | Sai số tuyệt đối trung bình của E dự đoán | Nhỏ (E nằm trong 0–1) |
| `E_spearman` | Xếp hạng ảnh theo E dự đoán có đúng thứ tự E thật không | Gần 1 |
| `level_kappa` | Độ khớp mức Low/Medium/High (nhầm Low↔High bị phạt nặng hơn) | Gần 1; > 0,4 là khá |
| `level_balanced_acc` | Độ chính xác trung bình của 3 mức (không thiên lớp đông) | Lớn hơn 0,33 (đoán bừa) |
| `level_recall_high` | Trong ảnh High thật, bao nhiêu % được đoán High | Càng cao càng tốt |
| `cut_E_*` | Cùng chỉ số nhưng mức lấy bằng cách cắt E dự đoán ở 0,2 / 0,5 | So với `level_*` để chọn cách |
| `bad_auroc`, `critical_miss_auroc` | Phân biệt ảnh có lỗi nghiêm trọng / sót người | Gần 1; 0,5 = đoán bừa |

## Lỗi thường gặp

| Thông báo lỗi | Nguyên nhân | Cách sửa |
|---|---|---|
| `need exactly one targets.parquet with schema 3.2` | Chưa gắn `alce-build-targets`, hoặc notebook đó chưa Save Version | Bước 0 và bước 4 |
| `need exactly one data/features input` | Chưa gắn input của `ngtrungh2005`, hoặc gắn hai input có đặc trưng | Bước 4; xóa input thừa (⋮ → Remove) |
| `failed: git clone ...` | Internet tắt | Bật Internet On rồi Run All lại |
| `features of ... do not cover exactly its images` | Đặc trưng và nhãn đến từ hai lần chia tập khác nhau | Báo nhóm; không tự sửa |
| `skip B7_dinov3_dense: missing feature groups` | Lần trích đặc trưng không có phần dense | Bình thường; B4–B6 vẫn chạy |
| Ô `alce config paths` lỗi | Cài thư viện thất bại | Thêm ô `print(install_log)`, gửi lỗi cho Claude |
| Phiên dừng ở 12 giờ | Quá giới hạn Kaggle | Chạy từng biến thể: `VARIANTS = "B6_dinov3_global"` rồi lần sau biến thể khác |

## Thêm: biến thể B8 (ý kiến thứ hai 1280 px)

Nếu đã chạy `alce-second-opinion` (xem `README_second_opinion.md`), gắn output của nó làm **input thứ
ba** và đặt `VARIANTS = "B5_operation,B8_second_opinion"`. Notebook tự nối đặc trưng mới và ô "B8 vs
B5" in kết luận so sánh (`decision`). Không gắn input này thì B8 được bỏ qua, các biến thể khác chạy
như cũ.
