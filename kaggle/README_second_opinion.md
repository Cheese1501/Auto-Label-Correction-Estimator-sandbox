# Hướng dẫn chạy `second_opinion.ipynb` trên Kaggle (cho người mới)

**Mục đích.** Mô hình hiện tại gần như không thấy được những vật YOLO bỏ sót, vì mọi đặc trưng đều do
chính YOLO (chạy ở 640 px) tự đánh giá mình. Notebook này chạy **lại cùng YOLO đó ở 1280 px**. Ở độ
phân giải cao, YOLO thấy được nhiều vật nhỏ hơn. Khung nào bản 1280 px thấy mà pre-label 640 px không
có là dấu hiệu trực tiếp của vật bị sót. Từ đó tạo nhóm đặc trưng `second_opinion` cho biến thể
**B8** (= B5 + nhóm này). Không dùng nhãn gốc (GT): chỉ so hai lần chạy của detector.

Cần **GPU** (khoảng 30.000 ảnh ở 1280 px). Ước tính khoảng 0,5–2 giờ với GPU T4 x2; chưa đo trên dữ
liệu thật. Kaggle cho mỗi tài khoản khoảng 30 giờ GPU mỗi tuần.

## Bước 0. Điều kiện

- Đăng nhập Kaggle bằng **tài khoản của bạn**, tài khoản đã xác minh số điện thoại (để bật GPU và
  Internet).
- Xem được hai notebook của `ngtrungh2005`: `detector-finetune` và `alce-predict-and-features`.

## Bước 1. Tải notebook

Mở https://github.com/Cheese1501/Auto-Label-Correction-Estimator-sandbox/blob/sandbox/kaggle/second_opinion.ipynb
→ **Download raw file**.

## Bước 2. Tạo notebook trên Kaggle

1. https://www.kaggle.com/code → **+ New Notebook**.
2. **File → Import Notebook** → chọn `second_opinion.ipynb` → **Import**.
3. Đặt tên notebook: `alce-second-opinion`.

## Bước 3. Cài đặt phiên (khung bên phải)

- **Accelerator: GPU T4 x2** (notebook chạy hai nửa dữ liệu song song trên hai GPU; chọn
  **GPU T4** cũng chạy được nhưng lâu gấp đôi). **Không** chọn P100 nếu Kaggle báo không tương thích.
- **Internet: On**.
- Không cần Secrets (repo `sandbox` công khai).

## Bước 4. Gắn **ba** input (Input → + Add Input)

1. Bộ lọc **Datasets**: `solesensei/solesensei_bdd100k` (ảnh BDD100K).
2. Bộ lọc **Notebooks**: `detector-finetune` của **ngtrungh2005** (chứa `best.pt`).
3. Bộ lọc **Notebooks**: `alce-predict-and-features` của **ngtrungh2005** (pre-label 640 px và
   manifest).

Không chọn các bản fork chưa chạy của bạn: chúng không có output.

## Bước 5. Chạy và lưu

Job dài, nên **chạy thẳng bằng Save Version** (phiên tương tác tự tắt sau khoảng 40 phút không thao
tác và mất kết quả):

1. **Save Version** → **Save & Run All (Commit)** → **Save**.
2. Theo dõi ở tab **Versions** / **Logs**. Các mốc trong log:
   - commit đang dùng (dòng `... W11: ...`) và `GPUs: 2`;
   - ô dự đoán in thời gian chạy (`1280 px predictions took ... minutes`);
   - ô đặc trưng in `second-opinion features .../...` cho 4 tập;
   - ô tóm tắt in cho từng tập: số khung "bị bỏ sót" trung bình mỗi ảnh và % ảnh có người bị bỏ sót.
3. Xong (*Successful*): tab **Output** có `data/predictions_second_opinion/` và
   `data/features_second_opinion/`.

## Bước 6. Huấn luyện B8 và so với B5

1. Mở notebook `alce-train-estimator` của bạn → **Edit**.
2. **Add Input** → Notebooks → `alce-second-opinion` **của bạn** (input thứ ba).
3. Ô Settings: `VARIANTS = "B5_operation,B8_second_opinion"` (chỉ hai biến thể cần so, cho nhanh).
4. **Save Version → Save & Run All (Commit)**.
5. Ô "B8 vs B5" in kết quả so sánh; dòng `"decision"` là kết luận:
   - `keep candidate`: B8 tốt hơn có ý nghĩa ở ít nhất một chỉ số chính và không chỉ số chính nào
     kém đi → giữ đặc trưng 1280 px.
   - `keep baseline`: không đủ bằng chứng → giữ B5 (rẻ hơn, không cần GPU).

Lưu ý: notebook huấn luyện cần target schema 3.2 làm bằng bảng chi phí `literature_v2`. Nếu output
`alce-build-targets` của bạn cũ hơn (schema 3.1, hoặc bảng `base_v1`), chạy lại `alce-build-targets`
trước (Save Version), rồi mới chạy bước 6.

## Bước 7. Báo lại

Nhắn "xong" trong cuộc trò chuyện: Claude đọc log và kết quả qua API Kaggle (chỉ đọc). Không dán
token/khóa API vào chat.

## Các chỉ số trong phần so sánh

| Chỉ số | Nghĩa |
|---|---|
| `missed_objects_spearman` | Xếp hạng số vật bị sót dự đoán có khớp thực tế không (chỉ số trọng tâm) |
| `bad_auroc` | Phân biệt ảnh cần sửa với ảnh nhận được |
| `critical_miss_auroc` | Phân biệt ảnh sót người đi bộ / người lái xe |
| `effort_spearman` | Xếp hạng E dự đoán có khớp E thật không |
| `effort_mae` (phụ) | Sai số tuyệt đối trung bình của E |
| `safe_set` | Với 50/100/200 ảnh có `p_bad` thấp nhất: tỉ lệ ảnh xấu thật và cận trên Clopper-Pearson (ACCEPT cần cận dưới 5%) |

Khoảng tin cậy lấy bằng bootstrap theo nhóm session trên dự đoán out-of-fold của `estimator_train`
(không lạc quan vì mỗi ảnh được dự đoán bởi model chưa từng thấy nhóm của nó).

## Lỗi thường gặp

| Thông báo lỗi | Nguyên nhân | Cách sửa |
|---|---|---|
| `no GPU: set Accelerator ...` | Chưa bật GPU | Bước 3 |
| `expected one 'yolo26s_bdd/weights/best.pt'` | Thiếu input `detector-finetune` hoặc gắn hai bản | Bước 4 |
| `expected one 'data/predictions'` | Thiếu input `alce-predict-and-features` hoặc gắn hai bản | Bước 4 |
| Lỗi không tìm thấy file ảnh | Thiếu dataset `solesensei_bdd100k` | Bước 4 |
| `CUDA out of memory` | GPU hết bộ nhớ ở 1280 px | Báo Claude để giảm `second_opinion.batch_size` (đang 8) |
| `failed: git clone` | Internet tắt | Bật Internet On |
| Phiên dừng ở 12 giờ | Quá giới hạn | Chạy lại: các phần đã xong trong phiên mới sẽ phải làm lại; báo Claude để chia nhỏ theo tập |

## Thêm: TTA lật ảnh (biến thể B9)

Cùng notebook, đặt `KINDS = ["flip"]` ở ô Settings (đặt tên notebook `alce-flip-opinion` để giữ
riêng output). YOLO chạy trên ảnh **lật ngang** ở 640 px, khung được lật lại rồi so với pre-label:
vật chỉ thấy ở một chiều là chỗ YOLO không chắc. Nhóm đặc trưng `flip_opinion`, biến thể
**B9 = B8 + flip_opinion**. Trong `alce-train-estimator`, gắn thêm output `alce-flip-opinion` và đặt
`VARIANTS = "B5_operation,B8_second_opinion,B9_flip_opinion"`; ô so sánh in cả B8 vs B5 và **B9 vs B8**
(TTA thêm được gì ngoài 1280 px).
