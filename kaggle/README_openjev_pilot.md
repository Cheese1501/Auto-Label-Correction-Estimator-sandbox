# Hướng dẫn chạy `openjev_pilot.ipynb` trên Kaggle

Mục đích: kiểm tra xem **openjev** (model NLI mở đọc ảnh, checkpoint `qwen3.5-4b-nli-v2`) có
nhận ra pre-label sai mà LightGBM (B5) bỏ sót hay không.

- **Lần 1 (pilot 200 ảnh, đã xong 13/12):** chấm từng khung trên ảnh cắt, cộng 3 claim "mọi
  người / xe / biển báo đều được đóng khung" trên ảnh overlay. Chỉ claim "missing vehicle" có
  tín hiệu: tương quan 0,14 với phần sai của B5, sát ngưỡng 0,15. 200 ảnh là quá ít để chắc chắn.
- **Lần 2 (bản này):** `CLAIMS = "missing"` chỉ chấm 3 claim trên overlay, khoảng 3 cặp mỗi
  ảnh thay vì khoảng 16. Nhờ vậy chạy hết `estimator_val` (3.972 ảnh) và `calibration` (3.926
  ảnh). Có đủ ảnh thì ghép được vào B5 và đánh giá end-to-end.

## Chuẩn bị

1. **Tải dữ liệu đầu vào lên Kaggle (một lần):**
   - File có sẵn trên máy:
     `data/kaggle_upload/alce-openjev-inputs-v2.zip` (12 MB).
   - Trong file chỉ có manifest và pre-label YOLO của hai tập, **không có nhãn gốc**.
   - Trên Kaggle: **Datasets → New Dataset**, kéo file zip vào, đặt tên
     `alce-openjev-inputs-v2`, chọn **Private**, rồi bấm **Create**.
2. **Mở notebook:**
   - Vào notebook openjev cũ của bạn, hoặc tạo notebook mới bằng **File → Import Notebook**.
   - Lấy file `kaggle/openjev_pilot.ipynb` từ nhánh `sandbox`. Bản mới có dòng
     `CLAIMS = "missing"` ở ô Settings.
   - Nếu là notebook cũ: **File → Import Notebook** để thay bằng bản mới.
3. **Settings:** Accelerator **GPU T4 x2**, Internet **On**.
   - Có 2 GPU thì mỗi tập chạy trên một GPU, song song.
   - Nếu chỉ có x1 vẫn chạy được, hai tập chạy lần lượt.
4. **Add Input** (hai input; ở cột phải bấm **+ Add Input**):
   - **Ảnh BDD:** gõ `solesensei_bdd100k`, lọc **Datasets**, chọn bản của `solesensei`.
   - **Manifest + pre-label:** gõ `alce-openjev-inputs-v2`, lọc **Your Work** hoặc **Datasets**,
     chọn dataset vừa tạo.
   - **Bỏ** input cũ `alce-openjev-inputs` hoặc notebook `alce-predict-and-features` nếu còn
     gắn. Nếu gắn hai nguồn cùng có `data/predictions/estimator_val`, notebook sẽ dừng với lỗi
     "need exactly one predictions folder".
5. Secret `HF_TOKEN` có thể có hoặc không. Không dán token vào chat hay vào notebook.

## Chạy

> Chạy bằng **Save Version → Save & Run All (Commit)**, không chạy tương tác. Phiên tương tác
> bị tắt sau khoảng 40 phút để yên, và output mất theo.

1. Bấm **Save Version**, chọn **Save & Run All**, rồi bấm **Save**.
2. Theo dõi ở tab **Versions** (hoặc **Logs**). Hai ô cần xem:
   - **Sanity check** in dòng `true class preferred on X% of 40 boxes`.
     Lần 1 đã qua; nếu X chỉ khoảng 50% thì dừng và gửi Claude output của ô này.
   - **Score every split** in log của từng tập và tổng số phút.
3. Thời gian dự kiến: vài giờ. Lệnh tự dừng gọn sau 11 giờ (`TIME_LIMIT_HOURS`). Nếu chưa xong:
   - gắn **Output** của version đó làm input,
   - Save Version lần nữa. Notebook sẽ chạy tiếp các ảnh còn thiếu.

## Sau khi xong

1. Ở tab **Output** của version, tải hai file:
   - `data/openjev/openjev_estimator_val_missing.jsonl`
   - `data/openjev/openjev_calibration_missing.jsonl`
2. Đặt cả hai vào `data/openjev/` của repo trên máy, hoặc báo Claude đường dẫn nơi đã tải.
3. Claude sẽ chạy phần còn lại trên máy, vì targets chỉ có trên máy:
   ```
   alce openjev-pilot-report --claims missing --split estimator_val
   ```
   Sau đó ghép vào B5 (stacking), rồi đánh giá end-to-end trên `calibration`.

## Đọc kết quả

Với mỗi đặc trưng `openjev__missing_*`, báo cáo cho bốn số:

- `auroc_bad`: khả năng tách ảnh xấu và ảnh tốt (0,5 = đoán mò).
- `spearman_effort`: mức tương quan với E.
- `spearman_n_add`: mức tương quan với số vật bị sót.
- `spearman_base_effort_residual`: mức tương quan với phần B5 đoán sai.
  **Đây là số quan trọng nhất.**
  - Khoảng 0: openjev không thêm được gì.
  - Từ 0,15 trở lên (theo trị tuyệt đối): ghép vào B5 và đánh giá end-to-end.
