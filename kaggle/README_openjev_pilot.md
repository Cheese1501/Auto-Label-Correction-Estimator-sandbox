# Hướng dẫn chạy `openjev_pilot.ipynb` trên Kaggle

Mục đích: kiểm tra xem **openjev** (model NLI mở, coach gợi ý) có nhận ra pre-label sai mà model
LightGBM hiện tại bỏ sót hay không. Chạy thử trên khoảng 200 ảnh `estimator_val`. Nếu không có
tín hiệu thì dừng hướng này.

## Chuẩn bị

1. Tạo notebook mới trên Kaggle, chọn **File → Import Notebook** rồi lấy file
   `kaggle/openjev_pilot.ipynb` từ nhánh `sandbox`.
2. **Settings:** Accelerator **GPU T4 x1** (hoặc P100), Internet **On**.
3. **Add Input** (hai input). Ở cột phải bấm **+ Add Input**, gõ tên vào ô tìm kiếm, chọn đúng
   bộ lọc phía trên kết quả, rồi bấm dấu **+** cạnh kết quả:
   - **Ảnh BDD:** gõ `solesensei_bdd100k`, lọc **Datasets**, chọn bản của `solesensei`.
   - **Pre-label và manifest:** gõ `alce-predict-and-features`, lọc **Notebooks**, chọn bản của
     **`ngtrungh2005`** (bản đã chạy xong ngày 08/12). Output của notebook này có
     `data/manifests/manifest.parquet` và `data/predictions/estimator_val/`.
     **Không** chọn bản fork chưa chạy (ví dụ của tài khoản bạn): bản đó không có output.
   - Không cần gắn targets: targets chỉ dùng ở bước báo cáo trên máy.
   - **Nếu không xem được notebook của `ngtrungh2005`** (Kaggle báo 404 vì notebook để riêng tư),
     tự tải dữ liệu lên:
     1. Trên máy, trong thư mục repo, chạy:
        `zip -r alce-openjev-inputs.zip data/manifests/manifest.parquet data/predictions/estimator_val`
        File chỉ khoảng 12 MB, không chứa nhãn gốc: manifest là đường dẫn và thông tin ảnh,
        predictions là pre-label của YOLO.
     2. Trong notebook, bấm **Upload → New Dataset**, kéo file zip vào, đặt tên
        `alce-openjev-inputs`, chọn **Private**, rồi bấm **Create**.
     3. Gắn dataset đó thay cho notebook của `ngtrungh2005`. Notebook openjev tìm file theo
        đường dẫn `data/...`, nên chạy được như cũ.
4. Secret `HF_TOKEN` có thể có hoặc không. Model là public, token chỉ giúp tải nhanh hơn.
   Không dán token vào chat hay vào notebook.

## Chạy

> **Nên chạy bằng Save Version** (nút góc phải trên → Save & Run All). Phiên tương tác
> (Run All trong lúc sửa) bị Kaggle tự tắt sau khoảng 40 phút không có thao tác, và output mất
> theo. Lần chạy thử ngày 12/12 đã bị như vậy. Save Version chạy nền, không bị tắt vì để yên,
> và output được lưu ở tab **Output** của version.


1. **Run All.**
2. Xem kết quả ô **Sanity check**. Ô này in ra dòng `true class preferred on X% of 40 boxes`:
   - X khoảng 50%: model không nhìn thấy ảnh, tức là định dạng đầu vào sai. **Dừng lại** và gửi
     lại toàn bộ output của ô này cho Claude.
   - X từ 75% trở lên: model đọc được ảnh. Cứ để chạy tiếp.
3. Bước `collect-openjev` chạy khoảng 200 ảnh. Nếu phiên Kaggle bị ngắt giữa chừng:
   - **Save Version** để giữ phần đã chạy,
   - thêm chính output đó làm input,
   - chạy lại. Notebook sẽ chạy tiếp từ chỗ đã dừng.

## Sau khi xong

1. Tải file `data/openjev/openjev_estimator_val.jsonl` trong Output về máy.
2. Đặt file vào `data/openjev/` của repo trên máy.
3. Chạy:

   ```
   alce openjev-pilot-report
   ```

   Báo cáo cần file targets, mà targets chỉ có trên máy nên bước này không chạy trên Kaggle.
   Kết quả nằm ở `experiments/openjev_pilot_estimator_val.json`.

## Đọc kết quả

Với mỗi đặc trưng `openjev__*`, báo cáo cho bốn số:

- `auroc_bad`: khả năng tách ảnh xấu và ảnh tốt (0,5 = đoán mò).
  So với `base.auroc_bad`, tức `p_bad` của model hiện tại trên cùng các ảnh đó.
- `spearman_effort`: mức tương quan với E.
- `spearman_n_add`: mức tương quan với số vật bị sót. Đây là điểm mù lớn nhất của model hiện tại.
- `spearman_base_effort_residual`: mức tương quan với phần sai của model hiện tại.
  **Đây là số quan trọng nhất.**
  - Chỉ khoảng 0: openjev không thêm được gì cho fusion.
  - Từ 0,15 trở lên (theo trị tuyệt đối): đáng chạy tiếp trên tập lớn hơn để huấn luyện fusion.
