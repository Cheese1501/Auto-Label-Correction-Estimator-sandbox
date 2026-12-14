# Đưa web demo ALCE lên Google Cloud Run

Kết quả là một đường link dạng `https://alce-demo-xxxxx.asia-southeast1.run.app`. Người mở link
nhập mật khẩu (tên đăng nhập gõ gì cũng được), rồi tải ảnh lên, xem hàng đợi kiểm tra, giờ công
của lô, số liệu kiểm chứng và bấm giờ pilot. Máy chủ chạy policy 3 tuyến đã khóa (B13) trên CPU,
khoảng 1–3 giây mỗi ảnh vì YOLO chạy 3 lần (640 px, 1280 px, ảnh lật).

Mọi giây hiển thị là **giây mô phỏng** từ số thao tác dự đoán, chưa phải giờ đo. Ảnh tải lên không
có nhãn chuẩn, nên web chỉ hiện ước lượng; số liệu kiểm chứng lấy từ tập `calibration`.

## Cần chuẩn bị

1. Một project Google Cloud đã bật thanh toán (tài khoản mới có tín dụng dùng thử).
2. Bốn tệp mô hình, đặt trong `deploy/artifacts/models/` (thư mục này không vào git):
   - `policy/locked_policy.json`
   - `estimator/B13_context_both_opinions/estimator.pkl`
   - `web_bundle/summary.json`, `web_bundle/residuals.json` (từ `alce export-web-bundle`)
   - `detector/yolo26s_bdd/weights/best.pt` (output notebook `detector-finetune` trên Kaggle)

   Có gói `alce-web-artifacts.tar.gz` thì chỉ cần giải nén ở thư mục gốc repo. Còn không, trên máy
   có kết quả `tune-gate`, `calibrate`, `evaluate --split calibration`, chạy lần lượt:

   ```bash
   alce export-web-bundle
   ```

   ```bash
   deploy/collect_artifacts.sh models path/to/best.pt
   ```

## Các bước (trong Cloud Shell)

Cloud Shell là terminal có sẵn `gcloud` ngay trên trình duyệt: mở
[console.cloud.google.com](https://console.cloud.google.com), bấm biểu tượng `>_` ở góc trên.

1. Lấy code (repo private: GitHub hỏi tên đăng nhập và một personal access token, không dùng mật
   khẩu GitHub):

   ```bash
   git clone -b claude/upbeat-knuth-sa42q1 https://github.com/cheese1501/Auto-Label-Correction-Estimator-sandbox.git alce
   ```

   ```bash
   cd alce
   ```

2. Tải `alce-web-artifacts.tar.gz` lên Cloud Shell (menu ⋮ → Upload), rồi giải nén vào repo:

   ```bash
   tar -xzf ~/alce-web-artifacts.tar.gz -C .
   ```

3. Triển khai (thay `ten-project` bằng mã project của bạn). Lần đầu script hỏi mật khẩu cho web
   và lưu vào Secret Manager; mật khẩu không nằm trong tệp nào.

   ```bash
   PROJECT_ID=ten-project deploy/cloud_run.sh
   ```

   Script bật các dịch vụ cần thiết, tạo kho image, một bucket Cloud Storage giữ ảnh tải lên và
   nhật ký pilot, build image bằng Cloud Build (khoảng 10 phút) rồi deploy lên Cloud Run ở
   Singapore (`asia-southeast1`). Cuối cùng in ra đường link.

Cập nhật code hoặc mô hình: chạy lại bước 3. Đổi mật khẩu:

```bash
printf '%s' 'mat-khau-moi' | gcloud secrets versions add alce-demo-password --data-file=-
```

## Lưu ý

- **Khởi động lạnh:** khi không ai dùng, Cloud Run tắt máy về 0 (không tốn tiền). Lần mở đầu sau đó
  chờ khoảng 30–60 giây để nạp mô hình.
- **Chi phí** (ước tính, xem trang giá của Google Cloud): Cloud Run tính theo giây đang xử lý,
  một buổi demo vài trăm ảnh gần như nằm trong hạn mức miễn phí hằng tháng; mỗi lần build tốn vài
  nghìn đồng; image (~2 GB) lưu trong Artifact Registry vài nghìn đồng mỗi tháng.
- **Một máy duy nhất** (`--max-instances 1`): lô ảnh là tệp trên bucket, khóa ghi nằm trong tiến
  trình, nên không chạy song song nhiều máy.
- **Bảo mật:** có mật khẩu chung; không có nhãn chuẩn hay dữ liệu BDD trong image; Jev tắt. Ảnh tải
  lên nằm trong bucket riêng của project. Đừng gửi link kèm mật khẩu vào nơi công khai.
- **CVAT:** mặc định tắt. Muốn bật, cần một máy chủ CVAT truy cập được từ Internet: đặt
  `ALCE_CVAT_URL` và thông tin đăng nhập (qua Secret Manager), thêm `--demo-cvat` vào lệnh trong
  `deploy/Dockerfile`, rồi deploy lại.
- **Lấy nhật ký pilot:** trang "Pilot đo giờ" có nút tải CSV; tệp cũng nằm trong bucket ở
  `demo_batches/pilot_log.csv`.

Gỡ hết khi không dùng nữa:

```bash
gcloud run services delete alce-demo --region asia-southeast1
```

```bash
gcloud storage rm --recursive gs://ten-project-alce-demo-data
```

```bash
gcloud artifacts repositories delete alce --location asia-southeast1
```

## Chạy thử trên máy mình (không cần Google Cloud)

```bash
docker build -f deploy/Dockerfile -t alce-demo .
```

```bash
docker run --rm -p 8080:8080 -e ALCE_DEMO_PASSWORD=thu-nghiem alce-demo
```

Rồi mở `http://localhost:8080`. Không có Docker thì sau khi `pip install -e ".[api,vision]"` và
`npm run build` trong `frontend/`:

```bash
alce serve --demo --static-directory frontend/dist --device cpu
```
