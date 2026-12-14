# Đưa web demo lên một máy ảo Google Cloud (giống máy V5-QC của nhóm)

Một máy ảo Compute Engine chạy liên tục, có:
- web ALCE B13 ở `https://alce.<IP>.sslip.io` (mật khẩu, HTTPS tự cấp bằng Caddy + Let's Encrypt);
- CVAT 2.74.1 ở `https://cvat.<IP>.sslip.io` (tài khoản `admin`), nối sẵn với nút "Gửi CVAT".

`sslip.io` tự trỏ tên miền về IP, nên không phải mua tên miền.

## Chi phí (vùng Singapore, ước lượng)

| Máy | RAM | Dùng cho | Khoảng/tháng nếu bật 24/7 |
|---|---|---|---|
| e2-standard-4 (mặc định khi có CVAT) | 16 GB | ALCE + CVAT | ~110 USD |
| e2-standard-2 (`WITH_CVAT=0`) | 8 GB | chỉ ALCE | ~55 USD |

Tắt máy khi không demo thì chỉ trả tiền đĩa (~6 USD/tháng). Tài khoản Google Cloud mới có 300 USD
dùng thử trong 90 ngày. Cần một project đã bật billing.

## Các bước (Cloud Shell, khoảng 25 phút)

1. Mở console.cloud.google.com, chọn project, bấm nút `>_` (Cloud Shell).
2. Lấy code (repo private: khi được hỏi mật khẩu, dán GitHub token, không dán vào chat):

   ```bash
   git clone -b claude/upbeat-knuth-sa42q1 https://github.com/cheese1501/auto-label-correction-estimator-sandbox.git alce && cd alce
   ```
3. Tải `alce-web-artifacts.tar.gz` lên Cloud Shell (menu ⋮ → Upload), rồi:

   ```bash
   tar xzf ~/alce-web-artifacts.tar.gz
   ```
4. Tạo máy và cài (script hỏi mật khẩu web và mật khẩu admin CVAT):

   ```bash
   PROJECT_ID=<id-project> bash deploy/vm/create_vm.sh
   ```
   Xong, script in hai link. Lần đầu Caddy cần thêm khoảng 1 phút để lấy chứng chỉ HTTPS.

Cập nhật code về sau: `git pull` trong Cloud Shell rồi chạy lại lệnh ở bước 4 (máy và IP giữ
nguyên, CVAT và dữ liệu lô ảnh giữ nguyên).

## Vận hành

- Tắt / bật máy (IP tĩnh giữ nguyên, web tự chạy lại khi bật):
  `gcloud compute instances stop alce-demo --zone asia-southeast1-b` (`start` để bật).
- Xem log: `gcloud compute ssh alce-demo --zone asia-southeast1-b -- sudo docker logs alce-demo`.
- Dữ liệu lô ảnh và nhật ký pilot ở `/opt/alce/data` trên máy (giữ qua khởi động lại).
- Mật khẩu nằm trong `/opt/alce/alce.env` trên máy (chỉ root đọc được), không ở git.
- Gỡ hết: `gcloud compute instances delete alce-demo --zone asia-southeast1-b`,
  `gcloud compute addresses delete alce-demo-ip --region asia-southeast1`,
  `gcloud compute firewall-rules delete alce-allow-web`.

Script: `deploy/vm/create_vm.sh` (chạy ở Cloud Shell) và `deploy/vm/setup_vm.sh` (chạy trên máy:
Docker, build `deploy/Dockerfile`, CVAT, Caddy).
