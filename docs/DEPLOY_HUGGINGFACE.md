# Đưa web demo lên Hugging Face Spaces (cần gói PRO)

Web demo 3 tuyến (B13) chạy trên một Space kiểu Docker: 2 CPU, 16 GB RAM. Từ 12/2026
Hugging Face chỉ cho tài khoản PRO chạy Space Docker (tài khoản miễn phí bị lỗi 402 ở bước tạo
Space). Khoảng
1 giây mỗi ảnh. Model và trọng số YOLO nằm trong một repo model **private**; Space đọc chúng lúc
khởi động bằng secret `HF_TOKEN`, nên người xem Space không tải được trọng số.

Cách khác: Google Cloud Run (`docs/DEPLOY_CLOUD_RUN.md`, cần tài khoản thanh toán).

## Làm một lần

1. Tạo tài khoản ở huggingface.co. Vào Settings → Access Tokens → **New token**, loại
   **Write**. Không dán token vào chat hay vào git.
2. Trên máy của bạn (Python 3.11+), trong thư mục repo đã checkout nhánh này:

   ```bash
   pip install -U huggingface_hub
   hf auth login                     # dán token khi được hỏi
   tar xzf alce-web-artifacts.tar.gz # tạo deploy/artifacts/models (hoặc deploy/collect_artifacts.sh)
   python deploy/huggingface_space.py --space alce-demo
   ```

   Script hỏi mật khẩu cho trang web, rồi:
   - tải model lên repo private `<tên bạn>/alce-demo-models`;
   - tạo Space `<tên bạn>/alce-demo`, ghi secret `ALCE_DEMO_PASSWORD`, `HF_TOKEN` và biến
     `ALCE_MODEL_REPO`;
   - tải code lên; Space tự build khoảng 10–20 phút (xem tab Logs của Space).
3. Mở link `https://<tên bạn>-alce-demo.hf.space`, nhập mật khẩu (tên đăng nhập gõ gì cũng được).
   Dùng link này, không dùng trang huggingface.co/spaces/... (khung nhúng ở đó có thể không hiện
   ô nhập mật khẩu).

Cập nhật code về sau: chạy lại lệnh ở bước 2.

## Cần biết

- **Space miễn phí ngủ sau 48 giờ không ai mở**; lần mở tiếp theo chờ khởi động vài phút.
- **Lô ảnh và nhật ký pilot mất khi Space khởi động lại** (đĩa miễn phí không giữ lại). Tải CSV
  pilot (trang Pilot đo giờ) sau mỗi buổi đo. Muốn giữ lâu: mua Persistent storage cho Space,
  `start.sh` tự dùng `/data`.
- `HF_TOKEN` trong Space là token bạn đã đăng nhập. Muốn chặt hơn: tạo token loại Read, rồi sửa
  secret `HF_TOKEN` trong Settings của Space.
- Gửi CVAT chỉ bật với server CVAT công khai (`--demo-cvat`); mặc định tắt.
- Ảnh tải lên được người có link + mật khẩu xem: không dùng ảnh nhạy cảm.
- Gỡ: Settings của Space → Delete; repo model cũng xóa trong Settings.
