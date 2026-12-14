# Cập nhật ALCE trên Google Cloud

Kiểm tra chỉ đọc ngày 14/12/2026 xác nhận VM `alce-demo` đang chạy tại `asia-southeast1-b` và dùng IP tĩnh `alce-ip` (`34.21.145.113`). [Địa chỉ đã nộp](https://alce.34.21.145.113.sslip.io) trả HTTP 401 qua HTTPS khi chưa xác thực. Quy trình dưới đây cần phê duyệt triển khai.

## Chuẩn bị

1. Ghi lại phiên bản đang chạy, tên và dung lượng các đĩa, dung lượng trống, phiên bản Caddy, trạng thái `alce-api`, `alce-cleanup.timer` và CVAT. Kiểm tra API chỉ lắng nghe trên loopback cổng 8000. Kiểm tra cấu hình Caddy đang dùng và hostname CVAT. Giữ IP tĩnh, TLS, hostname và cấu hình đăng nhập hiện có.
2. Tạo gói cập nhật từ commit đã kiểm tra. Dùng `npm ci` và `VITE_ALCE_PUBLIC_DEMO=true npm run build` cho frontend. Ghi SHA-256 của gói. Đối chiếu artifact đang dùng trên VM với manifest phục vụ và danh mục `deploy/gcp/production_artifacts.txt`. Giữ nguyên model, artifact, phụ thuộc Python và cấu hình đường dẫn nếu kiểm tra tương thích đạt.
3. Chuẩn bị bản sao nhất quán của cấu hình Caddy, unit systemd, frontend cũ, mã cũ, cấu hình ALCE, upload, lô, tệp xuất CVAT, cấu hình Compose, cơ sở dữ liệu và các volume CVAT cần khôi phục. Lưu bản sao ở nơi giới hạn truy cập vì có dữ liệu người dùng và cấu hình xác thực. Tạm dừng ghi và timer dọn dẹp khi chụp bản sao cuối. Dùng cơ chế backup nhất quán của cơ sở dữ liệu CVAT hoặc dừng các dịch vụ ghi vào đĩa khi chụp snapshot. Ghi nhận ID snapshot và kiểm tra khả năng đọc bản sao trước khi chuyển phiên bản. [Tài liệu snapshot của Compute Engine](https://docs.cloud.google.com/compute/docs/disks/create-snapshots)

## Chuyển phiên bản

1. Giải nén frontend, mã và cấu hình ứng viên vào thư mục chờ. Chuẩn bị bản Caddy từ cấu hình thực tế, giữ bcrypt hash và hostname hiện tại, thêm quy tắc `header_up X-ALCE-Role {http.auth.user.id}` ở proxy ALCE. Kiểm tra bằng `caddy validate` trước khi cài. Kiểm tra unit đặt `ALCE_PUBLIC_DEMO=true` và giữ địa chỉ bind loopback. [Tài liệu reverse proxy của Caddy](https://caddyserver.com/docs/caddyfile/directives/reverse_proxy)
2. Trong cửa sổ bảo trì, áp dụng cấu hình Caddy và mã/unit mới cùng một lần chuyển phiên bản. Cài đúng cây mã nguồn mà virtualenv hiện đọc. Thay frontend bằng thư mục đã dựng, giữ bản cũ để chuyển lại. Khởi động lại ALCE và đợi health báo manifest hợp lệ trước khi mở truy cập. Giữ `/opt/alce/app/.env`, dữ liệu, model và volume CVAT tại chỗ. `setup_vm.sh` dành cho VM mới.
3. Kiểm tra URL cũ và các route sâu, tải một ảnh rồi mở chi tiết, đối chiếu lô ở ba mục tiêu, mở Nghiên cứu, kiểm tra trang Công việc. Dùng hai phiên trình duyệt độc lập với tài khoản demo để xác nhận mỗi phiên chỉ thấy dữ liệu của phiên đó. Xác nhận vai trò quản trị đọc được lô cũ, quyền ghi CVAT hiển thị đúng và API khách không nhận quyền quản trị. Chỉ tạo task CVAT trên cloud nếu đã có riêng phê duyệt cho thao tác thử ghi. Sau xác minh, bật lại timer dọn dẹp.

## Rollback

Nếu health hoặc kiểm tra quyền truy cập không đạt, đưa phần API về chế độ bảo trì trước khi đổi mã. Khôi phục mã, unit và frontend cũ từ bản sao, giữ dữ liệu đã ghi sau thời điểm backup. Nếu khôi phục backend cũ, cấu hình Caddy dùng khi rollback phải giới hạn việc đọc lô, ảnh tải lên, trạng thái/danh sách CVAT và các endpoint BDD cho quản trị viên. Backend cũ thiếu kiểm tra chủ sở hữu theo phiên. Xác minh quy tắc này trước khi mở lại truy cập. Dùng bản sao dữ liệu hoặc snapshot khi cần khôi phục sau sự cố dữ liệu, và lưu riêng mọi dữ liệu phát sinh sau thời điểm chụp.

Lô và ảnh demo tạo trước bản cập nhật chưa có định danh phiên xác thực ở máy chủ. Quản trị viên vẫn truy cập được; khách tạo lô mới để sử dụng từ trình duyệt của mình. Cần xác minh cấu hình Caddy ứng viên và luồng CVAT trên VM trong cửa sổ triển khai.
