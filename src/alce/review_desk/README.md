# ALCE · Bàn kiểm nhãn (review desk)

Web nhỏ chạy trên máy bạn, dùng máy chủ ALCE V5 và CVAT đang có. Mỗi ảnh đi qua 4 bước:

1. **Tải ảnh lên:** YOLO vẽ khung nháp.
2. **ALCE đề xuất:** nên duyệt nhanh, chỉnh sửa hay vẽ lại; vì sao (máy vẽ bao nhiêu khung, đoán sót bao nhiêu vật, sửa mất bao lâu so với vẽ lại); soi vùng nào (ô xanh đánh số).
3. **Sửa trên CVAT:** nút mở đúng ảnh trong CVAT, đồng hồ bấm giờ thời gian sửa thật.
4. **Kết quả:** bấm "Lấy kết quả từ CVAT" để thấy ngay bạn đã thêm, xóa, chỉnh, đổi lớp bao nhiêu khung, mất bao lâu so với dự kiến. Ảnh BDD100K có đáp án (mặc định 20 ảnh trong `tests/fixtures/bdd/images`) được **chấm lỗi thật trước và sau khi sửa**, kèm khung "vẫn còn sót" màu đỏ trên ảnh.

Web chỉ đọc và gọi API của ALCE và CVAT; không sửa máy chủ.

## Chạy trên máy (Windows, macOS, Linux)

Cần Python 3.11 trở lên và repo này.

```bash
# 1. trong thư mục repo, cài gói (một lần)
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -e ".[api]" httpx

# 2. tạo file đăng nhập (một lần): chép mẫu rồi điền tài khoản ALCE và CVAT
copy review_desk.env.example review_desk.env     # macOS/Linux: cp ...
#    mở review_desk.env bằng Notepad, điền ALCE_USERNAME/PASSWORD và CVAT_USERNAME/PASSWORD

# 3. chạy
python -m alce.review_desk.app
```

Mở `http://127.0.0.1:8600`. File `review_desk.env` đã nằm trong `.gitignore`: **không commit** file này.

## Khi demo

1. Kéo 3–5 ảnh trong `tests/fixtures/bdd/images` vào ô tải lên (ảnh có đáp án), bấm **Phân tích bằng ALCE**.
2. Đọc hộp "ALCE đề xuất" và bảng "Vì sao?" của từng ảnh.
3. Bấm **Gửi cả lô sang CVAT**, rồi ở từng ảnh bấm **Mở ảnh này trong CVAT** và **Bắt đầu bấm giờ**. Sửa trong CVAT, nhấn Ctrl+S, quay lại bấm **Dừng bấm giờ**.
4. Bấm **Lấy kết quả từ CVAT**. Bảng "Bước 4" hiện ngay thay đổi, thời gian, và (ảnh có đáp án) lỗi trước/sau.

Có thể bấm "Lấy kết quả từ CVAT" nhiều lần (không giống nút Xuất nhãn của web V5).

## Cách tính

- **Thay đổi:** so khung máy gửi sang CVAT với khung sau khi sửa (bỏ ô vùng `alce_check_region` và thẻ `alce_guidance`): cùng lớp, trùng ≥ 97% = giữ nguyên; cùng lớp, trùng ≥ 30% = chỉnh; khác lớp, trùng ≥ 50% = đổi lớp; còn lại là xóa hoặc thêm.
- **Chấm bằng đáp án:** khung đúng khi cùng lớp và IoU ≥ 0,5 (ghép một-một). Tỉ lệ lỗi = (vật sót + khung thừa/lệch/sai lớp) ÷ số vật trong đáp án. Đây là cách đếm đơn giản, khác tỉ lệ lỗi có trọng số mức nghiêm trọng mà ALCE dùng để dự đoán.
- Mọi số giây của ALCE là dự đoán mô phỏng; chỉ đồng hồ bấm giờ là thời gian thật.
- Muốn chấm thêm ảnh BDD khác, đặt `TRUTH_LABELS` trong `review_desk.env` trỏ tới file nhãn BDD100K (JSON) chứa ảnh đó; ảnh được nhận theo tên file.
