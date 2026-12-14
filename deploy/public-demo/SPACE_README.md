---
title: ALCE demo
emoji: 🚗
colorFrom: indigo
colorTo: yellow
sdk: docker
app_port: 7860
license: agpl-3.0
short_description: Non-commercial research demo, routes AI pre-labels to review
---

# ALCE: ước lượng công sửa nhãn tự động (bản demo nghiên cứu)

Tải lên một ảnh giao thông: YOLO26s vẽ nhãn sơ bộ, LightGBM B5c ước lượng rủi ro (có lỗi đáng kể,
sót người đi bộ) và công sửa E, rồi policy đã khóa chọn **giữ nguyên / sửa / vẽ lại**. Có thể tải
"gói CVAT" để mở ảnh kèm khung YOLO trong CVAT chạy trên máy của bạn.

- **Phi thương mại, chỉ cho nghiên cứu.** Mô hình huấn luyện trên BDD100K (giấy phép phi thương
  mại); detector là Ultralytics YOLO (AGPL-3.0). Mã nguồn:
  https://github.com/Cheese1501/Auto-Label-Correction-Estimator-sandbox
- Ảnh tải lên chỉ dùng để phân tích rồi bị xóa, không lưu trên máy chủ.
- Thời gian là giây mô phỏng từ nhãn chuẩn, không đo trên người thật.
- Kết quả trên 10.000 ảnh final_test: AUROC cảnh báo sót người 0,889; chi phí mô phỏng 107,0
  giây/ảnh so với 190,5 khi vẽ lại từ đầu.

Chi tiết giấy phép: `LICENSE_NOTICE.md`.
