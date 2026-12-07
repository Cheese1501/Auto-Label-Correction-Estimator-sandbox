# Spike S5 — Độ trễ online trên RTX 4050 (PyTorch vs TensorRT FP16)

Ngày: 2026-12-07 · Script: [`spikes/latency_rtx4050.py`](../../spikes/latency_rtx4050.py) · Máy: RTX 4050 Laptop 6 GB (driver 610.78), torch 2.14.1+cu130, **TensorRT 11.5.0**

**Kết luận: đạt ngân sách.** Chuỗi online YOLO26-s → DINOv3-S → Student trên TensorRT FP16: **P50 15,6 ms, P95 18,3 ms ≤ 30 ms**. Giữ DINO trong đường online (không cần phương án lùi của cổng S5).

## Cách đo

- Batch 1, khởi động 50 lần, đo 200 lần, `torch.cuda.synchronize()` trước/sau mỗi lần; P50 / P95.
- Đầu vào: YOLO `(1, 3, 384, 640)` (letterbox S1), DINO `(1, 3, 352, 640)` (S2), Student với shape thật mục 10.
- **Student chưa có** (P4-T2) → `StudentLatencyStandIn`: d=256, 8 head, 2 tầng/khối, 24 FN query, bộ nhớ ảnh 885 DINO + 1.200 P4/P5 token, heatmap 48×80; **5,21 M tham số** (hơi trên khoảng 3–5 M → ước lượng thận trọng). Bỏ các bias attention (phép cộng, không đáng kể).
- So khớp: đầu ra TensorRT vs PyTorch fp32, cosine nhỏ nhất + lệch lớn nhất / biên độ, **và đếm NaN/Inf**.

## Kết quả (ms)

| Mạng | PyTorch fp32 P50 / P95 | PyTorch fp16 P50 / P95 | **TensorRT fp16 P50 / P95** | Engine | Khớp TRT vs fp32 |
|---|---|---|---|---|---|
| YOLO26-s (P3/P4/P5 + 2 head thô) | 18,3 / 31,4 | 22,7 / 33,4 | **3,8 / 7,7** | 62 MB | cosine 0,99997 |
| DINOv3 ViT-S/16 | 19,4 / 22,9 | 15,8 / 22,4 | **10,6 / 11,3** | 44 MB | cosine 0,99999 |
| Student (thay thế, 5,2 M) | 5,6 / 9,2 | 5,9 / 8,4 | **1,5 / 2,1** | 12 MB | cosine 0,999996 |
| **Chuỗi TRT, 1 stream** | — | — | **15,6 / 18,3** | — | — |
| Tiền xử lý CPU (đọc JPEG 1280×720 + letterbox + resize + chuẩn hóa) | 12,0 / 16,0 | | | | |

VRAM: mỗi engine cần 7–15 MB bộ nhớ kích hoạt; cả chuỗi ~130 MB → thừa chỗ trên 6 GB.

Số PyTorch dao động mạnh giữa các lần chạy trên laptop (YOLO fp32 P50 13–47 ms tùy lần, do xung nhịp/nhiệt); số TensorRT ổn định hơn nhiều. PyTorch fp16 batch 1 không nhanh hơn fp32 cho YOLO (kernel nhỏ, chi phí chuyển kiểu).

## Phát hiện quan trọng (phải áp dụng ở P7-T1)

1. **TensorRT 11 chỉ còn mạng định kiểu chặt** (không có cờ `FP16` của builder): engine fp16 dựng từ ONNX của **mô hình đã `.half()`**; kiểu của từng phép tính do ONNX quyết định.
2. **DINOv3 fp16 thuần trên TensorRT cho NaN.** Kích hoạt DINOv3 lên tới ~1.700 (kênh ngoại lai): (a) LayerNorm tính bình phương → vượt 65.504; (b) tích QKᵀ của attention cũng tràn. PyTorch fp16 không lộ lỗi vì LayerNorm và SDPA của nó cộng dồn ở fp32 bên trong. Cách sửa trong spike (cũng dùng cho `build_trt.py`):
   - mọi `LayerNorm` → tính ở fp32 (`Float32LayerNorm`),
   - khối `DINOv3ViTAttention` (QKᵀ, softmax, RoPE) chạy fp32, phần còn lại fp16.
   Giá: DINO TRT 3,4 ms (sai, NaN) → **10,6 ms** (đúng).
3. **So sánh đầu ra phải đếm NaN/Inf**: `max()`/`min()` của Python bỏ qua NaN, lần đo đầu đã báo engine NaN "khớp tuyệt đối". `compare_outputs` giờ trả `non_finite_values`.
4. YOLO: lệch lớn nhất 4% biên độ ở đầu ra thô (logit/khoảng cách box), cosine 0,99997 — chấp nhận cho đo tốc độ; P7-T1 sẽ kiểm trên điểm Q cuối (< 0,01) như "Xong khi" của P7-V1.

## Hệ quả

- Ngân sách 30 ms chỉ tính mạng (GPU). Tiền xử lý CPU thêm ~12 ms nếu chạy tuần tự; dịch vụ nên giải mã/resize ảnh song song với GPU (pipeline) hoặc dùng nvJPEG — ghi cho P7-T2/T3.
- Còn dư ~12 ms (P95) cho Student thật lớn hơn bản thay thế, hoặc cho hậu xử lý (top-k o2o, box token, heatmap).
- Dựng engine: YOLO ~2 phút, DINO ~25 s, Student ~1 phút (trên máy đích, P7-T1).
