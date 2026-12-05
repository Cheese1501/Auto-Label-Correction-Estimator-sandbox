# Spike S1 — YOLO26-s: P3/P4/P5 + hai head

Ngày: 2026-12-06 · Script: [`spikes/yolo_neck_and_head_hooks.py`](../../spikes/yolo_neck_and_head_hooks.py) · Máy: RTX 4050 Laptop 6 GB

## Môi trường đo

| Thành phần | Giá trị |
|---|---|
| ultralytics | 8.4.227 |
| torch | 2.14.1+cu130 (CUDA 13.0) |
| Trọng số | `yolo26s.pt` (release assets v8.4.0, 20.422.725 byte) |
| sha256 (I4) | `646f8bc3fe0a656803d95c294f7852321748cb29d13466a1af8862e2db384a1b` |
| Ảnh thử | 5 ảnh đầu của `tests/fixtures/bdd/images` |

## Kết quả

**Đầu vào:** ảnh 1280×720, `LetterBox(640, auto=True, stride=32)` → tensor `(1, 3, 384, 640)` (scale 0,5; pad trên/dưới 12 px). Khớp mục 3.

**Neck → Detect:** `Detect.f = [16, 19, 22]`, stride 8/16/32.

| Mức | Layer | Shape thật | Kênh |
|---|---|---|---|
| P3 | 16 (C3k2) | (1, 128, 48, 80) | 128 |
| P4 | 19 (C3k2) | (1, 256, 24, 40) | 256 |
| P5 | 22 (C3k2) | (1, 512, 12, 20) | 512 |

→ P4+P5 = 960 + 240 = **1200 token** (khớp mục 10); P3 48×80 khớp heatmap.
→ Cache fp16/ảnh: P3 0,98 MB + P4 0,49 MB + P5 0,25 MB = **1,72 MB** (khớp ước lượng ROADMAP §5; S6 sẽ đo thêm DINO).

**Hai head** (`Detect` có `cv2/cv3` = one-to-many, `one2one_cv2/one2one_cv3` = one-to-one):

| Head | `boxes` | `scores` |
|---|---|---|
| one2many | (1, 4, 5040) khoảng cách ltrb thô | (1, 80, 5040) logit |
| one2one | (1, 4, 5040) | (1, 80, 5040) |

5040 anchor = 80·48 + 40·24 + 20·12. `reg_max = 1` nên `dfl` là identity.

## Cách lấy cả hai head trong một lần forward

1. `net = YOLO(w).model.eval()` — **không fuse**. (Khi `predict()` chạy nó fuse và **xóa** head không dùng.)
2. Forward hook trên `net.model[16|19|22]` → P3/P4/P5.
3. `_, raw = net(x)` ở chế độ eval trả `raw = {"one2many": {...}, "one2one": {...}}`, mỗi cái có `boxes`, `scores`, `feats` (feats chính là tensor hook bắt được).
4. Giải mã: `make_anchors` + `dist2bbox(xywh=False) * strides` → xyxy theo pixel ảnh letterbox; `scores.sigmoid()`.
   - o2o: `Detect.postprocess` (top-k 300 trên anchor × lớp, **không NMS**).
   - o2m: `nms.non_max_suppression` (IoU 0,7 trong spike).
5. `ops.scale_boxes` về ảnh gốc 1280×720.

**Kiểm chứng** trên 5 ảnh, conf ≥ 0,25:

| So sánh | Số box | Lớp | max \|Δ\| tọa độ |
|---|---|---|---|
| o2o của ta vs `predict(nms=False)` | khớp 5/5 ảnh | khớp | ≤ 0,15 px |
| o2m+NMS của ta vs `predict()` | khớp 5/5 ảnh | khớp | ≤ 0,11 px |

Δ ≤ 0,15 px do `predict()` fuse Conv+BN (sai số float), không phải lỗi giải mã.

## Phát hiện cần nhóm quyết (mục 14, câu 1)

- Ở ultralytics 8.4.227, **`predict()` mặc định (`nms=None`) dùng head o2m + NMS**, phải truyền `nms=False` mới dùng head o2o NMS-free. Head o2m + NMS cho nhiều box hơn một chút (vd 10 vs 8, 22 vs 19 ở conf 0,25).
- `YOLO.predict()` **giữ predictor** giữa các lần gọi: đổi `nms` trên cùng một object không đổi head. Trong code phải tự forward (như spike), không dựa vào `predict()`.
- **Đề xuất:** pre-label (cái người sửa thấy, I5) = **o2o, top-k, không NMS**: đúng thiết kế end-to-end của YOLO26 và đường TensorRT đơn giản nhất; o2m chỉ lưu làm đặc trưng. Matching mục 8 hiện ghi "head o2m" → cần sửa nếu nhóm đồng ý.
- Để kết quả chạy lại giống hệt (P1-T1), `yolo_inference.py` dùng **một đường duy nhất**: model không fuse + giải mã như spike, không trộn với `predict()`.

## Quyết định / việc kéo theo

- `configs/student.yaml`: `yolo.channels = {p3: 128, p4: 256, p5: 512}`.
- `configs/data.yaml`: ghi tên file + sha256 trọng số.
- Pin ở P1-T1: `ultralytics==8.4.227` (hành vi head phụ thuộc version).
