# Spike S2 — DINOv3 ViT-S/16: patch token cho ảnh 640×352

Ngày: 2026-12-07 · Script: [`spikes/dinov3_patch_tokens.py`](../../spikes/dinov3_patch_tokens.py) · Máy: RTX 4050 Laptop 6 GB

**Kết luận: đạt.** Shape `(1, 880, 384)` đúng mục 3; license cho phép dùng trong repo AGPL; giữ DINOv3-S làm backbone phụ (không cần phương án lùi SigLIP 2 / DINOv2).

## Môi trường đo

| Thành phần | Giá trị |
|---|---|
| Model Hugging Face | `facebook/dinov3-vits16-pretrain-lvd1689m` (gated) |
| Revision | `114c1379950215c8b35dfcd4e90a5c251dde0d32` |
| `model.safetensors` | 86.406.384 byte, sha256 `4610ad75edef83e75afdebf162d148dc628045ea6cbb83d67d4708c709c4f91d` |
| transformers / torch | 5.26.0 / 2.14.1+cu130 |
| Ảnh thử | 5 ảnh đầu `tests/fixtures/bdd/images` |

## Quy trình chấp nhận license

1. Đăng nhập huggingface.co, mở trang model, điền form đồng ý **DINOv3 License** — Meta duyệt thủ công (lần này: vài giờ).
2. Tạo token **Read**, chạy `hf auth login` (máy local) hoặc đặt Kaggle Secret `HF_TOKEN` (Kaggle).
3. **Mỗi người** chạy trích đặc trưng trên Kaggle phải tự xin quyền bằng tài khoản Hugging Face của mình.

## Kết quả

**Cấu hình:** hidden 384, patch 16, **4 register token**, 12 tầng, 21,60 M tham số.

**Token:** `last_hidden_state` = `(1, 885, 384)` = `[CLS, 4 register, 880 patch]` → patch token = `[:, 5:]` = **`(1, 880, 384)`**, lưới 22 × 40 (hàng × cột, row-major). `pooler_output` = token CLS.

**Tiền xử lý:** resize thẳng 1280×720 → **640×352** (bilinear, không letterbox, không cắt; ảnh bị nén dọc 2,2% vì 360 không chia hết cho 16), chuẩn hóa ImageNet (mean 0,485/0,456/0,406; std 0,229/0,224/0,225).
- So với `AutoImageProcessor(size=352×640)`: lệch tối đa 1,7e-2 (đơn vị sau chuẩn hóa ≈ 1/255 mức xám) do khác cách resize (PIL vs torch). Không sai, nhưng **cache và dịch vụ online phải dùng cùng một hàm** → P2-T1 dùng hàm tiền xử lý của `alce` cho cả hai (P7).
- Tọa độ box chuẩn hóa 0–1 ánh xạ thẳng sang lưới 22×40 (không có padding).

**fp16** (cache lưu fp16):

| So sánh | max \|Δ\| | cosine |
|---|---|---|
| Làm tròn token fp32 → fp16 | 9,8e-4 (giá trị \|x\| ≤ 3,3) | — |
| Forward autocast fp16 vs fp32 | 5,8e-3 – 1,5e-2 | min 0,99997 |

→ Kiểm tra "Xong khi" của P2-V1 (đọc cache khớp tính lại): dùng ngưỡng **max \|Δ\| ≤ 2e-3** nếu cache tính ở fp32 rồi làm tròn, hoặc **≤ 3e-2** nếu tính bằng autocast fp16.

**Dung lượng cache (S6):** 880 patch + CLS = 881 × 384 × 2 byte = **0,645 MiB/ảnh → 6,30 GiB / 10k ảnh**. Cộng YOLO P3/P4/P5 1,72 MB (S1) → **~2,37 MB/ảnh ≈ 23,7 GB / 10k ảnh** → **2 shard** ≤ 18 GB (khớp ước lượng ROADMAP §5).

**Tốc độ PyTorch** (batch 1, 20 lần khởi động + 100 lần đo; TensorRT để S5):

| Chế độ | P50 | P95 | VRAM đỉnh |
|---|---|---|---|
| fp32 | 18,5 ms | 19,5 ms | 115 MB |
| autocast fp16 | 12,3 ms | 18,2 ms | 111 MB |

→ Riêng DINO đã ~12 ms ở PyTorch fp16; ngân sách ≤ 30 ms cho YOLO + DINO + Student cần TensorRT (S5 sẽ xác nhận).

## License (mục 14 — câu hỏi S2)

Đọc [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md) (cập nhật 19/08/2025):
- Cho dùng nghiên cứu **và** thương mại, không giới hạn người dùng/doanh thu; công bố khoa học phải ghi nhận dùng DINOv3; cấm mục đích quân sự, vũ khí, gián điệp, đối tượng bị cấm vận.
- **Repo AGPL: không vướng** — repo chỉ chứa code tự tải trọng số, không phát tán trọng số hay code DINOv3. (Nếu sau này đóng gói trọng số vào image Docker của dịch vụ thì phải kèm bản license.)
- **Đặc trưng cache trên Kaggle: license không nói rõ** đặc trưng/embedding có phải "sản phẩm phái sinh" không. **Đề xuất:** dataset `alce-feat-dino-v1` để **Private**, chỉ chia sẻ 5 thành viên, kèm file `LICENSE-DINOv3.md`. Cần trưởng nhóm chốt (mục 14).

## Quyết định / việc kéo theo

- `configs/data.yaml` → `dino`: tên model, revision, sha256, kích thước vào 640×352, số register 4.
- P2-T1 (`cache_dino.py`): ghim revision trên, lưu `[CLS + 880 patch]` fp16, kiểm sha256 trọng số như I4.
