# Spike S3 — Qwen3-VL làm VLM teacher trên Kaggle T4

Ngày: 2026-12-07 · Script: [`spikes/qwen3_vl_teacher_speed.py`](../../spikes/qwen3_vl_teacher_speed.py) · Notebook: [`kaggle/spike_s3_qwen3_vl.ipynb`](../../kaggle/spike_s3_qwen3_vl.ipynb)

**Trạng thái: code + chạy thử pipeline trên máy xong; số đo thật Qwen3-VL-8B trên T4 CHƯA có** (cần một người chạy notebook bằng tài khoản Kaggle của mình).

## Câu hỏi (PROJECT_PLAN §4)

Qwen3-VL-8B 4-bit trên Kaggle T4: giây/ảnh (2 ảnh/prompt), % JSON hợp lệ trên 20 ảnh, VRAM; chọn vLLM hay transformers. Cổng S3 (ROADMAP §6): **≥ 90% JSON hợp lệ, ≤ ~10 s/ảnh**; không đạt → chỉ chạy VLM trên tập con ~3k hoặc đổi InternVL.

## Đầu vào

20 ảnh mẫu từ `alce vlm render-samples` (P2-T2, prompt `v2`, sha256 `29b99e0d…`): mỗi ảnh = ảnh lưới 3×3 + ảnh box đánh số + `*_marks.json` (để chấm câu trả lời không cần `yolo_preds`) + `*_reference.json` (đáp án từ GT để so sơ bộ). Ảnh giữ 1280×720 → **~2.480 token đầu vào/ảnh** (2 ảnh × ~920 token thị giác + ~600 token chữ).

## Chạy thử pipeline trên RTX 4050 (Qwen3-VL-**2B**, chỉ để kiểm code)

transformers 5.26, bitsandbytes 0.50 NF4, fp16, greedy, 4 ảnh đầu:

| Cấu hình | s/ảnh | JSON hợp lệ | VRAM đỉnh | Token ra |
|---|---|---|---|---|
| prompt v1, batch 1, 4 ảnh | 13,0 (P50 12,4) | 3/4 | 2,0 GB | 61–269 |
| prompt v1, batch 2, 4 ảnh | 9,5 | 3/4 (câu trả lời giống hệt batch 1) | — | 61–269 |
| prompt v2, batch 2, 20 ảnh | 9,8 | 12/20 — 1 lỗi JSON, 7 tự mâu thuẫn | — | 61–697 |

- Pipeline chạy thông: nạp model, 2 ảnh/prompt, batch có padding trái (kết quả greedy không đổi theo batch), kiểm JSON, ghi `answers.jsonl` + `summary.json`.
- Câu không hợp lệ: model 2B trả `wrong_class` với lớp mới **trùng** lớp đang hiện (tự mâu thuẫn). Prompt `v2` đổi tên trường `correct_class` → `new_class` và nói rõ chỉ điền khi `wrong_class`; 2B vẫn mắc → lỗi chất lượng của model nhỏ, luật giữ nguyên. Bảng tóm tắt tách `parsable_json_fraction` (JSON + schema đúng — **dùng cho cổng S3**) khỏi `invalid_by_kind.consistency`.
- 2B **yếu về nội dung**: khớp phán quyết box với GT 50% (14 box), đếm sót 0 trong khi GT có 17 → không dùng 2B làm teacher; đúng kỳ vọng, model chính là 8B.
- Tốc độ sinh token của bitsandbytes 4-bit thấp (~20 token/s): ảnh đông (29 box) cần ~700 token ra → 8B trên T4 có nguy cơ **vượt 10 s/ảnh** với transformers. Vì vậy notebook đo thêm batch 4 và vLLM.
- Windows: transformers 5 tự nạp kernel từ Hub cần `triton` → script truyền `use_kernels=False` (trên Kaggle/Linux không ảnh hưởng).

## Cần đo trên Kaggle (notebook, T4 ×2)

| Ô | Cấu hình | Mục đích |
|---|---|---|
| A | transformers, 4-bit NF4, batch 1 | Cấu hình chính của plan: s/ảnh, % hợp lệ, VRAM |
| B | transformers, 4-bit, batch 4 | Thông lượng khi chạy 10k ảnh |
| C | transformers, fp16 không lượng tử, chia 2 GPU | 4-bit có làm giảm chất lượng (khớp GT) không |
| D | vLLM fp16, tensor parallel 2 GPU, ràng buộc JSON schema, batch 20 | Thường nhanh hơn nhiều; **phiên riêng** (vLLM thay torch). Code vLLM **chưa chạy thử** |

Mỗi lần chạy in và lưu `summary.json`: `valid_json_fraction`, `seconds_per_image_mean/p50/p95`, `hours_for_10000_images`, `peak_memory_megabytes_per_gpu`, `truncated_answers`, và `reference_comparison` (khớp phán quyết box, Spearman tổng sót vs FN — 20 ảnh chỉ mang tính chỉ báo, đo thật ở P2-T4 trên ~500 ảnh).

## Quy tắc chọn (điền sau khi có số)

1. Loại cấu hình có % JSON hợp lệ < 90%.
2. Trong số còn lại, chọn s/ảnh nhỏ nhất **nếu** khớp GT không kém cấu hình C quá 5 điểm %.
3. `hours_for_10000_images` của cấu hình chọn > ngân sách ROADMAP §5 (15–30 h) → chạy VLM trên tập con ~3k (cổng S3) hoặc giảm `--max-pixels`.

| Cấu hình | s/ảnh | JSON hợp lệ | VRAM | Khớp box | Giờ/10k ảnh |
|---|---|---|---|---|---|
| A | | | | | |
| B | | | | | |
| C | | | | | |
| D | | | | | |

**Quyết định:** _(chờ số đo)_ → ghi mục 13 + `configs/vlm.yaml`.
