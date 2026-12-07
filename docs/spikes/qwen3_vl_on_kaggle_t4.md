# Spike S3 — Qwen3-VL làm VLM teacher trên Kaggle T4

Ngày: 2026-12-07 · Script: [`spikes/qwen3_vl_teacher_speed.py`](../../spikes/qwen3_vl_teacher_speed.py) · Notebook: [`kaggle/spike_s3_qwen3_vl.ipynb`](../../kaggle/spike_s3_qwen3_vl.ipynb)

**Trạng thái: ĐÓNG — không dùng VLM (2026-12-07).** Prompt `v2` → model chép câu trả lời mẫu; prompt `v3` → hết chép nhưng vẫn **không tìm được vật sót / box sai**. Trưởng nhóm chốt (2026-12-07): VLM **chỉ gắn 3 thuộc tính ảnh** (prompt `v4`, 1 ảnh gốc). **Chờ đo** cấu hình B với `v4`.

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

## Kết quả Kaggle, prompt v2 (2026-12-07)

Qwen3-VL-8B-Instruct, transformers 5.20, torch 2.11, 2 × T4, 20 ảnh, `max_pixels` 921.600 (~2.520 token vào):

| Cấu hình | s/ảnh P50 (TB) | JSON hợp lệ | VRAM đỉnh / GPU | Khớp box | Sót: VLM / GT | Giờ/10k ảnh (1 tiến trình) |
|---|---|---|---|---|---|---|
| A 4-bit batch 1 | 23,3 (26,2) | 100% | 5,3 / 5,7 GB | 50% (139 box) | 0 / 187 | 73 |
| B 4-bit batch 4 | **14,5 (18,8)** | 100% | 5,2 / 5,2 GB | 50% | 0 / 187 | **52** |
| C fp16 chia 2 GPU | 26,9 (30,4) | 95% (1 tự mâu thuẫn) | 11,1 / 10,6 GB | 50% (133 box) | 0 / 183 | 84 |
| D vLLM | chưa chạy | | | | | |

- **Kỹ thuật đạt**: JSON + schema 100%, không câu nào bị cắt (tối đa 633 token ra), 4-bit chỉ ~5 GB/GPU.
- **Nội dung không dùng được**: ở cả 3 cấu hình, 20/20 ảnh trả `missed_per_cell` toàn 0, `occlusion_level` "none", `scene_difficulty` "easy", `lighting` "good", và 135/139 box "correct" (4 `wrong_class`) — **đúng y câu trả lời mẫu trong prompt v2**. Khớp box 50% = tỉ lệ box đúng thật, tức là mức của "gật hết". Kết quả 2B ở trên (đếm sót 0) cũng là triệu chứng này.
- **Sửa (prompt `v3`)**: (1) mẫu định dạng chỉ còn chỗ trống `<...>`, không còn giá trị nào để chép (có test chặn); (2) model **liệt kê từng vật bị sót** `{category, row, column}` thay vì tự điền bảng đếm, code đếm thành `missed_per_cell` → dòng `vlm_labels` lưu như cũ (mục 7 không đổi); (3) nhắc rằng pre-label tự động thường có lỗi và hay sót vật nhỏ / xa / tối / bị che. vLLM ràng buộc theo schema câu trả lời mới (`answer_json_schema`). Tóm tắt spike ghi thêm phân bố phán quyết, số sót từng ảnh và thuộc tính để thấy ngay nếu model lại trả lời một kiểu.
- **Tốc độ**: B nhanh nhất nhưng vẫn ~52 h/10k ảnh cho một tiến trình, vượt xa cổng ≤ 10 s/ảnh. 4-bit chỉ dùng ~5 GB nên chạy **mỗi GPU một tiến trình** (`--shard`) sẽ ≈ 26 h/10k ảnh trên một máy T4 ×2; chia 4 thành viên ≈ 6–7 h mỗi người. Chốt sau khi `v3` cho nội dung dùng được (v3 sinh thêm token cho danh sách sót → chậm hơn một chút).

## Kết quả Kaggle, prompt v3 (2026-12-07, cấu hình B)

| Cấu hình | s/ảnh P50 (TB) | JSON hợp lệ | VRAM đỉnh / GPU | Khớp box | Sót: VLM / GT | Giờ/10k ảnh (1 tiến trình) |
|---|---|---|---|---|---|---|
| B 4-bit batch 4, v3 | 12,8 (15,2) | 90% (1 thiếu `]`, 1 `wrong_class` trùng lớp) | 5,3 / 5,3 GB | 49% (123 box) | **0 / 167** | 42 |

- **Thuộc tính ngữ cảnh giờ thay đổi theo ảnh** (ánh sáng good 8 / dark 5 / dim 4 / glare 1; che khuất partial 14 / none 4; độ khó easy 12 / medium 6) → không còn chép mẫu.
- **Vật bị sót: vẫn 0 ở 18/18 ảnh hợp lệ**, trong khi GT có 2–29 vật/ảnh (tổng 167): model không tìm được vật thiếu box bằng cách so 2 ảnh, kể cả khi phải liệt kê từng vật.
- **Phán quyết box gần như luôn "correct"** (113/123; GT chỉ 60/123 đúng — 33 loose, 21 FP, 5 duplicate, 4 cls): model không thấy box lệch hay box sai.
- Kết luận: Qwen3-VL-8B một lượt, 2 ảnh/prompt **không làm được thầy cho box và vật sót**; chỉ thuộc tính ngữ cảnh có vẻ dùng được (chưa đo độ đúng).

## Quy tắc chọn

1. Loại cấu hình có % JSON hợp lệ < 90%.
2. Trong số còn lại, chọn s/ảnh nhỏ nhất **nếu** khớp GT không kém cấu hình C quá 5 điểm %.
3. `hours_for_10000_images` của cấu hình chọn > ngân sách ROADMAP §5 (15–30 h) → chạy VLM trên tập con ~3k (cổng S3) hoặc giảm `--max-pixels`.

## Prompt v4: chỉ thuộc tính ảnh (quyết định 2026-12-07, PROJECT_PLAN §13)

- VLM nhìn **1 ảnh gốc** (không lưới, không box), trả `{occlusion_level, scene_difficulty, lighting}`; Set-of-Mark (`render_som.py`, `alce vlm render-samples`) bỏ. Student bỏ head + loss distill; box sai / vật sót học từ GT của mọi ảnh.
- Spike v4 đọc thẳng ảnh + nhãn BDD (dataset `solesensei_bdd100k`, không cần `alce-vlm-samples`), 60 ảnh chia đều ngày / đêm / chạng vạng, so câu trả lời với thông tin BDD: ánh sáng vs `timeofday`, che khuất vs tỉ lệ box GT cờ `occluded`, độ khó vs số box GT (≥ 10 px). Kết quả ở `comparison_with_bdd` của `summary.json`.

### Kết quả Kaggle, prompt v4 (2026-12-07, cấu hình B, 60 ảnh: 20 ngày / 20 đêm / 20 chạng vạng)

| s/ảnh P50 (TB) | JSON hợp lệ | VRAM đỉnh / GPU | Token vào / ra tối đa | Giờ/10k ảnh (1 tiến trình) |
|---|---|---|---|---|
| **3,3 (3,3)** | **100%** | 5,6 / 5,8 GB | 1.225 / 25 | **9,0** (≈ 4,5 h nếu mỗi GPU một tiến trình) |

**Cổng S3 đạt** (≥ 90% JSON, ≤ 10 s/ảnh). Độ đúng so với thông tin có sẵn (60 ảnh, chỉ báo):

| Thuộc tính | So với | Kết quả | Đánh giá |
|---|---|---|---|
| lighting | BDD `timeofday` | đêm → dark 18/20 (2 glare); ngày → dark 0/20 (good 13, dim 4, glare 3); chạng vạng → dim 11, good 7, glare 2 | **tốt** |
| occlusion_level | tỉ lệ box GT cờ `occluded` | Spearman 0,23; trung bình none 0,35 < partial 0,48 < heavy 0,75 (heavy chỉ 1 ảnh) | yếu, dưới ngưỡng 0,3 |
| scene_difficulty | số box GT / FN / lỗi / t_proxy / q_proxy (targets.parquet) | Spearman 0,06 / 0,19 / 0,12 / 0,17 / −0,33 (không đơn điệu); **17/20 ảnh đêm = hard**, chạng vạng 18/20 = medium | gần như chỉ lặp lại "trời tối" |

Nghĩa là VLM nhìn ánh sáng tốt, nhưng ánh sáng đã có sẵn trong BDD (`timeofday`); che khuất yếu; độ khó không theo số lỗi thật.

**Quyết định (trưởng nhóm, 2026-12-07):** **không chạy VLM** cho 10k ảnh; Student học thuộc tính ảnh thẳng từ nhãn BDD (thời điểm, thời tiết, loại đường, tỉ lệ vật bị che) — PROJECT_PLAN §13. Code VLM giữ lại để tham khảo.
