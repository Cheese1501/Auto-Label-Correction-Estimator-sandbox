# CLAUDE.md — ALCE (Auto-Label Correction Estimator)

Dự đoán chất lượng bộ pre-label YOLO26 trên ảnh BDD100K (Q), thời gian người sửa (T, T vẽ mới) và số lỗi, rồi định tuyến ảnh vào Auto-Accept / Correction / Manual. Bộ chấm chính là **LightGBM** (đoán Q + số lỗi từng loại) trên đặc trưng YOLO, hình học, OpenCV, DINOv3 tóm tắt và câu trả lời **Jev** (TypeSafe AI, chạy theo lô); Student (~5M tham số, đặc trưng đóng băng YOLO26 + DINOv3) là biến thể so sánh. VLM đã thử làm "thầy" nhưng không dùng. **Không đo thời gian người** (bỏ 2026-12-07): nhãn BDD là người gán mô phỏng; thời gian = số lỗi × bảng đơn giá lấy từ tài liệu (có khoảng) + phân tích độ nhạy; không có T P90. Chi tiết: PROJECT_PLAN mục 1, 8, 13.

Nguồn sự thật: `PROJECT_PLAN.md` (bất biến mục 2, schema mục 7, matching/target mục 8, các bước mục 9, kiến trúc mục 10, quyết định mục 13, câu hỏi mở mục 14). Lịch: `docs/ROADMAP.md`.

## Cấu trúc
```
configs/          YAML theo chủ đề (paths, data, student, vlm, features, ...) + splits.json, pilot_manifest.csv
src/alce/
  data/           đọc nhãn BDD, class map, YOLO inference, matching, targets, splits, schemas
  features/       64 thống kê ảnh, cache đặc trưng zarr (YOLO P3/P4/P5 + DINOv3)
  vlm/            VLM teacher (đã thử ở S3, KHÔNG dùng; giữ để tham khảo)
  model/          Student: attention, token_geometry, fn_queries, student
  pilot/          lấy mẫu pilot, gói cho thành viên, CVAT, xuất thời gian (đo thời gian đã bỏ; giữ tham khảo)
  baseline/       A0 LightGBM (đang mở rộng thành bộ chấm chính, P4-V2)
  jev/ cost_model/  (chưa code) câu hỏi Jev chạy theo lô; bảng đơn giá + độ nhạy
  train/          dữ liệu huấn luyện, augment nhãn, stage1 (vòng huấn luyện GĐ1 + MLflow)
  calibration/    isotonic (q_cal), CRC (τ_accept); CQR (t90_cqr) không dùng nữa
  evaluation/ routing/ export/   (chưa code)
  command_line.py lệnh `alce`
kaggle/           notebook mỏng: clone repo -> gọi `alce ...` -> lưu output
spikes/           script thử nghiệm Phase 0 (kết quả ghi ở docs/spikes/)
tests/            pytest; tests/fixtures/bdd/ = 20 ảnh mẫu
```

## Lệnh
```
pip install -e ".[dev]"            # chạy lại sau khi đổi pyproject.toml hoặc tên module; thêm .[vision] để chạy YOLO/DINO
ruff format . ; ruff check .
pytest -m "not slow"               # nhanh; `pytest -m slow` khi có dữ liệu BDD + trọng số
alce --help                        # nhóm: config bdd yolo targets splits features baseline train pilot cvat vlm
alce config paths
alce yolo inference --device cuda  # -> outputs/yolo_preds.parquet
alce targets build                 # -> outputs/targets.parquet
alce features cache --shard 1/2    # -> cache zarr; `alce features verify-cache` để kiểm
alce train stage1 --variant A4     # Student GĐ1 -> outputs/stage1/A4_seed0/; --resume-from, --time-limit-hours
alce vlm run-teacher --shard 1/4    # không dùng (giữ tham khảo)
```

## Quy tắc code
- **Python 3.11** tương thích (Kaggle); CI chạy 3.11 và 3.13. Ruff dòng tối đa 100 ký tự.
- **Đặt tên đầy đủ, nói rõ làm gì** cho file, hàm, biến, lệnh CLI, khóa config (`load_bdd_labels`, `ground_truth_boxes`). Không viết tắt (`cfg`, `gt`, `img`, `pred`, `infer`, `stats`, `n_`…). Được giữ: thuật ngữ chuẩn (TP/FP/FN, IoU, BDD, YOLO, VLM, NMS, COCO, JSON, CVAT, ONNX, CRC, CQR, o2o/o2m), tên cột schema mục 7 (`tp`, `n_loc`, `bdd_cls`, `cx`, `conf`…), ký hiệu trong plan (`tau_pre`, `q_proxy`, `t_proxy`).
- Code, comment, docstring, commit message bằng **tiếng Anh**.
- Đường dẫn chỉ lấy qua `alce.configuration.resolve_path(...)` + `configs/paths.yaml` (`ALCE_ENV` = local | kaggle | server; biến `ALCE_PATH_<KHÓA>` ghi đè). Không viết cứng.
- Tham số đặt trong `configs/*.yaml`, không rải hằng số trong code.
- Gói nặng (torch, ultralytics, transformers, zarr) import trong hàm hoặc nằm trong extra, để lõi nhẹ.
- Job dài (Kaggle) phải chạy tiếp được sau khi bị ngắt: checkpoint, `--resume-from`, `--shard i/N`, `--time-limit-hours`.

## Test
- Viết test cùng code. Test chạm dữ liệu thật hoặc trọng số: `@pytest.mark.slow` và tự `skip` khi thiếu file. Test cần torch dùng `pytest.importorskip("torch")`.
- CI chỉ cài `.[dev]` + torch CPU + OpenCV headless: test cần thư viện khác phải `importorskip`.

## Bất biến — không tự ý đổi
- `splits.json` (I1–I3), schema mục 7 (I8; đổi phải tăng `SCHEMA_VERSION`), class map + ngưỡng kích thước (I6), `tau_pre` (I5), trọng số YOLO đóng băng (I4, kiểm sha256), DINOv3 ghim revision + sha256.
- Cần đổi: dừng lại, hỏi trưởng nhóm, ghi vào mục 13/14.

## Git
- Trước mỗi commit: `ruff format .`, `ruff check .`, `pytest -m "not slow"` — **chỉ commit khi tất cả qua**.
- Commit thẳng vào `dev` (`git pull --rebase` trước khi push). `main` chỉ nhận `dev` qua PR ở mốc M0…M6.
- Commit message: `P4-T2: <mô tả>` (mã bước ở mục 9).
- Xong một bước: đánh `[x]` ở mục 9, cập nhật bảng "Đang ở đâu" đầu `PROJECT_PLAN.md` (lời thường); quyết định mới ghi mục 13, điều chưa chốt ghi mục 14.
- Không commit dữ liệu BDD, trọng số, cache, `outputs/`, `.claude/`, `.env`. Ngoại lệ: `tests/fixtures/bdd/`.

## Lưu ý kỹ thuật đã gặp
- Xuất ONNX dùng `torch.onnx.export(..., dynamo=False, opset_version=17)`: exporter dynamo lỗi với SDPA có mask.
- TensorRT 11 chỉ có mạng định kiểu chặt: engine fp16 dựng từ ONNX của model `.half()`. DINOv3 phải giữ LayerNorm + attention ở fp32, nếu không ra NaN. So khớp engine phải đếm NaN/Inf.
- Không dùng op cần plugin TensorRT (vd RoiAlign — Windows thiếu plugin); RoIAlign của Student viết bằng `grid_sample`.
- Windows: script Python dài ghi ra file rồi chạy; đặt `PYTHONIOENCODING=utf-8` khi in tiếng Việt/ký tự đặc biệt. Cache Hugging Face ở `E:\huggingface` (`HF_HOME`).
- Notebook trong `kaggle/` đang mở trong VS Code có thể bị lưu đè bằng bản cũ: kiểm `git diff` trước khi commit.
- Kaggle: repo private → clone bằng secret `GITHUB_TOKEN` (xóa khỏi git config ngay sau clone); DINOv3 cần secret `HF_TOKEN`; dataset đặc trưng DINO để Private.

## Làm việc với người dùng
- Trả lời bằng tiếng Việt, giải thích bằng lời thường.
- Báo rõ khi cần người dùng làm: tải dữ liệu, mở PR, chạy notebook Kaggle, tạo token/secret (không bao giờ dán token vào chat).
- Kaggle: mỗi người chỉ dùng tài khoản của mình.
