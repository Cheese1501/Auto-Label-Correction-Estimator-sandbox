# CLAUDE.md — ALCE (Auto-Label Correction Estimator)

Nguyên tắc cố định cho mọi phiên Claude Code của nhóm. Chi tiết nằm trong `PROJECT_PLAN.md`; file này chỉ ghi điều bắt buộc.

## Bắt đầu phiên
- Đọc `PROJECT_PLAN.md`: mục 2 (bất biến), 7 (schema), 8 (matching/target), 12 (quy ước), 13–14 (quyết định, câu hỏi mở). Lịch và phụ thuộc: `docs/ROADMAP.md`.
- Mục 9 chia thành **việc lớn** (`P1-V2`, để lập kế hoạch/báo cáo), mỗi việc gồm các **bước** (`P1-T4`). **Mỗi phiên một bước** (vd "làm P1-T4"). Xong bước: commit, rồi mở phiên mới.
- Trạng thái nằm trong repo, không nằm trong hội thoại: bước xong đánh `[x]` và cập nhật bảng "Đang ở đâu" ở đầu `PROJECT_PLAN.md` (viết bằng lời thường, không mã); việc lớn đánh `[x]` khi mọi bước xong và đạt "Xong khi"; quyết định mới ghi mục 13, điều chưa chốt ghi mục 14.

## Môi trường
- Dùng Python có sẵn + `venv`/`pip` (không bắt buộc uv/conda). Code giữ tương thích **Python 3.11** (Kaggle); CI chạy 3.11 và 3.13.
- Cài: `pip install -e ".[dev]"` (chạy lại sau khi đổi `pyproject.toml` hoặc tên module).
- Đường dẫn dữ liệu chỉ lấy qua `alce.configuration.resolve_path(...)` + `configs/paths.yaml` (`ALCE_ENV` = local | kaggle | server), không viết cứng.
- Windows/PowerShell: script Python dài thì ghi ra file rồi chạy, không nhét inline.

## Đặt tên (bắt buộc)
- Tên file, hàm, biến, lệnh CLI, khóa config: **viết đầy đủ, nói rõ làm gì** (`load_bdd_labels`, `compute_q_proxy`, `ground_truth_boxes`). Không viết tắt (`cfg`, `gt`, `img`, `pred`, `infer`, `stats`, `n_`…).
- Được giữ: thuật ngữ chuẩn (TP/FP/FN, IoU, BDD, YOLO, VLM, NMS, COCO, JSON, CVAT, ONNX, CRC, CQR, o2o/o2m), **tên cột schema mục 7** (`tp`, `n_loc`, `bdd_cls`, `cx`, `conf`…) và ký hiệu trong plan (`tau_pre`, `q_proxy`, `t_proxy`).

## Bất biến — không tự ý đổi
- `splits.json` (I1–I3), schema mục 7 (I8, đổi phải tăng `SCHEMA_VERSION`), class map + ngưỡng kích thước (I6), `tau_pre` (I5), guideline + giao thức đo CVAT (I9), trọng số YOLO đóng băng (I4, kiểm sha256).
- Cần đổi: dừng lại, hỏi trưởng nhóm, ghi vào mục 13/14.

## Kiểm tra & Git
- Trước mỗi commit: `ruff format .`, `ruff check .`, `pytest -m "not slow"` — **chỉ commit khi tất cả qua**. Có dữ liệu/trọng số thì chạy thêm `pytest -m slow`.
- Test viết cùng code; test chạm dữ liệu thật hoặc model đánh dấu `@pytest.mark.slow` và tự `skip` khi thiếu file.
- Chỉ hai nhánh: commit thẳng vào `dev` (`git pull --rebase` trước khi push). `main` chỉ nhận `dev` qua PR ở mốc M0…M6.
- Commit message: `P1-T4: <mô tả>` (mã bước, không dùng mã việc lớn).
- Không commit dữ liệu BDD, trọng số, cache, `outputs/`, `.claude/`. Ngoại lệ duy nhất: `tests/fixtures/bdd/` (20 ảnh).

## Làm việc với người dùng
- Trả lời bằng tiếng Việt; code, comment, commit message bằng tiếng Anh.
- Báo người dùng khi cần họ làm: tải dữ liệu, mở PR, chạy notebook Kaggle, gán nhãn CVAT.
- Kaggle: mỗi người chỉ dùng tài khoản của mình; job dài phải có checkpoint, chạy tiếp được, chia `--shard i/N` nếu cần.

## Lệnh hay dùng
```
alce --help
alce config paths
alce bdd statistics
alce yolo inference --device cuda      # -> outputs/yolo_preds.parquet
alce yolo statistics
alce targets build                     # -> outputs/targets.parquet
```
