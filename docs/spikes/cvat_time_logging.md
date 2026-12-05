# Spike S4 — CVAT: task, gán job, log thời gian theo ảnh

Script: `spikes/cvat_time_logging.py` (`create` / `export` / `delete`, tùy chọn `--images-per-job N`). Chạy ngày 2026-12-06 trên máy lead.

**Kết luận chính: đo bằng job 50 ảnh** (quyết định 2026-12-06, mục 13). Thời gian từng ảnh tách bằng sự kiện `change:frame`; đã kiểm chứng ở phần "Job nhiều ảnh" dưới.

## Câu hỏi và kết quả

| Câu hỏi (mục 4, S4) | Kết quả |
|---|---|
| Bản CVAT | **2.74.1**, tự cài bằng Docker, có analytics (ClickHouse + Vector + Grafana). `cvat-sdk==2.74.1` (phải cùng bản với server) |
| `segment_size` qua `cvat-sdk` | Chạy được: `segment_size=1` → 10 job; `segment_size=10` → 1 job 10 ảnh |
| Import pre-label | `task.update_annotations(shapes=[rectangle...])`: 118 box o2o `is_prelabel` của 10 ảnh fixture, khớp `yolo_preds.parquet` |
| Gán assignee bằng script | `client.jobs.retrieve(id).update({"assignee": user_id})` chạy được |
| Log sự kiện có timestamp theo job | **Có.** Mỗi sự kiện có `timestamp` (ms, UTC), `job_id`, `task_id`, `user_id`, `source` (client/server), `scope` |
| Xuất bằng API nào | `POST /api/events/export?task_id=…` → `rq_id` → `client.wait_for_completion(rq_id)` → tải `result_url` (CSV) bằng `Downloader` của SDK. API GET `/api/events` cũ không còn dùng cho export |
| Quyền | Access token phải **không** "Read only" (token read-only bị 403 khi tạo task) |

Các cột CSV: `scope, obj_name, obj_id, obj_val, source, timestamp, count, duration, project_id, task_id, job_id, user_id, user_name, user_email, org_id, org_slug, payload, access_token_id`.
Lưu ý: CSV chứa **email người dùng**, nên chỉ để trong `outputs/` (không commit, không chia sẻ thô).

## Thời gian theo job — 4 job lead làm thử (nhánh Correct)

| Job | Sự kiện client | Khoảng giữa sự kiện client, bỏ nghỉ > 60 s | Mở job → completed | CVAT `send:working_time` |
|---|---|---|---|---|
| 41 | 18 | 77,0 s | 73,0 s | 80,6 s |
| 42 | 31 | 83,0 s | 70,6 s | 85,9 s |
| 43 | 18 | 52,1 s | 50,8 s | 53,0 s |
| 44 | 35 | 115,2 s | 113,2 s | 116,5 s |

- CVAT **tự tính thời gian làm việc**: sự kiện server `send:working_time` (trường `duration` = `payload.working_time`, ms), gửi theo từng đợt sự kiện của client. Tổng theo job gần bằng "mở job → sự kiện client cuối".
- Ba cách đo lệch nhau 1–15 s. Chênh lệch chủ yếu là **sau khi bấm Finish**: người dùng còn ở trang job vài giây trước khi chuyển sang job khác (job 42: 12 s).
- Job chưa mở thì chỉ có sự kiện server lúc tạo task (`create:job`, `update:job`…), nên phải lọc theo `source = client` và tính từ `load:job` đầu tiên.

## Job nhiều ảnh (1 job × 10 ảnh, `--images-per-job 10`)

Client ghi `change:frame` mỗi lần chuyển ảnh, payload `{"from": 3, "to": 4, "step": 1}` (lùi ảnh: `step: -1`). Thời gian một ảnh = tổng khoảng giữa các sự kiện client trong lúc ảnh đó đang hiện, bỏ khoảng > 60 s; quay lại ảnh thì cộng dồn.

| Ảnh | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| Giây | 28,8 | 46,8 | 31,3 | 102,0 | 52,5 | 30,7 | 81,0 | 45,2 | 68,1 | 15,2 |
| Lượt mở | 1 | 1 | 2 | 2 | 1 | 1 | 3 | 3 | 1 | 1 |

Tổng theo ảnh **501,6 s** = khoảng giữa sự kiện của cả job (501,6 s) = `working_time` CVAT (501,6 s) ≈ mở job → completed (501,8 s). (Ảnh 0–3 đã làm ở lần thử 1 ảnh/job nên số đo chỉ để kiểm tra kỹ thuật, không dùng làm dữ liệu.)

## Kết luận / đề xuất cho P3-T1, P3-T4

1. Nguồn thời gian: log sự kiện CVAT. **Không cần** đồng hồ phía app; P3-T3 (`next_job_app`) bị bỏ.
2. Giao thức: **50 ảnh/job**, `active_seconds` của một ảnh như mục trên. Cần thêm quy tắc loại ảnh "bị lướt qua" (không có thao tác / quá ngắn). ⚠ Chốt ở P3-T1.
3. **Chưa kiểm chứng**: so với đồng hồ bấm tay (10 ảnh, lệch ≤ 10%), thuộc P3-T4; trường hợp có khoảng nghỉ > 60 s; nhánh Manual.
4. Mỗi người một CVAT local, nên cả 5 máy phải cùng bản 2.74.1 và bật analytics. P3-T2 cần lệnh kiểm tra phiên bản và analytics trước khi tạo task.

## Dọn dẹp

`python spikes/cvat_time_logging.py delete [--images-per-job 10]` xóa đúng task `alce-spike-s4` / `alce-spike-s4-10-per-job` (không đụng task khác).
