# Nhánh ACCEPT của router ALCE: cách bị tắt, hệ quả, và các cách bật lại (trạng thái 13/12/2026)

Nguồn: bản checkout chỉ đọc của nhánh làm việc (HEAD `063da2f`, "docs: progress report for 13/12"), gọi tắt là `SB`; nhánh `origin/sandbox-cheese` (HEAD `717ed68`), gọi tắt là `CHEESE`. Mọi trích dẫn có dạng `đường_dẫn:dòng` tương đối với gốc repo. Báo cáo tiến độ là `reports/Báo cáo tiến độ - kasdie.md` (gọi tắt là `KASDIE`). Không có `data/`, `models/` hay `experiments/` trong checkout, nên mọi số liệu đều lấy từ báo cáo, không đo lại. Phép tính Clopper–Pearson ở mục 3 do tôi tự chạy (scipy) trên các tỉ lệ đã báo cáo.

## 1. ACCEPT được chặn và tắt chính xác thế nào (tune-gate → calibrate → locked policy → decide/API/dashboard/CVAT)

### Takeaway
ACCEPT bị khóa ở **hai tầng**. Tầng thứ nhất là `RoutingPolicy.accept_mask`, gồm 7 điều kiện AND. Tầng thứ hai là cờ `accept_kept` theo từng nguồn ước lượng (base/fused) do `calibrate` ghi vào `locked_policy.json`. Mọi nơi dùng policy đã khóa đều đi qua `locked_routing_policy`, hàm này đặt `accept_base_estimates=False` khi `accept_kept` là false hoặc chưa có. Trên thực tế API mặc định (V3 binary) và nhánh "legacy" dùng cho demo đều không bao giờ trả ACCEPT.

### Cited Findings
**Config**
- `accept.enabled: true` nên ACCEPT không bị tắt bằng config. Các ngưỡng gồm: `quality_minimum 0.8`, `bad_probability_maximum 0.02`, `expected_operations_maximum null`, `critical_miss_probability_maximum 0.10` (luật an toàn, "not tuned for cost"), `ood_quantile 0.99`, `effort_maximum 0.2`, `false_acceptance_rate_limit 0.05`, `confidence_level 0.95`, `minimum_accepted_for_bound 30`, `risk_coverage_levels [0.01…0.30]` ("Report only… does not change the policy"). Nguồn: [configs/routing.yaml:3-26](configs/routing.yaml).
- Lưới tune: `quality_minimum_grid [0,0.7,0.8,0.85]`, `bad_probability_maximum_grid [0.01,0.02,0.05,0.1]`, `expected_operations_maximum_grid [2,5,null]`, `correction_margin_grid`, `effort_low_cut_grid 0.14–0.30`, `effort_medium_cut_grid 0.32–0.55`. Nguồn: [configs/routing.yaml:44-56](configs/routing.yaml).

**Tầng 1: `accept_mask`**
- Hàm trả toàn false nếu `accept_enabled` là false. Nếu không, ảnh được ACCEPT khi thỏa đủ: `source_allowed` (cột `fused` chọn giữa `accept_fused_estimates` và `accept_base_estimates`), `p_critical_miss <= 0.10` (NaN thì chặn), `ood_score <= ood_threshold`, `quality >= quality_minimum`, `p_bad <= bad_probability_maximum`, `expected_operations` đạt (NaN thì bỏ qua kiểm), `effort <= effort_accept_maximum` (NaN thì bỏ qua kiểm). Nguồn: [src/alce/routing/policy.py:83-107](src/alce/routing/policy.py).
- `decide`: ACCEPT được xét trước. Sau đó ảnh có `high_effort` (E ≥ τ_manual 0,7, và chỉ khi không ACCEPT) đi MANUAL. Còn lại, ảnh đi CORRECTION nếu `C_m − C_c > margin`, ngược lại đi MANUAL. Lý do được ghi là `LOW_PREDICTED_RISK`, `POSITIVE_EXPECTED_SAVING`, `HIGH_PREDICTED_EFFORT` hoặc `MANUAL_NOT_MORE_EXPENSIVE`. Nguồn: [policy.py:115-137](src/alce/routing/policy.py).

**tune-gate**
- `tune-gate` chỉ chạy trên `estimator_val` ([pipeline.py:1666-1667](src/alce/pipeline.py)). Nó tune cặp ngưỡng effort theo QWK, rồi đặt `effort_accept_maximum = effort_cuts["low_maximum"]`, tức ACCEPT chỉ cho mức Low dự đoán ([pipeline.py:1678-1680](src/alce/pipeline.py)).
- Lệnh duyệt tích Descartes của các lưới. Thiết lập nào không đạt `meets_quality_constraint(routes, split_targets, limit, level)` thì bị bỏ; trong số còn lại, lệnh chọn tổng chi phí nhỏ nhất ([pipeline.py:1688-1711](src/alce/pipeline.py)). Kết quả ghi vào `models/policy/locked_policy.json`, kèm `effort_level_cuts` ([pipeline.py:1714-1718](src/alce/pipeline.py)).
- `meets_quality_constraint` trả **True khi không có ảnh nào được ACCEPT**, và không có điều kiện số ảnh tối thiểu. Nguồn: [src/alce/evaluation/policy_replay.py:59-66](src/alce/evaluation/policy_replay.py).

**calibrate**
- `calibrate` chỉ chạy trên split `calibration`. Lệnh refit CQR cho Δ (và E theo nhóm), lưu lại `estimator.pkl`, rồi ghi lại `predictions_*.parquet` cho cả ba split (với biến thể D-LLM thì merge `decision_override`). Sau đó lệnh dựng `RoutingPolicy(**locked["policy"])` ("ACCEPT not yet restricted") và gọi `accept_risk_check(routes, bad, limit=0.05, level=0.95, minimum=30)`: một lần cho base trên mọi ảnh calibration, một lần cho fused chỉ trên các ảnh đã fused. Khi chưa bật fusion, lệnh ghi `{"accept_kept": False, "reason": "fusion not enabled"}`. Nguồn: [pipeline.py:1741-1820](src/alce/pipeline.py).
- `accept_risk_check` tính `keep = accepted_count >= minimum_accepted and upper <= limit`. Cận trên CP một phía bằng 1,0 khi không ACCEPT ảnh nào. Nguồn: [policy.py:158-189](src/alce/routing/policy.py).

**Locked policy**
- `locked_routing_policy(locked)` dựng lại `RoutingPolicy(**locked["policy"])` rồi AND cờ `accept_*_estimates` với `accept_checks[source].accept_kept`. Khi chưa có `accept_checks` thì không ACCEPT gì. Nguồn: [policy.py:143-155](src/alce/routing/policy.py).
- CLAUDE.md bắt buộc `decide`, `evaluate`, `sensitivity` và API đi qua hàm này, không được gọi `RoutingPolicy(**locked["policy"])` trực tiếp. Nguồn: [CLAUDE.md:102](CLAUDE.md).

**Người dùng policy đã khóa**
- `evaluate` dùng `policy = locked_routing_policy(locked)` cho từng variant, B9 và B10. Lệnh còn ghi thêm `B1b_binary_correction_manual = policy.with_changes(accept_enabled=False)` cho variant đã khóa. Nguồn: [pipeline.py:1890-1916](src/alce/pipeline.py).
- `sensitivity` cũng dùng `locked_routing_policy(locked)`. Nguồn: [pipeline.py:2197](src/alce/pipeline.py).
- `decide` dùng `build_decisions(estimates, locked_routing_policy(locked), …)` ([pipeline.py:2264-2286](src/alce/pipeline.py)). `build_decisions` chỉ gọi `policy.decide` ([src/alce/routing/decide.py:47-50](src/alce/routing/decide.py)).

**API**
- `InferenceEngine.from_artifacts` mặc định đọc `binary_v3.json` và dùng `BinaryRoutingPolicy()`, chỉ có hai route `AI_ASSISTED` / `MANUAL`. Chỉ khi `legacy=True` nó mới đọc `locked_policy.json` và dùng `locked_routing_policy(locked)`. Nguồn: [src/alce/service/inference.py:105-147](src/alce/service/inference.py); [src/alce/routing/binary.py:12-15, 38-52](src/alce/routing/binary.py).
- Schema V3 khóa `route: Literal["AI_ASSISTED","MANUAL"]` ([src/alce/service/schema.py:28](src/alce/service/schema.py)). `alce serve --legacy` mới phục vụ ba route ([pipeline.py:2442-2460](src/alce/pipeline.py)).
- Demo ngày 13/12 chạy `alce serve --legacy --web` với `ALCE_PATH_MODELS=models/v7_context2` (B5c, policy ba nhánh đã khóa). Nguồn: [KASDIE:416](reports/Báo%20cáo%20tiến%20độ%20-%20kasdie.md).

**Web và dashboard**
- `web.py` có `ROUTES = ("ACCEPT","CORRECTION","MANUAL")`, lời giải thích cho `REASON_ACCEPT`, và đọc `effort_level_cuts` từ `locked_policy.json` qua `@lru_cache`. Nguồn: [src/alce/service/web.py:42-56, 113-127](src/alce/service/web.py).
- `dashboard/demo_page.py` hard-code `EFFORT_LOW_MAXIMUM = 0.26`, `EFFORT_MEDIUM_MAXIMUM = 0.41`, `CRITICAL_MISS_THRESHOLD = 0.10` và `BAD_PROBABILITY_THRESHOLD = 0.01`. Hàm `blocking_accept_reasons` dùng các hằng số đó để giải thích "Vì sao không giữ nguyên?". Nguồn: [dashboard/demo_page.py:32-35, 746-765, 1116-1123](dashboard/demo_page.py).
- `dashboard/app.py` có `ROUTE_LABELS["ACCEPT"] = "Giữ nguyên"`, nhưng `BATCH_ROUTE_LABELS["ACCEPT"] = "Kiểm tra nhanh"`, kèm chú thích "Ảnh kiểm tra nhanh vẫn cần người duyệt trong CVAT". Nguồn: [dashboard/app.py:58-59, 1022-1023](dashboard/app.py).

**CVAT**
- `plan_routed_tasks` tạo một task cho mỗi route có ảnh. ACCEPT **có** task, có import pre-label (`import_prelabels = route != MANUAL`), với business status `auto_accepted_candidate  # not reviewed by a person`. Không có nhánh lấy mẫu audit/QC nào. Nguồn: [src/alce/annotation/formats.py:24-31, 51-77](src/alce/annotation/formats.py).
- `export-cvat` đẩy toàn bộ task theo `decisions_<split>.parquet` ([pipeline.py:2288-2321](src/alce/pipeline.py)). Luồng web/dashboard dùng `send_batch_to_cvat` → `plan_routed_tasks` ([src/alce/annotation/uploaded_batch.py:82-109](src/alce/annotation/uploaded_batch.py)). Riêng demo một ảnh ẩn nút gửi CVAT khi route là ACCEPT ([tests/test_dashboard.py:272](tests/test_dashboard.py)).

**Test khẳng định hành vi ACCEPT**
- `test_accept_risk_check_switches_accept_off`: 20% bad thì tắt; 100 ảnh sạch với giới hạn 0,1 thì giữ; dưới `minimum_accepted` thì tắt. Nguồn: [tests/test_routing.py:84-92](tests/test_routing.py).
- `test_nothing_is_accepted_before_calibration` và `test_accept_follows_the_checked_estimate_source` (base, fused, fallback khi Jev lỗi). Nguồn: [tests/test_routing.py:136-158](tests/test_routing.py).
- Test end-to-end: `accept_checks.base.accept_kept is False` vì chỉ có 8 ảnh calibration. Nguồn: [tests/test_pipeline_end_to_end.py:144-148](tests/test_pipeline_end_to_end.py).
- Các test khác: `tests/test_service.py:119` dùng `locked_routing_policy`; `tests/test_annotation.py:40` kiểm ACCEPT có import pre-label; `tests/test_simulator.py:34-56` kiểm luật hòa thì MANUAL và mức phạt λ = 2; `tests/test_evaluation.py:55, 242-262` kiểm always-ACCEPT và tách regret; `tests/test_risk_coverage.py`.

**Kết quả thực tế**
- Ngay cả 50 ảnh có p_bad thấp nhất cũng có cận CP 95% từ 12% đến 34%, với cả ba định nghĩa "bad". `calibrate` ghi `accept_kept: false`, nên mọi ảnh đi CORRECTION hoặc MANUAL. Nguồn: [KASDIE §4.5:136-138](reports/Báo%20cáo%20tiến%20độ%20-%20kasdie.md).
- Mốc end-to-end B5: 82,5% ảnh là `bad`; ở giới hạn 5%, policy "không ACCEPT ảnh nào". Chi phí 106,35 s/ảnh, so với luôn CORRECTION 106,28 s và oracle 96,94 s. Nguồn: [KASDIE:364](reports/Báo%20cáo%20tiến%20độ%20-%20kasdie.md).

### Inferences
- **ACCEPT nhiều khả năng đã chết ngay ở `tune-gate`, trước cả `calibrate`.** Có hai căn cứ. Thứ nhất, `p_bad` hiệu chuẩn logistic có ECE khoảng 0,01 ([KASDIE:376](reports/Báo%20cáo%20tiến%20độ%20-%20kasdie.md)). Thứ hai, 2% ảnh có p_bad thấp nhất vẫn có 23% ảnh bad. Từ đó suy ra p_bad nhỏ nhất có lẽ quanh 0,15–0,25, vượt mức cao nhất của lưới `bad_probability_maximum_grid` là 0,1. Nếu vậy `accept_mask` trả rỗng với mọi điểm trong lưới, và `meets_quality_constraint` trả True một cách "vô nghĩa". Khi đó `tune-gate` thực chất chỉ tune `correction_margin`, còn các ngưỡng ACCEPT bị khóa theo thứ tự duyệt (thiết lập đầu tiên có chi phí nhỏ nhất). `calibrate` sau đó thấy `accepted_count = 0`, cận bằng 1,0, nên tắt ACCEPT. Đây là suy luận chưa kiểm được vì không có `locked_policy.json` và `predictions_calibration.parquet`. Cần mở `accept_checks.base.accepted_count` trong file khóa để xác nhận.
- Vì vậy chỉ **nới `false_acceptance_rate_limit` thì không bật được ACCEPT** khi lưới `bad_probability_maximum_grid` vẫn dừng ở 0,1 (xem mục 3a).
- API mặc định (V3 binary) không có khái niệm ACCEPT, nên dù `accept_kept` có thành true thì đường `alce serve` không cờ cũng không thay đổi. Chỉ `--legacy`, `decide`, `export-cvat` và `evaluate` chịu ảnh hưởng.

### Gaps
- Chưa có nội dung thật của `models/v7_context2/policy/locked_policy.json` (ngưỡng đã khóa, `accepted_count`, `upper_bound`), cũng như phân bố p_bad trên calibration. Thiếu các file này thì không xác nhận được giả thuyết "chết ở tune-gate".

## 2. Hệ quả khi ACCEPT tắt

### Takeaway
Khi ACCEPT tắt, router chỉ còn chọn giữa CORRECTION và MANUAL. Trên `calibration`, hai nhánh này gần như trùng với "luôn CORRECTION" (106,35 so với 106,28 s; B5c 106,4 so với 106,3). Khoảng cách tới oracle là khoảng 9,4 s/ảnh, và **gần như toàn bộ** nằm ở phần ACCEPT mà oracle dùng cho 17,5% ảnh. Các nhãn "Giữ nguyên" và "Low/EASY", báo cáo risk–coverage, kịch bản λ và nhánh ACCEPT trong CVAT đều chỉ còn để trình bày.

### Cited Findings
**Chi phí**
- Bảng workflow trên 3.926 ảnh calibration (base_v1): luôn vẽ lại 189,5 s/ảnh; luôn giữ nguyên 193,9 (82,5% ảnh giữ nguyên bị lỗi, 912 ảnh sót người); luôn sửa 106,3 (−43,9%); B5c 106,4 (MANUAL 1,0%, bắt được 6/10 ảnh oracle MANUAL); oracle 96,9 (ACCEPT 17,5%). Nguồn: [KASDIE:426](reports/Báo%20cáo%20tiến%20độ%20-%20kasdie.md).
- Mọi bộ chấm (B5, D-LLM, B5 + openjev, B5 logistic) đều cho khoảng 106,3 s/ảnh "vì không ACCEPT ảnh nào". Vì vậy phép so sánh chuyển sang AURC, AUROC và QWK. Nguồn: [KASDIE:364, 367, 370, 376](reports/Báo%20cáo%20tiến%20độ%20-%20kasdie.md).
- Ở `CHEESE`, profile khác cho cùng kết luận: B5 112,74, B8 112,80, luôn CORRECTION 112,68, oracle 102,80, ACCEPT bị bỏ (0 ảnh). Nguồn: [CHEESE `reports/Báo cáo tiến độ - cheese.md` §4.4:84-94](reports/Báo%20cáo%20tiến%20độ%20-%20cheese.md).
- Luật τ_manual chuyển 34 ảnh sang MANUAL trên calibration và tốn thêm 286 s mô phỏng trên toàn tập. Nguồn: [KASDIE §4.4:131-134](reports/Báo%20cáo%20tiến%20độ%20-%20kasdie.md).

**Cách tính chi phí**
- ACCEPT sai tốn `λ·min(C_c, C_m)` với λ = 2 (`false_acceptance_penalty_factor: 2.0`). ACCEPT đúng tốn 0. Nguồn: [src/alce/simulator/cost.py:109-139](src/alce/simulator/cost.py); [configs/cost_profiles.yaml:7-9](configs/cost_profiles.yaml).
- `policy_outcome` tách regret thành `regret_accept_decisions` và `regret_correction_manual_choice`. Nguồn: [src/alce/evaluation/metrics.py:138-176](src/alce/evaluation/metrics.py).

**Baseline B1b và gap_closed**
- `evaluate` ghi `B1b_binary_correction_manual` là policy khóa với `accept_enabled=False` ([pipeline.py:1912-1916](src/alce/pipeline.py)). Khi `accept_kept` là false, B1b và variant khóa cho kết quả **trùng nhau từng route**.
- `gap_closed` được tính so với B2b và chỉ cho các method đạt ràng buộc chất lượng ([policy_replay.py:249-266](src/alce/evaluation/policy_replay.py)). Một policy không ACCEPT gì luôn "đạt" ràng buộc theo định nghĩa ([policy_replay.py:62-64](src/alce/evaluation/policy_replay.py)).

**Risk–coverage**
- `evaluate` ghi `risk_coverage_curves.csv` và `risk_coverage_levels.csv`. Ngưỡng được chọn trên calibration bằng SGR với tìm nhị phân và Bonferroni, rồi báo độ phủ và rủi ro trên test. Bước này **chỉ dùng điểm `p_bad`** (hoặc 1 − confidence cho B2, điểm của B2b), không áp các bộ lọc `p_critical_miss`, effort, OOD và Q của `accept_mask`. Nguồn: [pipeline.py:2055-2126](src/alce/pipeline.py); [src/alce/evaluation/risk_coverage.py:75-151](src/alce/evaluation/risk_coverage.py).
- Các mức 0,15/0,20/0,30 được thêm ngày 13/12 "chỉ để báo cáo, policy không đổi". Nguồn: [configs/routing.yaml:24-26](configs/routing.yaml); [KASDIE:389](reports/Báo%20cáo%20tiến%20độ%20-%20kasdie.md).
- AURC hiện tại: B5 0,655; B5 logistic 0,644; B5c 0,638. Nguồn: [KASDIE:364, 376, 391](reports/Báo%20cáo%20tiến%20độ%20-%20kasdie.md).

**Demo, UI và API**
- Đường `--legacy` chỉ trả CORRECTION hoặc MANUAL. Trang demo luôn hiện "Vì sao không giữ nguyên?" kèm lý do suy từ các hằng số hard-code ([demo_page.py:1116-1123](dashboard/demo_page.py)).
- Chỉ số "Tỉ lệ giữ nguyên" của dashboard ([dashboard/app.py:694](dashboard/app.py)) luôn bằng 0%.
- Trường `proxy_accept_seconds: 0.0` vẫn có trong payload legacy ([inference.py:295](src/alce/service/inference.py)) và bị xóa ở V3 ([inference.py:222](src/alce/service/inference.py)).

**CVAT**
- Không có task ACCEPT nào được tạo vì không có ảnh ACCEPT ([formats.py:61-64](src/alce/annotation/formats.py)). Repo không có nhánh audit hay QC lấy mẫu: grep "audit|QC|sample" trong `formats.py` và `cvat_adapter.py` chỉ ra docstring "nothing is ever marked completed or accepted" ([cvat_adapter.py:7](src/alce/annotation/cvat_adapter.py)).
- `audit_v3.py` là kiểm tra rò rỉ và dữ liệu, không phải lấy mẫu QC ([src/alce/evaluation/audit_v3.py:1, 34-40](src/alce/evaluation/audit_v3.py)).

**Ý nghĩa mức "Low"**
- `predicted_effort_level` dùng ngưỡng khóa 0,26/0,41. Ảnh có p_critical_miss > 0,10 hoặc thiếu giá trị này được nâng lên tối thiểu Medium. Nguồn: [src/alce/simulator/effort.py:117-155](src/alce/simulator/effort.py).
- Trên calibration, cách đoán mức đang dùng có QWK 0,442 và đoán đúng 40% ảnh Low. Nguồn: [KASDIE §4.3:108-120](reports/Báo%20cáo%20tiến%20độ%20-%20kasdie.md).
- Thiết kế ban đầu: "ACCEPT cần mức dự đoán Low". Nguồn: [CLAUDE.md:91](CLAUDE.md).

### Inferences
- **Trần lợi ích hiện tại gần như bằng 0.** Router chỉ còn đường CORRECTION/MANUAL. B5c bắt được 6/10 ảnh oracle MANUAL trên 3.926 ảnh, nên phần regret CORRECTION/MANUAL rất nhỏ. Khoảng 9,4 s/ảnh tới oracle (106,3 − 96,9) gần như toàn bộ đến từ ACCEPT.
- Từ đó suy ra chi phí trung bình của một ảnh "good" (oracle ACCEPT) là C_good ≈ 9,4 / 0,175 ≈ **54 s**. Đây là cận trên, vì một phần nhỏ gap thuộc về lựa chọn MANUAL.
- **"Low" mất ý nghĩa vận hành.** Mức này chỉ còn là nhãn hiển thị (EASY / "Ít"), không đổi route. Người gán thấy "Low" nhưng ảnh vẫn đi CORRECTION đầy đủ. Ngược lại, "High" vẫn có tác dụng qua τ_manual.
- **Nhãn UI mâu thuẫn.** Một ảnh có thể là EASY/Low nhưng vẫn kèm "Vì sao không giữ nguyên?". Batch dashboard gọi ACCEPT là "Kiểm tra nhanh" nhưng demo một ảnh gọi là "Giữ nguyên".
- **Risk–coverage là bằng chứng chính còn lại cho nhánh ACCEPT, nhưng không phải độ phủ thật của policy.** Bước này không áp luật π_max 0,10, ngưỡng effort, OOD hay Q. Nếu bật ACCEPT theo mask đầy đủ, độ phủ thật sẽ **thấp hơn** con số của báo cáo ở cùng α.
- Các phép đo độ nhạy theo λ (`false_acceptance_penalty_grid`) trong `sensitivity` thành vô nghĩa khi không có ảnh nào được ACCEPT.

### Gaps
- Chưa tách được regret theo hai phần (ACCEPT và CORRECTION/MANUAL) cho B5c, vì `policy_results.csv` không có trong checkout. Ước lượng 54 s/ảnh good là suy luận.

## 3. Nếu bật lại ACCEPT: các phương án, những chỗ phải sửa, và lợi ích chi phí dự kiến

### Takeaway
Với tỉ lệ bad đã báo cáo (2% ảnh thấp nhất có 23% bad, 5% thấp nhất có 32%), **không mức α nào ≤ 30% chứng nhận được độ phủ ≥ 2% theo kiểm định của repo**. Cận CP một phía 95% là 0,319 ở 2% và 0,381 ở 5%; với Bonferroni của SGR là 0,374 và 0,416.

Kể cả khi chấp nhận rủi ro thực nghiệm, mức lợi tối đa cũng chỉ khoảng 0,5–0,8 s/ảnh, tức khoảng 5–9% của gap 9,4 s. Lý do là với λ = 2, điểm hòa vốn nằm ở rủi ro khoảng 50%, mà độ phủ thì rất nhỏ.

Phương án (e), "quick review" tier, hợp với dữ liệu hơn, nhưng V5 cho thấy tier này cũng gần như không được dùng: 0,1% ảnh ở mục tiêu 5%. Mọi phương án đều phải chạy lại `tune-gate` → `calibrate` → `evaluate`. Không phương án nào cho phép chạy lại `final_test` nếu sau này `final_test` đã được chạy.

### Cited Findings
**Số liệu đầu vào**
- Trên calibration (B5 logistic): 2% ảnh p_bad thấp nhất có 23% bad, 5% thấp nhất có 32%. Trong 10% ảnh "an toàn" nhất, ảnh bad trung bình sót 3,0 vật. Khoảng một nửa số ảnh bad ở đây chỉ vượt ngưỡng effort một chút (E từ 0,2 đến 0,3). Nguồn: [KASDIE:389](reports/Báo%20cáo%20tiến%20độ%20-%20kasdie.md).
- Oracle ACCEPT là 5.263/29.861 ảnh theo `severe_or_effort` và 13.652 theo `severe`. Ảnh oracle cũ có 1.037 ảnh High với recall 0,33. Nguồn: [KASDIE §4.1:76-81](reports/Báo%20cáo%20tiến%20độ%20-%20kasdie.md).
- B8 ở CHEESE: 50/100/200 ảnh an toàn nhất có tỉ lệ bad 10%/15%/19% và cận CP 20%/22%/24%. B9: 12%/15%/21%, "cận Clopper-Pearson vẫn trên 22%". Nguồn: [CHEESE cheese.md:74-80, 166](reports/Báo%20cáo%20tiến%20độ%20-%20cheese.md).
- Phép tính của tôi (scipy `beta.ppf`, n = 3.926; SGR với khoảng 3.897 ứng viên, tức 12 phép thử và mức 0,99583):

| Nhóm | n | Số bad | CP 95% | CP SGR |
|---|---|---|---|---|
| 2% | 79 | 18 | 0,319 | 0,374 |
| 5% | 196 | 63 | 0,381 | 0,416 |

- Số ảnh tối thiểu không có bad nào để cận 95% ≤ giới hạn: giới hạn 0,05 cần 59 ảnh; 0,15 cần 19; 0,20 cần 14; 0,30 cần 9. Nguồn: tính từ [policy.py:158-168](src/alce/routing/policy.py).

**(a) Nới `false_acceptance_rate_limit` lên 0,15–0,30**
- Key cần đổi: `accept.false_acceptance_rate_limit` ([routing.yaml:19](configs/routing.yaml)). Key này được đọc ở `tune-gate` ([pipeline.py:1676](src/alce/pipeline.py)), `calibrate` ([pipeline.py:1790](src/alce/pipeline.py)) và `evaluate` (ràng buộc chất lượng của mọi baseline, [pipeline.py:1853](src/alce/pipeline.py)).
- Phải nới cả `tuning.bad_probability_maximum_grid` (hiện tối đa 0,1, [routing.yaml:46](configs/routing.yaml)) lên khoảng 0,2–0,4.
- `gate.bad_probability_band [0.005, 0.2]` chỉ có tác dụng khi bật fusion ([routing.yaml:38](configs/routing.yaml)).
- `tune-gate` không đòi số ảnh tối thiểu. Ở giới hạn 0,30, chỉ cần khoảng 9 ảnh ACCEPT sạch trên estimator_val là "đạt". Sau đó `calibrate` lại đòi ≥ 30 ([routing.yaml:21](configs/routing.yaml)), nên hai bước không nhất quán.
- Test liên quan: `test_accept_risk_check_switches_accept_off` dùng tham số tường minh nên vẫn qua. Test end-to-end khẳng định `accept_kept is False` với 8 ảnh vẫn đúng vì minimum là 30.
- Vấn đề với ràng buộc dự án: PROJECT_PLAN coi các ngưỡng này là "tham số thử nghiệm" và yêu cầu "chọn ngưỡng trên validation, khóa trước final test" ([PROJECT_PLAN.md:369](PROJECT_PLAN.md)). Đổi giới hạn là quyết định sản phẩm, đã được đưa vào mục 8.2 của KASDIE ([KASDIE:310-313](reports/Báo%20cáo%20tiến%20độ%20-%20kasdie.md)).
- (a) không đụng tới π_max.

**(b) Đổi định nghĩa bad về `severe` hoặc E > 0,5**
- Key cần đổi: `matching.yaml: bad_definition` ([configs/matching.yaml:16-22](configs/matching.yaml)), hoặc `build-targets --bad-definition` ([pipeline.py:393-414](src/alce/pipeline.py)). Giá trị hợp lệ kiểm ở [src/alce/matching/taxonomy.py:176-181](src/alce/matching/taxonomy.py); `image_is_bad` ở [src/alce/simulator/targets.py:36, 113-114](src/alce/simulator/targets.py).
- Hệ quả: phải **tạo lại targets** (cột `bad` và `oracle_route`, [targets.py:153](src/alce/simulator/targets.py)), train lại head p_bad và hiệu chuẩn lại, rồi chạy `tune-gate`, `calibrate`, `evaluate`.
- "E > 0,5" chưa có trong `BAD_DEFINITIONS` nên phải thêm code. Phương án này đã bị bác ("một ảnh mức Medium vẫn cần sửa tới gần nửa công vẽ lại"). Nguồn: [KASDIE:81](reports/Báo%20cáo%20tiến%20độ%20-%20kasdie.md).
- CLAUDE.md yêu cầu báo trưởng nhóm khi đổi định nghĩa bad ([KASDIE §8.1:309](reports/Báo%20cáo%20tiến%20độ%20-%20kasdie.md)).
- Theo KASDIE §4.5, cận 50 ảnh vẫn ở 12–34% với cả ba định nghĩa.
- Đổi định nghĩa cũng khiến oracle ACCEPT lại những ảnh High có recall 0,33.

**(c) ACCEPT kèm kiểm mẫu ngẫu nhiên (AQL) thay cho chứng nhận từng ảnh**
- Repo hiện không có code cho phương án này. Phải thêm:
  - một route hoặc trạng thái "ACCEPT + sampled audit" trong `formats.BUSINESS_STATUS` hoặc `TASK_ROUTES` ([formats.py:24-31](src/alce/annotation/formats.py));
  - bước chọn mẫu ngẫu nhiên cho từng lô;
  - cách tính chi phí kiểm mẫu trong `evaluated_route_cost`. Hàm này hiện ném `ValueError` khi gặp route lạ ([cost.py:124-126](src/alce/simulator/cost.py)).
  - Kiểm định ở `accept_risk_check` sẽ chuyển từ "cận trên P(bad | ACCEPT) trên calibration" sang "lô đạt AQL".
- Vấn đề với ràng buộc dự án: PROJECT_PLAN quy định "nếu không đủ mẫu để chứng minh rủi ro dưới giới hạn, tắt ACCEPT" ([PROJECT_PLAN.md:369](PROJECT_PLAN.md)). Kiểm mẫu theo lô thay đổi bảo đảm từ mức ảnh sang mức lô, nên cần ghi rõ.
- V5-QC đã đi theo hướng bảo đảm theo lô: "μ chọn trên cal-B sao cho cả lô ≤ 5% lỗi". Nguồn: [CHEESE `reports/Giải thích dự án V5 cho thuyết trình.md` §2](reports/Giải%20thích%20dự%20án%20V5%20cho%20thuyết%20trình.md).

**(d) Hiệu chuẩn theo nhóm**
- Đã có `groups_from_features` và `GroupConformalInterval` (sáng/tối × đông/thưa, `minimum_group_size 100`), nhưng mới dùng cho khoảng E. Nguồn: [src/alce/estimators/uncertainty.py:149-171, 249](src/alce/estimators/uncertainty.py); [configs/estimator.yaml:28-32](configs/estimator.yaml).
- Bước hiệu chuẩn p_bad (`probability_calibration: logistic`) hiện dùng chung một ánh xạ cho mọi nhóm ([src/alce/estimators/probability_calibration.py:1-8](src/alce/estimators/probability_calibration.py)).
- Để có ACCEPT theo nhóm (Mondrian) cần:
  - `accept_checks` theo key (nguồn × nhóm);
  - mở rộng `locked_routing_policy` và `accept_mask`, vì `source_allowed` hiện chỉ phân biệt base/fused;
  - chạy lại `calibrate`.
- Mỗi nhóm có ít ảnh hơn, nên cận CP rộng hơn. Nhóm tối/thưa trên calibration chỉ có 210 ảnh ([KASDIE §7.6:262-267](reports/Báo%20cáo%20tiến%20độ%20-%20kasdie.md)).

**(e) Tier "quick review" thay cho ACCEPT hoàn toàn**
- Cần route mới trong:
  - `data.schema.ROUTES` ([src/alce/data/schema.py:47-50](src/alce/data/schema.py)) và DECISIONS_SCHEMA;
  - `evaluated_route_cost`, cùng một tham số giây và xác suất phát hiện mới trong `cost_profiles.yaml` (giả định thiết kế);
  - oracle (`oracle_route`), `policy_outcome`;
  - `web.ROUTES` ([web.py:42](src/alce/service/web.py)), `schema.Literal`, nhãn dashboard, CVAT `TASK_ROUTES`;
  - các test: `test_simulator`, `test_annotation`, `test_service`, `test_evaluation`.
- Dashboard batch đã gọi ACCEPT là "Kiểm tra nhanh" ([app.py:59](dashboard/app.py)), và nhánh ACCEPT trong CVAT đã có task kèm pre-label ([formats.py:74](src/alce/annotation/formats.py)). Như vậy về mặt CVAT, ACCEPT hiện **đã** hành xử như một task duyệt, chỉ có giá mô phỏng là 0.
- V5 trên `origin/dev` có ba workflow Quick Review / Targeted / Manual. Kết quả: J 131,5 so với luôn Quick Review 135,6 s mô phỏng; recall mức Low khoảng 9%. Nhóm quyết định giữ kiến trúc ba nhánh đã được mentor duyệt. Nguồn: [KASDIE:388](reports/Báo%20cáo%20tiến%20độ%20-%20kasdie.md).
- V5-QC (bản nộp, final_test 10.000 ảnh) ở mục tiêu 5%: 169,8 s và 4,53% lỗi, so với kiểm cố định 183,2 s. Phân bổ: Chỉnh sửa 90,8%, Gán từ đầu 9,2%, **Duyệt nhanh 0,1%**. final_test đã bị dùng lại hai lần (P5 rồi V5-QC). Nguồn: [CHEESE `Giải thích dự án V5…` §3, §5](reports/Giải%20thích%20dự%20án%20V5%20cho%20thuyết%20trình.md).
- Ở V5, phần critical phía dự đoán "bị gán cứng bằng 0". Một luật cấm phương án nhẹ khi `p_critical_miss > 0,10` "gần như không bao giờ kích hoạt". Nguồn: [CHEESE `Ghép thành phần vào V5 QC.md`:32-36](reports/Ghép%20thành%20phần%20vào%20V5%20QC.md).

**Ràng buộc chung của CLAUDE.md và PROJECT_PLAN**
- Luật π_max: `p_critical_miss ≤ 0,10` là ngưỡng cố định, "không đưa vào lưới tune". Nguồn: [CLAUDE.md:83](CLAUDE.md); [PROJECT_PLAN.md:369, 817](PROJECT_PLAN.md).
- Thứ tự split: tune trên estimator_val, CQR và cận ACCEPT trên calibration, `final_test` chạy một lần. Nguồn: [CLAUDE.md:74](CLAUDE.md).
- `effort_maximum` và τ_manual là luật khai báo, không tune. Nguồn: [CLAUDE.md:94](CLAUDE.md).
- `final_test` chưa được chạy trên nhánh này. Nguồn: [KASDIE §1:16](reports/Báo%20cáo%20tiến%20độ%20-%20kasdie.md).

### Inferences
**Ước lượng chi phí cho (a) và (b)**
- Một ảnh được ACCEPT (thay vì CORRECTION) lợi được C khi tốt và lỗ (λ − 1)·C khi xấu. Với λ = 2: lợi trên mỗi ảnh ACCEPT ≈ C_good·(1 − r) − C_bad·r, hòa vốn ở r ≈ 0,5.
- Giả sử C_good ≈ 54 s (suy ra ở mục 2) và C_bad ≈ 55 s (giả định; ảnh p_bad thấp thường thưa vật):
  - Độ phủ 2%, r = 0,23: khoảng 29 s mỗi ảnh ACCEPT, tức **≈ 0,6 s/ảnh** trên toàn tập.
  - Độ phủ 5%, r = 0,32: khoảng 19 s mỗi ảnh ACCEPT, tức **≈ 0,9 s/ảnh**.
  - Chi phí policy giảm từ khoảng 106,3 xuống khoảng 105,4–105,7 s, tức đóng được 6–10% của gap 9,4 s.
- **Độ phủ ở α = 15/20/30% theo kiểm định của repo:**
  - SGR (Bonferroni 12 phép thử) không qua được 30% ở độ phủ 2% (cận 0,374).
  - Kiểm CP 95% không Bonferroni (kiểu `calibrate`) cũng không qua 30% ở độ phủ 2% (0,319).
  - Chỉ những nhóm khoảng 50 ảnh trở xuống, như B8 với 10% bad và cận 20%, mới qua được α = 0,20–0,30. Đó là độ phủ khoảng 1,3% (50/3.926), cho lợi khoảng 0,4 s/ảnh.
  - Ở α = 0,15: không qua với mọi số đã báo, vì các cận đều ≥ 0,20 với B5/B8/B9 và 12–34% theo KASDIE.
  - Kết luận: **độ phủ có thể chứng nhận ở 15/20/30% xấp xỉ 0% / ≤ 1,3% / ≤ 1,3–2%**. Số thật cần đọc từ `risk_coverage_levels.csv`. Thêm π_max và ngưỡng effort thì độ phủ còn nhỏ hơn.
- Nếu đổi về `severe` (b), base rate giảm từ 82,5% xuống khoảng 54% (1 − 13.652/29.861) và oracle ACCEPT tăng lên khoảng 46%. Trần lợi ích vì vậy lớn hơn nhiều, nhưng theo KASDIE §4.5 cận của 50 ảnh thấp nhất vẫn chưa về dưới 12%. Đánh đổi là chấp nhận ACCEPT các ảnh High có recall 0,33.

**Tác động lên ràng buộc**
- (a) và (b) giữ được π_max, khóa policy và quy tắc final_test chạy một lần, miễn là đổi config trước khi chạy `final_test`.
- (c) và (e) đổi mô hình chi phí, tức thêm giả định thiết kế mới, và đổi hợp đồng API/CVAT.
- (d) không đụng ràng buộc nhưng làm số mẫu giảm.
- Sau mọi thay đổi phải chạy lại `tune-gate`, `calibrate`, `evaluate`, và `sensitivity` nếu cần. Riêng (b) phải chạy thêm `build-targets` và `train-estimator`.

**Lỗi và chỗ dễ vỡ tìm thấy trong code**
1. **`meets_quality_constraint` không kiểm số ảnh tối thiểu và trả True khi không ACCEPT ảnh nào** ([policy_replay.py:59-66](src/alce/evaluation/policy_replay.py)). Hệ quả là `tune-gate` có thể khóa các ngưỡng ACCEPT "vô nghĩa". Khi nới giới hạn, bước này còn có thể chọn policy chỉ ACCEPT khoảng 9 ảnh, trong khi `calibrate` đòi ≥ 30. Nên dùng chung `accept_risk_check` (có `minimum_accepted`) ở cả hai nơi.
2. **Lưới `bad_probability_maximum_grid` tối đa 0,1 thấp hơn miền p_bad hiệu chuẩn** (suy luận, mục 1). Nới α mà không mở lưới thì không có tác dụng gì.
3. **`calibrate` chỉ cho đạt hoặc không đạt một policy đã khóa, không chọn lại ngưỡng.** Ngưỡng SGR tính trong `write_risk_coverage` chỉ để báo cáo, không đưa vào policy ([routing.yaml:22-24](configs/routing.yaml)). Nếu muốn ACCEPT theo SGR, cần một đường code nạp ngưỡng SGR vào `locked_policy.json`.
4. **Risk–coverage dùng `p_bad` trần, không qua `accept_mask`** ([pipeline.py:2055-2071](src/alce/pipeline.py)). Vì vậy độ phủ báo cáo ở mỗi α lạc quan hơn độ phủ thật của policy.
5. **Tìm nhị phân của SGR giả định cận CP đơn điệu theo ngưỡng** ([risk_coverage.py:102-112](src/alce/evaluation/risk_coverage.py)). Rủi ro tích lũy không bắt buộc đơn điệu, nên có thể bỏ sót ngưỡng hợp lệ hoặc dừng ở cục bộ.
6. **`decision_override` (biến thể D-LLM):**
   - `calibrate` bỏ qua split không có override, nên `predictions_final_test.parquet` của D-LLM không được làm mới (có thể cũ hoặc không có).
   - `with_decision_override` merge kiểu inner, nên chỉ giữ các ảnh có điểm.
   - `calibrate` ghi đè `estimator.pkl` đã chép sang thư mục D-LLM.
   - Nguồn: [pipeline.py:1387-1391, 1769-1781](src/alce/pipeline.py); [build-openjev-decision-variant:1435-1449](src/alce/pipeline.py).
   - Override thay cả `p_bad`, `p_critical_miss` và `effort` ([src/alce/evaluation/openjev_decision.py:410-416](src/alce/evaluation/openjev_decision.py)), nên cận ACCEPT của D-LLM được đo trên các cột đã thay.
7. **Ngưỡng effort hard-code trong demo:** `demo_page.py` dùng 0,26/0,41 và p_bad 0,01 ([demo_page.py:32-35](dashboard/demo_page.py)), trong khi config ghi 0,02 và lưới tune có thể khóa 0,01–0,1. Khi tune lại ngưỡng effort, trang demo sẽ lệch với `locked_policy.json`. `web.py` cache ngưỡng khóa bằng `lru_cache` ([web.py:113](src/alce/service/web.py)), nên cũng cần khởi động lại.
8. **Lời giải thích sai trong demo:** "Vì sao không giữ nguyên?" không bao giờ nêu lý do thật là "ACCEPT bị tắt sau calibrate (`accept_kept=false`)". Một ảnh qua đủ ba ngưỡng sẽ nhận câu chung chung ([demo_page.py:762-764](dashboard/demo_page.py)).
9. **Ngữ nghĩa ACCEPT trong CVAT không nhất quán:** ACCEPT vẫn tạo task kèm pre-label ([formats.py:74](src/alce/annotation/formats.py)) và batch UI gọi là "Kiểm tra nhanh", nhưng chi phí mô phỏng là 0 và demo một ảnh không gửi. Khi bật lại ACCEPT cần chọn một nghĩa duy nhất.
10. **B1b trùng variant khóa khi ACCEPT tắt** ([pipeline.py:1912-1916](src/alce/pipeline.py)). Đây không phải lỗi, nhưng bảng kết quả sẽ có hai dòng giống nhau.

### Gaps
- Không có `risk_coverage_levels.csv` hay `locked_policy.json` thật. Độ phủ ở 15/20/30% ở trên là cận suy từ tỉ lệ đã báo, không phải số đo.
- C_bad của nhóm ảnh p_bad thấp chưa được báo cáo. Ước lượng lợi 0,4–0,9 s/ảnh phụ thuộc giả định C ≈ 54–55 s.
- Tài liệu gốc của V5 (`origin/dev`: `docs/V5_REVIEW_FINDINGS.md`, P5_RESULTS) không có trong checkout. Các số J 131,5 / 135,6 và recall Low khoảng 9% chỉ thấy qua [KASDIE:388](reports/Báo%20cáo%20tiến%20độ%20-%20kasdie.md). Số 0,1% Duyệt nhanh thấy qua tài liệu CHEESE. Chưa kiểm được định nghĩa J (W + λR, λ = 2 theo P5) và tập dữ liệu dùng cho 131,5 so với 135,6.
- Chưa chạy `pytest` (tùy chọn). Danh sách test liên quan lấy từ grep.
