# CLAUDE.md — ALCE (Auto-Label Correction Estimator)

Với mỗi ảnh BDD100K: YOLO26s (fine-tune trên BDD) sinh pre-label → DINOv3 (đóng băng) cho đặc trưng ảnh → LightGBM đoán chất lượng Q, xác suất có lỗi p_bad và số thao tác ADD/DELETE/RESIZE/RELABEL → bộ mô phỏng chi phí tính C_sửa, C_vẽ-mới → gate quyết định có gọi **Jev** (TypeSafe AI) không → fusion cập nhật ước lượng → policy chọn **ACCEPT / CORRECTION / MANUAL** → CVAT adapter tạo task. **Không dùng người thật**: mọi thời gian là giây mô phỏng từ GT, không phải thời gian đo.

Nguồn sự thật: `PROJECT_PLAN.md` (plan v2.0, 07/12/2026: taxonomy mục 4, kiến trúc mục 5–6, quy trình mục 7, baseline/metric mục 8, CVAT mục 9, cấu trúc mục 10). Tiến độ: `docs/ROADMAP.md`. Code của plan cũ (Student, VLM teacher, pilot đo thời gian) đã xóa; xem lại bằng tag git `plan-v1-final`.

## Cấu trúc
```
configs/        dataset, detector, dinov3, matching, cost_profiles, estimator, routing, jev, cvat, paths
src/alce/
  data/         đọc nhãn BDD, prepare (manifest + GT sạch), splits (nhóm theo session + hash), schema
  detectors/    train (xuất dataset YOLO, fine-tune, đánh giá), infer (pre-label -> parquet theo phần)
  matching/     iou, hungarian (gán có dummy), taxonomy (ADD/DELETE/RESIZE/RELABEL/KEEP, điểm Q)
  simulator/    cost (C_c, C_m, oracle 3 nhánh, chi phí rework), targets
  features/     handcrafted, dinov3 (global), dense_pooling, extract (theo phần, chạy tiếp được)
  estimators/   base (LightGBM, PCA trong fold, OOD), estimator (direct / operation, OOF), counts,
                uncertainty (CQR), probability_calibration (isotonic / logistic), fusion
  judges/       jev_adapter (HTTP, retry, fallback), questions, overlay, cache;
                openjev_claims / openjev_scorer / openjev_features (judge NLI mở, pilot)
  routing/      policy (3 nhánh + cận Clopper-Pearson), gate, budget, decide
  annotation/   cvat_adapter, formats
  evaluation/   metrics, policy_replay (B0–B11), bootstrap, sensitivity
  service/      inference (một ảnh qua pipeline đã khóa), api (FastAPI: /health /predict /metrics)
  pipeline.py   lệnh `alce` = `python -m alce.pipeline`
dashboard/app.py  Streamlit; trang "Live demo" gọi API (ALCE_API_URL)
frontend/       React/Vite demo 3 nhánh (Phân tích ảnh, Kết quả, Cách hoạt động; `?redact=1` che ảnh BDD),
                gọi `alce serve --legacy --web`; số liệu nghiên cứu ở frontend/src/data/*.json
kaggle/         detector_finetune.ipynb, predict_and_features.ipynb, build_targets.ipynb, train_estimator.ipynb (retake, CPU;
                second_opinion.ipynb (GPU);
                openjev_pilot.ipynb (GPU);
                hướng dẫn README_*.md) (notebook mỏng gọi `alce ...`)
tests/          pytest; tests/fixtures/bdd/ = 20 ảnh mẫu; test_pipeline_end_to_end chạy cả pipeline
```

## Lệnh (thứ tự mục 10.3)
```
pip install -e ".[dev]"             # thêm .[vision] (YOLO/DINOv3), .[cvat], .[dashboard] khi cần
ruff format . ; ruff check .
pytest -m "not slow"
alce prepare                        # manifest + GT + chia tập (cần nhãn train + val)
alce export-yolo-dataset ; alce train-detector --time-limit-hours 11 [--resume-from last.pt]
alce evaluate-detector              # khóa ngưỡng pre-label trong configs/detector.yaml
alce predict-detector --shard 1/2   # -> data/predictions/<split>/
alce build-targets                  # -> data/targets/targets.parquet
alce build-controlled-sets --split estimator_val   # retake: ảnh tốt/tệ + pre-label làm hỏng dần
alce retake-report --variant B5_operation          # retake: AUROC tốt/tệ, độ đông, mức effort dự đoán, giá của τ_manual
alce extract-features --shard 1/2   # --no-with-dinov3 để chỉ chạy đặc trưng thủ công
alce predict-second-opinion --shard 1/2 ; alce extract-second-opinion-features   # B8: YOLO 1280 px (GPU)
alce predict-second-opinion --kind flip ; alce extract-second-opinion-features --kind flip   # B9: TTA lật ảnh (GPU)
alce compare-variants --candidate B8_second_opinion   # so cặp với B5 trên OOF, bootstrap theo nhóm
alce train-estimator                # B4–B7, OOF 5 fold, dự đoán đóng băng cho val/cal/test
alce extract-context-features --splits estimator_train,estimator_val,calibration   # nhóm prelabel_context (B5c)
alce collect-jev --limit 100 ; alce train-fusion    # cần TYPESAFE_API_KEY
alce collect-jev --no-send-image ; alce train-fusion --no-send-image   # ablation Jev
alce collect-openjev --split estimator_val --device cuda   # pilot openjev (GPU, Kaggle)
alce collect-openjev --claims missing --limit 100000 [--groups vehicle] [--reverse] --time-limit-hours 11
alce import-openjev-judgments R --split S --claims missing   # điểm ảnh -> openjev_decision__p_*
alce openjev-pilot-report [--claims missing]   # local: openjev có tín hiệu ngoài model gốc không
alce train-openjev-decision --run-name R [--resume] ; alce predict-openjev-decision --run-name R
alce openjev-decision-stacking R ; alce build-openjev-decision-variant R --feature-set base_plus_openjev
alce tune-gate ; alce calibrate ; alce evaluate ; alce sensitivity
alce decide                         # + data/decisions/review_queue_<split>.csv (cảnh báo sót người trước, rồi theo p_bad)
alce slice-report --split calibration [--source targets]   # nhóm ảnh detector hay sai
alce workload --split S             # giờ công dự đoán của lô + khoảng từ phần dư calibration
alce pilot-plan --split calibration --images 120 ; alce fit-pilot-seconds   # pilot đo giờ (docs/PILOT_PROTOCOL.md)
alce export-cvat --batch-id demo --limit 50
alce cvat-round-trip ; alce cvat-status --batch-id demo ; alce cvat-export --batch-id demo
alce serve --three-route --device cuda   # API 3 nhánh (B5c), cần .[api]; rồi: streamlit run dashboard/app.py
```

## Quy tắc code
- **Python 3.11** tương thích (Kaggle); CI chạy 3.11 và 3.13. Ruff dòng tối đa 100 ký tự.
- **Đặt tên đầy đủ, nói rõ làm gì** cho file, hàm, biến, lệnh CLI, khóa config. Không viết tắt (`cfg`, `gt`, `img`, `pred`, `n_`…). Được giữ: thuật ngữ chuẩn (TP/FP/FN, IoU, BDD, YOLO, CVAT, CQR, OOF, OOD, PCA, API) và tên cột schema mục 7.2 (`n_add`, `proxy_corr`, `oracle_route`, `p_bad`…).
- Code, comment, docstring, commit message bằng **tiếng Anh**.
- Đường dẫn chỉ qua `alce.configuration.resolve_path(...)` + `configs/paths.yaml` (`ALCE_ENV` = local | kaggle | server; `ALCE_PATH_<KHÓA>` ghi đè). Tham số đặt trong `configs/*.yaml`. Đường dẫn ảnh trong manifest là của nơi chạy `prepare`; đọc manifest qua `load_manifest()` (pipeline) để tự đổi sang thư mục `bdd_images_*` của môi trường hiện tại.
- Mỗi lệnh `alce` ghi thời gian chạy vào `experiments/compute_log.jsonl`; `evaluate` gom thành mục `compute` trong `report.json`.
- `evaluate` ghi đường risk–coverage (`risk_coverage_curves.csv`, AURC trong `report.json`) và độ phủ ở từng mức rủi ro `accept.risk_coverage_levels` (`risk_coverage_levels.csv`; ngưỡng chọn trên `calibration` bằng SGR).
- Gói nặng (torch, ultralytics, transformers, cvat-sdk, streamlit) import trong hàm hoặc nằm trong extra.
- API và `extract-features` dùng chung `build_feature_frame` + `YoloDetector`: đổi cách tính đặc trưng ở đó, đừng viết bản riêng cho API (`tests/test_service.py` đối chiếu hai đường).
- Job dài phải chạy tiếp được: ghi theo phần (part file, ghi nguyên tử), `--shard i/N`, `--resume-from`, `--time-limit-hours`.

## Quy tắc chống rò rỉ (plan mục 3.1, 7)
- GT chỉ dùng để tạo target và chấm offline; đặc trưng, gate, policy, `decide` không đọc GT.
- Detector chỉ thấy `detector_train`/`detector_val`. Estimator fit trên `estimator_train`; chọn tham số/gate trên `estimator_val`; CQR + cận ACCEPT trên `calibration`; `final_test` (= official val) chạy một lần theo protocol đã khóa.
- PCA, chuẩn hóa, tham chiếu OOD fit trong từng lần fit (trong fold). Fusion dùng dự đoán OOF.
- Jev: không gửi GT, target, oracle, tên file chứa nhãn; không tự bịa output; khóa model `jev-1.14.0`.
- openjev (`configs/openjev.yaml`, checkpoint `qwen3.5-4b-nli-v2`, bản duy nhất đọc ảnh): cùng luật như Jev, chỉ nhận ảnh + pre-label; ảnh chọn ngẫu nhiên không đọc target; không chạy trên `final_test`. Chấm theo khung trên ảnh cắt (vật nhỏ mờ ở 320 px). Chưa vào fusion: chỉ khi `openjev-pilot-report` cho thấy tương quan với phần dư E của B5.
- Sau lần `prepare` đầu: dán sha256 chia tập vào `configs/dataset.yaml` (`expected_split_sha256`). Đổi chia tập, ngưỡng matching, bảng chi phí gốc hay ngưỡng pre-label = phải tạo lại target và báo trưởng nhóm.

- Plan v2.1 (mục 13.3), các điểm phải giữ trong code:
  - `bad` (dùng cho oracle, p_bad và false acceptance) theo `bad_definition: severe_or_critical` (13/12/2026, thay `severe_or_effort`): lỗi nghiêm trọng (object ≥ 32×32 px, hoặc pedestrian/rider ≥ 16×16 px; RESIZE thô khi IoU < 0,5) **hoặc** `critical_miss`. Phân cấp lỗi kiểu critical/major/minor (AQL ISO 2859, TIDE, COCO 32×32): lỗi nhỏ (vật nhỏ, nhầm car/truck) không làm ảnh thành bad dù effort cao; effort vẫn là target riêng. `severe_or_effort`, `bad_severe`, `bad_any` giữ để so sánh. Targets schema 3.3.
  - ACCEPT = **duyệt nhanh** (người liếc ảnh rồi xác nhận hoặc chuyển sang sửa), không còn là "không ai nhìn". Chi phí C_a = `quick_review.image_seconds` + `box_seconds` × N_pred (`cost_profiles.yaml`, giả định chờ pilot), lưu ở `proxy_accept`. Ảnh bad bị ACCEPT: C_a + min(C_c, C_m) × (catch_rate + (1 − catch_rate) × λ), λ = `false_acceptance_penalty_factor` = 2 (đừng để 1). Oracle ACCEPT khi không bad và C_a ≤ min(C_c, C_m). Bảo đảm ACCEPT mặc định `guarantee: batch_escape` (14/12/2026): cận trên Clopper-Pearson của tỉ lệ ảnh **trong cả lô** còn lỗi bad mà người duyệt không bắt được, P(ACCEPT và bad) × (1 − catch_rate), ≤ `batch_escape_limit` (2%); `tune-gate`, `calibrate`, `evaluate`, B2/B2b dùng chung `accept_guarantee_options`. `per_image` (cận P(bad | ACCEPT) ≤ 10%) giữ làm tùy chọn: trên BDD không ngưỡng nào qua. CVAT ghi trạng thái `pending_quick_review`. Targets cũ (proxy_accept = 0) vẫn chạy như ACCEPT không duyệt.
  - Policy luôn chặn ACCEPT khi `p_critical_miss` > 0,10 hoặc khi không có ước lượng này. Ngưỡng này không đưa vào lưới tune.
  - `critical_miss`: pedestrian/rider quan trọng không được đóng khung là người (sót, bị gán lớp khác, hoặc IoU < 0,5).
- Retake (effort mới, `src/alce/simulator/effort.py`):
  - `keep_iou` = 0,7. Nhầm trong nhóm `similar_class_groups` (car/truck/bus, bicycle/motorcycle) là RELABEL nhẹ, không tính vào `bad`; vật không phải người bị che/cắt là lỗi nhẹ.
  - E = min(1, (W_err + R) / S): tử số không có phần quét ảnh và kiểm từng khung, nên pre-label đúng hết cho E = 0, rỗng cho E = 1. Hằng số lấy từ profile `literature_v2`; trọng số mức nghiêm trọng và ngưỡng là giả định thiết kế (ghi trong yaml).
  - Mức: Low ≤ 0,2 < Medium ≤ 0,5 < High; `critical_miss` tối thiểu Medium. Schema targets 3.1 thêm `weighted_relabel`; 3.2 thêm `bad_severe`.
  - Đổi lớp 3,1 s là giả định (dẫn chứng 2–5,2 s, ghi trong `cost_profiles.yaml`); ảnh sai lớp toàn bộ ra Medium là cố ý. Quét lại cả ảnh (R) khi sót > 50% vật hoặc > 50% vật sai lớp khác nhóm trên ảnh từ 3 vật (`recheck_relabel_fraction`, `recheck_relabel_minimum_objects`; nhầm car/truck không tính). `sensitivity` quét `relabel_seconds_grid` (`relabel_effort_<variant>.csv`).
  - LightGBM học thêm `effort` (cross-entropy) và `effort_level` (multiclass, cân lớp `effort_level_class_weight: balanced`); dự đoán có `effort`, `p_effort_low/medium/high`, `effort_level` (argmax) và `effort_level_from_effort` (cắt E dự đoán theo ngưỡng); `train-estimator` dừng nếu targets thiếu effort.
  - Mức effort dự đoán dùng ngưỡng riêng trên thang E dự đoán (`effort_level_cuts`, chọn theo QWK trên `estimator_val` trong `tune-gate`, lưu ở `locked_policy.json`; lưới `tuning.effort_*_cut_grid`): hồi quy kéo E về trung bình nên ngưỡng định nghĩa 0,2/0,5 đẩy gần hết ảnh vào Medium. ACCEPT cần mức dự đoán Low (`effort_accept_maximum` = ngưỡng Low đã khóa). Ngưỡng định nghĩa của target không đổi.
  - Biến thể đề xuất: B5c (`proposed_variant`, từ 14/12/2026; trước đó B5); B6/B7 chỉ là dòng ablation (không hơn B5, chậm hơn khoảng 4 lần, cần GPU).
  - Kiểm độ đông: `build-controlled-sets --source ground_truth` (pre-label hoàn hảo rồi làm hỏng cùng tỉ lệ): E phẳng theo số vật; tương quan E–số vật trên ảnh YOLO "tốt" phản ánh lỗi thật nhiều hơn ở ảnh đông.
  - Estimator có head `effort` (cross-entropy trên E) khi target có cột `effort`; mức dự đoán dùng `predicted_effort_level` (p_critical_miss > 0,10 hoặc thiếu → tối thiểu Medium). Policy: MANUAL khi E ≥ `manual_effort_minimum` (τ_manual 0,7); ACCEPT (duyệt nhanh) cần E dự đoán ≤ `accept.effort_maximum` (0,2). Bỏ luật này tiết kiệm thêm 1,9 s/ảnh nhưng để lại nhiều lỗi nhẹ hơn (7,7% so với 5,7% thao tác sửa của lô, calibration 14/12/2026), vì giới hạn lô 2% chỉ tính lỗi nặng / sót người. Hai ngưỡng này cố định, không vào lưới tune (tune theo chi phí sẽ luôn tắt τ_manual); mặc định vô cực nên policy khóa trước đó không đổi. Web: `level`/`difficulty`/`effort` lấy từ E khi có, mật độ chỉ là dự phòng (`level_source`).
  - Ý kiến thứ hai (B8): cùng `best.pt` chạy 1280 px (`detector.yaml: second_opinion`), khung không trùng pre-label (IoU < 0,3) thành nhóm đặc trưng `second_opinion` (`features/second_opinion.py`, dùng chung trong `build_feature_frame`); `load_split_features` tự ghép `data/features_second_opinion/` nếu có. Giữ B8 chỉ khi `compare-variants` (OOF `estimator_train`, bootstrap theo nhóm) cho ít nhất một chỉ số chính tốt hơn có ý nghĩa và không chỉ số chính nào kém đi. API (`--three-route`) tự chạy thêm hai lần YOLO (1280 px, ảnh lật) khi estimator khóa đọc nhóm `second_opinion`/`flip_opinion` (B13): khoảng 3 lần thời gian detector mỗi ảnh; `tests/test_service_opinions.py` đối chiếu với đường offline. TTA lật ảnh (B9 = B8 + `flip_opinion`, `detector.yaml: flip_opinion`): cùng `best.pt` trên ảnh lật ngang 640 px, khung lật lại trước khi so; so B9 với B8 (không phải B5).
  - Duyệt nhanh + giới hạn lô 2% (lấy từ nhánh sandbox `claude/upbeat-knuth-sa42q1`, chạy lại trên máy 14/12/2026, calibration, `bad_definition: severe_or_critical`): B5c tiết kiệm 3,9% [3,3; 4,6] so với luôn sửa khi giữ luật E Low (5,7% khi bỏ); ảnh lọt lỗi nặng trong lô 1,4%, cận trên 1,7%. B12/B13 ước lượng tốt hơn B5c (OOF: AUROC critical 0,898 → 0,912, bad 0,816 → 0,826) nhưng chi phí không khác B5c (B13 − B5c +0,16 s/ảnh [−0,38; +0,71]) và cần thêm hai lần YOLO; con số 6,9% của nhánh sandbox không tái lập được (ngưỡng chọn trên estimator_val ra 0,20 thay vì 0,225). Giữ B5c đề xuất, B12/B13 là dòng ablation.
  - Judge VLM `main2b_full` trên B5c mới + duyệt nhanh (14/12/2026, calibration, ghép như D-LLM): chi phí −0,14 s/ảnh [−0,40; +0,12], ảnh sót người được duyệt nhanh 15 → 13 (khoảng chứa 0), AUROC critical 0,897 → 0,905. Vẫn là module nghiên cứu, chưa vào policy / API. Gói model `alce-model-package-B5c_context-quick-review.zip` (models/v10_quick_review + adapter judge); nối vào web khác: `docs/INTEGRATION.md`.
  - `build-controlled-sets` chỉ để đánh giá offline (GT chọn ảnh và chấm); mức hỏng lồng nhau theo từng ảnh.
  - `p_bad`/`p_critical_miss` hiệu chuẩn bằng logistic (`probability_calibration`, 13/12/2026): isotonic gom p_bad thành khoảng 55 bậc, các ảnh trùng điểm làm giảm chất lượng xếp hạng (AURC 0,655 so với 0,643).
  - D-LLM (openjev 0.8B LoRA trên state card chữ): không thêm gì so với B5 khi so với đối chứng `--feature-set base` (13/12/2026); card dựng từ chính đặc trưng của B5.
  - B5c (`B5c_context`, 13/12/2026): B5 + nhóm `prelabel_context` (chỉ từ detection đã lưu: pre-label conf ≥ 0,25 và ứng viên 0,05–0,25; dùng chung `build_feature_frame`). Trên calibration: AUROC critical 0,861 → 0,896, AUPRC 0,725 → 0,783, AUROC bad 0,829 → 0,837 (bootstrap ghép cặp, khoảng không chứa 0). Là `proposed_variant` từ 14/12/2026 (người dùng duyệt); B5 là dòng ablation không có `prelabel_context`.
  - D-LLM card v3 (danh sách khung kém chắc + ứng viên sót, tùy chọn kèm dự đoán OOF của base): không thêm gì so với B5c (gain ≈ 0 hoặc âm nhẹ). Chấm card v3 cần `--batch-size 8` (lô 32 tràn bộ nhớ MPS).
  - Trang demo `dashboard/demo_page.py` (Phân tích ảnh + CVAT, và các trang Số liệu) đọc `data/demo/*.json` (không commit; thiếu thì hiện "Chưa có số liệu"). Gửi CVAT dùng lại `send_batch_to_cvat` (lô một ảnh, không gửi GT).
  - openjev 4B đọc ảnh (zero-shot, 3 claim overlay, toàn bộ estimator_val + calibration, 13/12/2026): tương quan với phần sai của B5 chỉ 0,03–0,05; end-to-end so với đối chứng ≈ 0. Không đưa vào fusion. Mac M5 (MPS) chấm khoảng 0,25 s/cặp, nhanh hơn T4 Kaggle khoảng 10 lần (T4 không có bf16); ảnh lấy về bằng notebook CPU xuất tar, chạy với `ALCE_PATH_BDD_IMAGES_TRAIN`.
  - Model chia sẻ ngoài Git bằng gói zip: `alce export-model-package` / `alce check-model-package` (`docs/MODEL_PACKAGE.md`, SHA-256 trong `models/model_package.json`). Ảnh mẫu web: `configs/demo_samples.yaml` (tìm trong `bdd_images_*`).
  - Mọi nơi dùng policy đã khóa (`decide`, `evaluate`, `sensitivity`, API) phải đi qua `locked_routing_policy(locked)`, không gọi `RoutingPolicy(**locked["policy"])`: ACCEPT chỉ bật cho nguồn ước lượng (`base` / `fused`) có `accept_checks` do `calibrate` ghi.
  - Ràng buộc chất lượng của `tune-gate`, baseline B2/B2b và bảng `evaluate` (`meets_quality_constraint`) dùng cùng luật với `calibrate`: không ACCEPT ảnh nào thì đạt; có ACCEPT thì cần ≥ `minimum_accepted_for_bound` ảnh và cận Clopper-Pearson ≤ giới hạn (14/12/2026). Lưới `bad_probability_maximum_grid` mở tới 0,4 vì p_bad thấp nhất có thể trên 0,1. Risk–coverage có thêm dòng `<variant>__accept_rules`: chỉ xét ảnh qua mọi luật ACCEPT khác của policy khóa (π_max, OOD, Q, số thao tác, mức effort). Trang demo đọc ngưỡng và kết quả `accept_checks` từ `locked_policy.json`, không hard-code.

## Test
- Viết test cùng code. Test cần dữ liệu thật/trọng số: `@pytest.mark.slow` và tự `skip` khi thiếu. CI chỉ cài `.[dev]` (không torch).
- Jev và CVAT test bằng transport/đối tượng giả: không bao giờ gọi API thật trong test.

## Git
- Trước mỗi commit: `ruff format .`, `ruff check .`, `pytest -m "not slow"` — **chỉ commit khi tất cả qua**.
- Commit thẳng vào `dev` (`git pull --rebase` trước khi push). `main` chỉ nhận `dev` qua PR ở mốc V1/V2/V3.
- Commit message: `W3: <mô tả>` (tuần trong roadmap mục 11.1) hoặc `docs:`/`fix:`.
- Không commit dữ liệu BDD, trọng số, cache, `data/`, `models/`, `experiments/`, `outputs/`, `.claude/`, `.env`. Ngoại lệ: `tests/fixtures/bdd/`.

## Lưu ý kỹ thuật đã gặp
- YOLO26: dùng API công khai (`model.predict`, `boxes.xyxy/conf/cls`); end-to-end, không NMS. Không giả định có logits.
- DINOv3 ViT-S/16: `last_hidden_state = [CLS, 4 register, patch]`; resize thẳng 640x352 → lưới 22 x 40. LayerNorm/attention giữ fp32.
- Jev API: `POST https://api.typesafe.ai/v1/systemone`, header `Authorization: Bearer`, ảnh cần header `TypeSafe-Danger-Zone-Images: true`, ảnh 280–1568 px mỗi cạnh; retry chỉ 429/529.
- Windows: script Python dài ghi ra file rồi chạy; đặt `PYTHONIOENCODING=utf-8` khi in tiếng Việt. Cache Hugging Face ở `E:\huggingface` (`HF_HOME`).
- Notebook trong `kaggle/` đang mở trong VS Code có thể bị lưu đè bằng bản cũ: kiểm `git diff` trước khi commit.
- Kaggle: repo private → clone bằng secret `GITHUB_TOKEN` (xóa khỏi git config ngay sau clone); DINOv3 cần `HF_TOKEN`; dataset đặc trưng để Private.

## Làm việc với người dùng
- Trả lời bằng tiếng Việt, giải thích bằng lời thường.
- Báo rõ khi cần người dùng làm: tải dữ liệu, chạy notebook Kaggle, tạo token/secret (không bao giờ dán token vào chat), dựng CVAT, mở PR.
- Kaggle: mỗi người chỉ dùng tài khoản của mình.
  - Hệ thống chấm rủi ro từng ảnh (14/12/2026): `evaluate` ghi `review_priority.csv` (recall ảnh bad / critical / effort High khi kiểm trước k% rủi ro nhất, so với ngẫu nhiên và B2b, bootstrap ghép cặp theo nhóm); `slice-report` (nguồn `predictions` không đọc GT, `targets` chỉ offline và không chạy trên final_test); `workload` lấy phần dư trên `calibration`, không bao giờ trên final_test, và tự kiểm độ phủ trên các lô giữ lại. Pilot: `pilot-plan` không dùng final_test; số đo chỉ vào `cost_profiles.yaml` khi trưởng nhóm duyệt.
