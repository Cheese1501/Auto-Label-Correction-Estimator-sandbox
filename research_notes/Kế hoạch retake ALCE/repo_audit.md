# ALCE repo audit for the retake direction (branch `dev`, HEAD 9b6d79c)

Scope: what in the current ALCE code/data can be reused vs. must be redone for the mentor-approved retake
(normalized 0–1 effort, severity-weighted errors, keep-IoU 0.85 → ~0.7, Low/Medium/High, full-image re-check
cost, retrained LightGBM, self-fine-tuned LoRA VLM judge replacing zero-shot Jev, controlled test sets).

Source abbreviations used below:
- RETAKE = `/root/.claude/uploads/.../6eba17f0-ALCE______xu_t_h__ng_retake.docx` (team proposal, read via pandoc)
- PDF = `/root/.claude/uploads/.../e33b4653-Adaptive_Annotation_Orchestrator___B_o_c_o_mentor.pdf` (16 pages, dated "Dec 1, 2026")
- All other paths are relative to `/home/user/Auto-Label-Correction-Estimator` on branch `dev`; line numbers are from `cat -n`.

## 1. Repository state, history and local data

### Takeaway
`dev` is clean and up to date with `origin/dev`; the last commit ships a **two-route V3** (AI_ASSISTED/MANUAL) pipeline, while the older three-route (ACCEPT/CORRECTION/MANUAL) policy code is still present. **No data, models or experiment artifacts exist locally** (`data/`, `models/`, `experiments/`, `outputs/` are absent; `reports/` is empty); all real artifacts live on Kaggle / the team's Windows machine.

### Cited Findings
- `git status`: "On branch dev … up to date with 'origin/dev' … nothing to commit". Only branch: `dev` (+ `remotes/origin/dev`). — [git]
- Recent history (`git log --oneline | head`): `9b6d79c W10: ship the V3 two-route pipeline and redesigned image analysis page`; `3c54612 Add Vietnamese ALCE web dashboard and FastAPI integration`; `51e3696 W4: lock the pre-label confidence threshold at 0.25 after detector validation`; `9ff8ba7 W9: ACCEPT only for calibrated estimate sources, wider critical miss, regret split`; `bc402a5 W9: noisy pre-label cost scenario; document that MANUAL is rare under the base weights`; `f08e05a W9: plan v2.1 - severe-error definition, false-acceptance penalty, pedestrian safety rule, B2b`; `5335b2b W2: freeze the split sha256 from the first full prepare on Kaggle`; `8bee013 W1: switch to plan v2 (YOLO26s + DINOv3 + LightGBM + Jev + CVAT)`. Older P0–P5 commits belong to plan v1 (Student network, VLM teacher, pilot timing). — [git log]
- `ls data models experiments outputs` → "No such file or directory" for all four; `reports/` exists but is empty. — [shell]
- Artifacts are expected on Kaggle: detector notebook outputs a Private dataset `alce-detector-v1` containing `models/` and `data/manifests/` ([kaggle/detector_finetune.ipynb cell 0](kaggle/detector_finetune.ipynb)); features notebook outputs `alce-features-v1-shard<i>` ([kaggle/predict_and_features.ipynb cell 0](kaggle/predict_and_features.ipynb)). EXPERIMENT_REPORT_V3 says results are in `experiments/v3`, "Dữ liệu và checkpoint nghiên cứu nằm ngoài Git" and the run commands are PowerShell (`.venv\Scripts\python`) — i.e., the V3 numbers were produced on a local Windows machine from cached Kaggle outputs. — [EXPERIMENT_REPORT_V3.md:74-84](EXPERIMENT_REPORT_V3.md)
- docs/ROADMAP.md ("Đang ở đâu (08/12/2026)") is stale: it still says "Chưa chạy trên dữ liệu thật" and marks all "Chạy thật" columns "chưa", although later commits froze the split sha256 and locked the threshold from a real `detector_validation.csv`, and EXPERIMENT_REPORT_V3 reports full 10,000-image results. — [docs/ROADMAP.md:5-9, 27-38](docs/ROADMAP.md); [configs/dataset.yaml:21](configs/dataset.yaml); [configs/detector.yaml:22-25](configs/detector.yaml)
- Test suite: 187 `def test` functions across 19 test files (largest: test_matching.py 24, test_evaluation.py 15). — [tests/]

### Inferences
- Before any retake work, someone must locate/download the Kaggle datasets (`alce-detector-v1`, `alce-features-v1-shard*`) and the Windows `experiments/v3` / `models/` folders; this sandbox cannot reproduce any number.
- ROADMAP.md should be updated as part of the retake since its status table contradicts the actual state.

### Gaps
- Exact Kaggle dataset names actually published, and whether `data/predictions/*` (raw boxes ≥0.05) were saved there, cannot be verified from the repo.
- Training wall-clock (hours, number of Kaggle sessions, final epoch reached) is not recorded anywhere in the repo.

## 2. Where the old effort formula, thresholds, taxonomy, `bad`, critical_miss and λ live

### Takeaway
The old formula is a single linear function in `src/alce/simulator/cost.py:70-91` with weights from `configs/cost_profiles.yaml:12` (`base_v1: scan 5, verify 2, add 10, delete 1.5, resize 4, relabel 2.5`). Taxonomy (ADD/DELETE/RESIZE/RELABEL/KEEP) is in `src/alce/matching/taxonomy.py:85-152` with `keep_iou: 0.85` in `configs/matching.yaml:7`. A size/class-aware **severity** notion already exists (`classify_severe_errors`, taxonomy.py:211-259) but it only drives the binary `bad`/`critical_miss` labels — it is **not used in the cost**.

### Cited Findings
- Cost formula docstring: `C_c = scan + verify*N_P + add*N_add + delete*N_delete + resize*N_resize + relabel*N_relabel`; `C_m = scan + add*N_G`, `N_G = N_P - N_delete + N_add`; `C_a = 0` evaluated with rework `bad*penalty*min(C_c, C_m)`. — [src/alce/simulator/cost.py:1-8](src/alce/simulator/cost.py)
- Implementation: `correction_cost()` [cost.py:70-81]; `manual_cost()` = `scan + add*count` [cost.py:88-90]; `oracle_route()` ACCEPT if not bad, else CORRECTION if strictly cheaper, ties → MANUAL [cost.py:93-99]; `evaluated_route_cost()` with rework [cost.py:109-139]. — [src/alce/simulator/cost.py](src/alce/simulator/cost.py)
- Cost table: `default_profile: base_v1`, `seconds_per_cost_unit: 10`, `false_acceptance_penalty_factor: 2.0`, profiles `base_v1 {scan 5, verify 2, add 10, delete 1.5, resize 4, relabel 2.5}`, `fast {3,1,7,1,2,1}`, `careful {10,4,25,3,8,5}`; sensitivity grids `keep_iou_grid: [0.7, 0.85, 0.9]`, `matching_minimum_iou_grid: [0.1,0.2,0.3,0.5]`, `false_acceptance_penalty_grid: [1.0,1.5,2.0,3.0]`, `noisy_prelabel_scenarios` up to verify 9.5/delete 5. — [configs/cost_profiles.yaml:3-35](configs/cost_profiles.yaml)
- PROJECT_PLAN §4.3 derives `C_m − C_c = (w_a − w_v)N_P − (w_a + w_d)N_delete − w_r N_resize − w_l N_relabel` and states "N_add triệt tiêu … MANUAL chỉ rẻ hơn khi khoảng 70% box là thừa"; "Với detector đã fine-tune, MANUAL dự kiến hiếm". The team knew this before the demo. — [PROJECT_PLAN.md:129-154](PROJECT_PLAN.md)
- Matching config: `minimum_iou: 0.2`, `class_mismatch_penalty: 0.1`, `unmatched_cost: 0.5`, `keep_iou: 0.85` ("matched with IoU below this -> RESIZE"); `quality_matching.minimum_iou: 0.5`; `small_box_short_side_pixels: 32`; `many_missing_threshold: 3`; `bad_definition: severe`; `severe_error.minimum_area_pixels: 1024` (32×32), `critical_minimum_area_pixels: 256` (16×16 for pedestrian/rider), `gross_localization_iou: 0.5`. — [configs/matching.yaml:3-20](configs/matching.yaml)
- Taxonomy rules (class-agnostic Hungarian; GT unmatched→ADD; pred unmatched→DELETE; IoU<keep_iou→RESIZE; class differs→RELABEL; can co-occur; invariant `N_GT = N_pred − N_delete + N_add`). — [src/alce/matching/taxonomy.py:1-10, 85-152](src/alce/matching/taxonomy.py)
- RESIZE test is literally `iou < parameters.keep_iou` and RELABEL is any class inequality (car→truck counts the same as pedestrian→car). — [taxonomy.py:114-117](src/alce/matching/taxonomy.py)
- Severe errors: object "matters" if area ≥1024 px² (≥256 for critical classes); severe = missed object that matters, false box that would matter, wrong class on an object that matters, or matched below IoU 0.5. — [taxonomy.py:158-198, 211-259](src/alce/matching/taxonomy.py)
- `critical_miss`: pedestrian/rider that matters is missed, matched to a non-critical class, or matched with IoU < 0.5; pedestrian↔rider is severe RELABEL but not critical miss. — [taxonomy.py:203-207, 248-257](src/alce/matching/taxonomy.py)
- Critical classes = `("pedestrian", "rider")`; class list order: pedestrian, rider, car, truck, bus, train, motorcycle, bicycle, traffic light, traffic sign. — [src/alce/data/schema.py:15-26, 53](src/alce/data/schema.py)
- Quality Q = `2·ΣIoU over same-class IoU≥0.5 matches / (|P|+|G|)`; also stores per-image `precision_50`, `recall_50`, `f1_50`. — [taxonomy.py:262-303](src/alce/matching/taxonomy.py)
- Targets row assembly (`n_pred, n_gt, n_add…n_keep, n_gt_critical, n_add_critical, quality, precision_50, recall_50, f1_50, matched_iou_mean, proxy_corr, proxy_manual, proxy_delta, bad, bad_any, n_severe, critical_miss, oracle_route, cost_profile`). — [src/alce/simulator/targets.py:33-102](src/alce/simulator/targets.py)
- λ = 2 rule and rationale ("With factor 1 a wrong ACCEPT would cost exactly what the oracle pays") — [configs/cost_profiles.yaml:6-9](configs/cost_profiles.yaml); enforced ≥1 in [cost.py:102-106](src/alce/simulator/cost.py); also CLAUDE.md "Plan v2.1" bullet list.
- `build-targets` CLI already accepts `--minimum-iou`, `--keep-iou`, `--profile`, `--bad-definition`, `--output-name` overrides and prints bad/bad_any/critical_miss rates and oracle route counts. — [src/alce/pipeline.py:386-440](src/alce/pipeline.py)
- Pre-label threshold choice is itself justified with base_v1 weights: "keeping a box pays verify + (1 - p) * delete, dropping it pays p * add, so with base_v1 a box is worth keeping above p ~ 0.30; 0.25 is the closest candidate (P 0.68, R 0.46)". — [configs/detector.yaml:22-25](configs/detector.yaml)
- V3 "effort" shown in the web UI is already a ratio: `ratio = cost_correction / cost_manual`, `effort = ratio.clip(0, 1)`, `savings = 1 - ratio` [src/alce/service/web.py:209-211, 457, 477]; `rematch_v3` writes `effort_ratio = proxy_corr / proxy_manual` [src/alce/evaluation/rematch_v3.py:87-93]; ARCHITECTURE_V3 calls it "Tỷ số công sửa là C_AI / C_MANUAL và điểm hiển thị là min(1, ratio)" [ALCE_ARCHITECTURE_V3.md:24].
- The web "difficulty/level" (three levels) is a **density** proxy: `count = N_pred − E[delete] + E[add]`, `score = min(1, count / saturation_box_count)` with `saturation_box_count: 30`, `medium_threshold: 0.33`, `hard_threshold: 0.67`. — [src/alce/service/web.py:77-102](src/alce/service/web.py); [configs/web.yaml:3-6](configs/web.yaml)

### Inferences
- Verified the proposal's arithmetic against base_v1: 30 correct cars → `5 + 2·30 = 65 s`; 4 objects all missed (N_pred=0) → `5 + 10·4 = 45 s` and `C_m = 5 + 10·4 = 45 s` (tie → MANUAL). This matches RETAKE §1.
- The existing `effort_ratio = C_c/C_m` is **not** the proposal's normalized effort: a perfect pre-label of 30 cars gives `65/305 ≈ 0.21`, a perfect 1-object image gives `7/15 ≈ 0.47` — still dominated by `scan`/`verify`, so it is still density/size dependent. The retake needs a new definition (e.g. weighted error cost / C_manual excluding verify/scan, or subtracting the "perfect pre-label" baseline).
- The existing Low/Medium/High "level" in the web UI measures crowdedness, which is exactly what the mentor criticized; it must be replaced, not renamed.
- Severity machinery (area thresholds, critical classes, gross IoU 0.5, `occluded`/`truncated` in GT) is a good starting point for severity weights; what is missing is (a) class-similarity groups for RELABEL (car/truck/bus, bicycle/motorcycle), (b) using severity as a **weight in the cost**, (c) occlusion as minor.

### Gaps
- No config key for class-similarity groups or per-class/per-severity weights exists anywhere (grep for "similar|confus" in src found nothing relevant).

## 3. Numbers in EXPERIMENT_REPORT_V3.md, other repo docs, and the PDF

### Takeaway
All quantitative results are in `EXPERIMENT_REPORT_V3.md` (plus a detector line in `configs/detector.yaml`). The PDF mentor report is a **design proposal** with literature numbers only; it contains **no** ALCE experimental results (no mAP, no 9,991 figure, no Jev results). Jev was never evaluated (0 automatic calls).

### Cited Findings
Data/splits (EXPERIMENT_REPORT_V3.md:5):
- 45,011 detector_train, 4,987 detector_val, 11,963 estimator_train, 3,972 estimator_val, 3,926 calibration, 10,000 final_test, plus 4 excluded images. Split shares 45/5/12/4/4 of 70k configured in [configs/dataset.yaml:8-17]; split sha256 frozen `79ac74fd…6c19` [configs/dataset.yaml:21]; grouping by session prefix and stratification by weather/time/scene/density [configs/dataset.yaml:19-25].
- GT-MANUAL images per downstream split: 33 / 20 / 12 / 32 (ties 8 / 5 / 3 / 10). Locked YOLO26s, pre-label threshold 0.25, profile `base_v1`. — [EXPERIMENT_REPORT_V3.md:5]

Detector:
- `best.pt sha256 44a4b2e0..., mAP50 0.532`; at conf 0.25: P 0.68, R 0.46 (detector_val). — [configs/detector.yaml:22-25](configs/detector.yaml)
- Training setup: `yolo26s.pt` (sha256 `646f8bc3…a1b`), imgsz 640, epochs 50, batch 16 per GPU (Kaggle T4×2 → 32 total), seed 42, patience 20, early stop on detector_val mAP. — [configs/detector.yaml:3-15]; notebook uses `TIME_LIMIT_HOURS = 11.0` and `--resume-from` across 12-h Kaggle sessions [kaggle/detector_finetune.ipynb cells 0-1, 6].
- Predict: imgsz 640, max_det 300, `store_confidence_threshold: 0.05` (boxes below pre-label threshold kept as features), `prelabel_confidence_threshold: 0.25`, parquet parts of 2,000 rows. — [configs/detector.yaml:17-26]
- Candidate thresholds compared: [0.15, 0.25, 0.4, 0.5]. — [configs/detector.yaml:28]

DINOv3 (EXPERIMENT_REPORT_V3.md:43-45; configs/dinov3.yaml):
- `facebook/dinov3-vits16-pretrain-lvd1689m` rev `114c1379…0d32`, weights sha256 `4610ad75…f91d`; direct resize 640×352 → 40×22 = 880 patches; CLS + mean patch (384 each) + 4 stats as global; dense = 384-d uncovered-region mean + 9 ROI/context stats; PCA 32 components per embedding block fitted on train. Gain share of DINOv3 in the 4 operation heads: 15.1% (B6), 16.9% total (B7).

Estimator setup:
- LightGBM: lr 0.03, 31 leaves, min_data_in_leaf 20, feature/bagging fraction 0.8, L2 1.0, 5 folds (GroupKFold OOF), early stopping 100 rounds, max 3000 rounds; delta quantiles [0.05, 0.95], 90% CQR. Variants B4_direct, B5_operation (yolo_confidence + box_geometry + image_statistics), B6 (+dinov3_global), B7 (+dinov3_dense); `proposed_variant: B7_dinov3_dense`. — [configs/estimator.yaml:3-37](configs/estimator.yaml)
- Heads of the operation estimator: quality (cross-entropy), bad & critical_miss (binary, isotonic-calibrated), add/delete/resize/relabel (Poisson), delta_low/high (quantile). — [src/alce/estimators/estimator.py:1-14, 68-83]
- V3 new ablations used max 450 boosting rounds, early stop 45; smoke 150 images then full 10,000. — [EXPERIMENT_REPORT_V3.md:7]

Main routing results (EXPERIMENT_REPORT_V3.md:11-24), final_test 10,000 images:
| Metric | Historical B7, 3 routes | V3 B5, 2 routes |
|---|---:|---:|
| Proposed cost (sim s/img) | 124.8208 | 124.8208 |
| Always manual | 190.5260 | 190.5260 |
| Always AI-assisted | 124.8208 | 124.8208 |
| Oracle | 103.2524 | 124.8065 |
| Saving vs always manual | 34.4862% | 34.4862% |
| Extra saving vs always AI | 0% | 0% |
| MAE AI-assisted cost | 25.7237 | 25.8120 |
| Route distribution | 10,000 CORRECTION | **9,991 AI_ASSISTED, 9 MANUAL** |
| Jev automatic calls | 0 | 0 |
- 3-route accuracy 75.42%; 2-route accuracy 99.77%; V3 balanced accuracy 64.06%, macro F1 71.89%, MANUAL recall 28.13% (95% CI 13.75%–46.75%), MANUAL precision 100% on 9 decisions, all 9 are ties; recall on the 22 truly-cheaper-manual cases 0%; confusion (oracle rows) `[[9968, 0], [23, 9]]`; regret 143 s total = 0.0143 s/img; oracle 2-route extra saving ≈ 0.0115%. — [EXPERIMENT_REPORT_V3.md:24]
- Note: the historical 3-route B7 policy routed **all 10,000 to CORRECTION (0 ACCEPT)**, i.e. the ACCEPT branch never fired on final_test. — [EXPERIMENT_REPORT_V3.md:21]
- Errors (V3): AI-assisted / Manual / Δ MAE 25.812 / 28.874 / 8.787 s, RMSE 36.274 / 40.354 / 11.919, Spearman 0.872 / 0.917 / 0.940; op-count MAE Add/Delete/Resize/Relabel 2.513 / 0.916 / 1.361 / 0.343; quality MAE 0.067. — [EXPERIMENT_REPORT_V3.md:26]
- Method comparison regret (s): always manual 657,195; always AI 143; confidence threshold 198; box-count threshold 143; A (two cost regressions) MAE Δ 9.755 / regret 169; B (B5 ops) 8.787 / 143; C (direct Δ) 8.873 / 143; D (cost-weighted classifier) regret 1,648.5; E (avg B,C) 8.736 / 143. On estimator_val B5/B6/B7/C/E regret 76.5 s; D 546.5 s. — [EXPERIMENT_REPORT_V3.md:28-41]
- Feature ablation (MAE AI / MAE Δ / regret): image stats only 39.831 / 20.560 / 1,178.5; YOLO only 25.997 / 8.783 / 143; DINOv3 only 31.742 / 13.720 / 143.5; B5 25.812 / 8.787 / 143; YOLO+DINO global 25.753 / 8.802 / 143; YOLO+dense 25.807 / 8.810 / 143; B6 25.724 / 8.796 / 143; B7 25.724 / 8.841 / 143. Bootstrap (1,000): B6−B5 MAE −0.088 s [−0.186; 0.014]; B7−B5 −0.088 [−0.185; 0.012]. Latency detector→decision CPU median 151 ms (B5), 522 ms (B6), 572 ms (B7). — [EXPERIMENT_REPORT_V3.md:47-58]
- Sensitivity: fast/base/careful profiles each choose the same 9 MANUAL images (GT MANUAL 21/32/21), sec/img 73.7990 / 124.8208 / 276.1351, savings vs manual 44.46% / 34.49% / 41.72%, regret 28 / 143 / 117. — [EXPERIMENT_REPORT_V3.md:62-68]
- CQR Δ interval: coverage 90.75% (target 90%), mean width 39.01 s, 45 intervals contain 0; coverage Easy/Medium/Hard 91.87% / 90.92% / 84.44% on 1,267 / 8,283 / 450 images. — [EXPERIMENT_REPORT_V3.md:70]
- Conclusion: "Chưa có đánh giá Jev/Fusion ghép cặp" — no paired Jev evaluation exists. — [EXPERIMENT_REPORT_V3.md:86]; ARCHITECTURE_V3: "Jev và Fusion chưa được đưa vào quyết định V3", only on-demand `--web-jev`. — [ALCE_ARCHITECTURE_V3.md:30]

PDF (mentor report, "Dec 1, 2026"):
- It is the original "Adaptive Annotation Orchestrator" proposal: router {AI, AI+Human, Manual}, cost from CVAT logs + simulation, 300-image gold set, baseline C3 (calibrated per-class thresholds), team of 5, 12 weeks. — [PDF p.1]
- It proposes the operation-simulation thresholds now in code: "Cặp có IoU từ 0,5 đến khoảng 0,85 → chỉnh box. IoU ≥ 0,85 → chỉ xác nhận"; TIDE mapping Missed→draw, Bkg/Dupe→delete, Loc→adjust, Cls→relabel. — [PDF p.7]
- Literature numbers only: pre-annotation −23.1% (Gutiérrez 2025); reviewers catch 31% of guideline errors, 54 s vs 55 s (Beck 2025); ≥18% KITTI pedestrian labels wrong (Penquitt 2025); BDD AP 30.6 day vs 23.6 night (Yu et al. CVPR 2020); drawing a box ~25–35 s (Su 2012, Papadopoulos 2017). — [PDF p.1-2, p.7]
- Jev facts as described: text input, typed outputs ≤255 choices with probabilities, 70–500 ms latency, 0.042 USD/1M input tokens, early access. — [PDF p.3]
- Planned "LLM mở dùng kiểu Jev" with logprob over 3 choices as fallback judge; planted errors to measure reviewer catch rate. — [PDF p.4, p.8, p.14]

### Inferences
- The 9,991/10,000 figure is the V3 two-route B5 result on final_test (EXPERIMENT_REPORT_V3.md:21), produced by `python -m alce.evaluation.binary_v3` on cached features/targets; it is consistent with the analytic result in PROJECT_PLAN §4.3 (N_add cancels).
- The detector is moderately weak at the locked threshold (R 0.46 at conf 0.25, mAP50 0.532). That actually favors the retake's "bad images" set (F1 ≤ 0.4 should be plentiful), but "good images F1 ≥ 0.9" may be scarce — check `f1_50` distribution in targets first.
- The PDF ideas "planted errors" and "LLM mở kiểu Jev" pre-date and support the retake's corruption test set and self-hosted judge.

### Gaps
- No per-class mAP, mAP50-95, or the full `detector_validation.csv` table is in the repo; only the comment in detector.yaml.
- Number of epochs actually completed and GPU hours are not recorded.
- Distribution of per-image F1 on estimator splits (needed to size the good/bad test sets) is not reported anywhere.
- The PDF does not mention the 9,991 figure or any ALCE numbers; RETAKE §1 is the only document linking them.

## 4. Reusable (formula-independent) vs. must-regenerate artifacts

### Takeaway
Everything **upstream of matching** is reusable: manifest/splits, ground_truth.parquet, YOLO26s weights, predictions parquet (stored down to conf 0.05), handcrafted + DINOv3 global/dense features of real pre-labels. Everything **downstream of the cost/taxonomy** must be regenerated: targets.parquet, estimator models/OOF predictions, CQR, gate, calibration/locked policy, decisions, reports, and the V3 binary policy JSON. CLAUDE.md explicitly requires regenerating targets when matching thresholds or the cost table change.

### Cited Findings
- CLAUDE.md rule: "Đổi chia tập, ngưỡng matching, bảng chi phí gốc hay ngưỡng pre-label = phải tạo lại target và báo trưởng nhóm." — [CLAUDE.md, "Quy tắc chống rò rỉ"]
- Features never read GT/targets: "Inference-safe: computed only from the detector output and the image pixels, never from GT or targets" [src/alce/features/handcrafted.py:3-4]; "Features never read GT or targets" [src/alce/features/extract.py:1-6].
- `extract-features` inputs are manifest rows, predictions and `prelabel_confidence_threshold` only. — [src/alce/pipeline.py:448-490]
- Predictions store all boxes ≥0.05 with an `is_prelabel` flag at 0.25. — [src/alce/detectors/infer.py:4, 85, 137, 151, 202]
- Dense features are pooled from DINOv3 patches given the pre-label boxes (uncovered-region stats); patch tokens are not cached, only the pooled vectors (`dense_features` returns 9 stats + D-dim mean). — [src/alce/features/dense_pooling.py:11-16, 70-77]; PROJECT_PLAN suggests "pooling ngay rồi bỏ dense map" [PROJECT_PLAN.md:309].
- Estimator targets used in training: `quality`, `bad`, `critical_miss`, `proxy_delta` quantiles, `n_add/n_delete/n_resize/n_relabel` (operation kind) or `proxy_corr/proxy_manual` (direct kind). — [src/alce/estimators/estimator.py:68-83]
- Operation-kind estimator recomputes costs from expected counts for any profile without retraining ("Costs are computed from the counts for any cost profile (no retraining)"). — [estimator.py:9]
- V3 published policy file: `models/policy/binary_v3.json` loaded by `alce serve`. — [ALCE_ARCHITECTURE_V3.md:34]

### Inferences
Component-by-component verdict:
| Component | Depends on effort formula / matching? | Verdict |
|---|---|---|
| Manifest, splits (sha `79ac74fd…`), ground_truth.parquet | No | Reuse as-is |
| YOLO26s fine-tuned `best.pt` (sha `44a4b2e0…`) | No | Reuse (the expensive ~11 h × N Kaggle step) |
| predictions parquet (≥0.05, is_prelabel@0.25) for estimator splits | No (unless threshold changes) | Reuse; a threshold change only needs a re-filter, not re-inference, because boxes ≥0.05 are stored |
| Handcrafted features (yolo_confidence, box_geometry, image_statistics) | No (only pre-label threshold) | Reuse for real pre-labels; recompute cheaply (CPU) for corrupted pre-labels |
| DINOv3 global (CLS + mean patch) | No (image-only) | Reuse for every variant of the same image, including corrupted versions |
| DINOv3 dense (uncovered region given boxes) | Depends on boxes, not on formula | Reuse for real pre-labels; corrupted pre-labels need a GPU re-run of DINOv3 (patches not cached) or drop dense (B5 ≈ B7 in ablation) |
| targets.parquet | **Yes** (keep_iou, weights, bad, oracle) | Regenerate (new columns) |
| Estimator models B4–B7, OOF predictions | **Yes** | Retrain (CPU, cheap: report shows ms-scale inference) |
| CQR interval, isotonic calibration, gate, tune-gate, locked_policy.json, binary_v3.json | **Yes** | Regenerate |
| Decisions / reports / experiments/v3 | **Yes** | Regenerate; keep old ones as "before" baseline (retake step 1) |
| Jev cache | Questions phrased "at least one error" | Effectively nothing to reuse (0 automatic calls); adapter can be reused for a zero-shot Jev comparison |
- Since EXPERIMENT_REPORT shows B5 (no DINOv3) has the same regret as B7 and only 0.088 s worse MAE, the corrupted-prelabel experiments can start with B5 features (no GPU) and add DINOv3 global (reusable per image) later.

### Gaps
- Cannot verify that predictions for `detector_*` splits exist (predict-detector defaults to estimator splits only [pipeline.py:357-383]); the proposal's "~12k train images" corresponds to estimator_train (11,963), so detector_train predictions are not needed.

## 5. What the code already supports vs. what is missing for the retake

### Takeaway
Roughly half of the retake's needs are partially present (severity by size and class, critical_miss, per-image F1/precision/recall, occluded/truncated flags in GT, a keep-IoU override flag and 0.7 in the sensitivity grid, a small error-injection check, a three-route policy with ACCEPT, a numbered-box overlay, a Jev adapter). Missing: a normalized effort target, class-similarity groups, severity-weighted cost, full-image re-check term, effort levels from effort (not density), a corrupted pre-label generator for training/eval, a VLM judge data/training/inference pipeline, and the controlled-test-set evaluation (AUROC good/bad, Spearman vs corruption level).

### Cited Findings
Already present:
- Severity by object size and critical class + gross IoU 0.5 (see §2). — [src/alce/matching/taxonomy.py:158-259]
- GT stores `occluded`, `truncated` per box (parsed from BDD attributes). — [src/alce/data/bdd_labels.py:32-33, 65-66]; [src/alce/data/schema.py:87-88]; [src/alce/data/prepare.py:104-105]
- Per-image F1@0.5 (`f1_50`), precision, recall in targets → can select "good" (F1≥0.9) / "bad" (F1≤0.4) sets directly. — [src/alce/matching/taxonomy.py:262-303]; [src/alce/simulator/targets.py:89-92]
- keep_iou override: `alce build-targets --keep-iou 0.7`; `keep_iou_grid: [0.7, 0.85, 0.9]` in sensitivity. — [src/alce/pipeline.py:386-404]; [configs/cost_profiles.yaml:24]
- Error-injection check (4 kinds: `remove_correct`, `add_false_candidate`, `shift_correct` by 0.3·width, `change_class` to `(class+1)%10`) on 120 sampled final_test images, measuring directional change of B5's assisted cost. It is an evaluation probe, not a progressive-corruption generator, and class change is arbitrary (not similarity-aware). — [src/alce/evaluation/logic_checks.py:47-92, 188-195]
- Metamorphic tests with a hand-calculated profile `CostProfile("hand_calculated", 5, 2, 10, 1.5, 4, 2.5)`. — [tests/test_logic_metamorphic.py:24-26]
- Three-route policy with ACCEPT (Q ≥ 0.8, p_bad ≤ 0.02, p_critical_miss ≤ 0.10, OOD), Clopper-Pearson false-acceptance bound, `locked_routing_policy`. — [src/alce/routing/policy.py:1-162]; [configs/routing.yaml:3-23]
- V3 two-route policy: `cost_route` = AI_ASSISTED if assisted < manual else MANUAL. — [src/alce/routing/binary.py:12-26]
- Jev overlay with numbered boxes and class colors, image scaled within 280–1568 px. — [src/alce/judges/overlay.py:1-5]
- Jev question set: binary "noul" questions "Is at least one such object visible but not boxed?", "Would a careful annotator need to change anything at all?", plus a 3-way `route` choice (accept/correction/manual). — [src/alce/judges/questions.py:36-80]; model pinned `jev-1.14.0` [configs/jev.yaml:6]
- Fusion (LightGBM/linear) over OOF base outputs + Jev judgments; `development_image_count: 3000`, `minimum_successful_judgments: 200`. — [configs/estimator.yaml:39-42]; [src/alce/estimators/fusion.py]
- Noisy pre-label cost scenarios (profile-weight sweep, not box corruption). — [src/alce/evaluation/sensitivity.py:131]; [configs/cost_profiles.yaml:26-35]

Missing (grep for corrupt/perturb/similar returned no generator or similarity table):
- Normalized 0–1 effort independent of object count (current `effort_ratio = C_c/C_m` still includes scan + verify·N_pred).
- Class-similarity groups (car/truck/bus, bicycle/motorcycle) → minor RELABEL.
- Severity weights inside the cost (currently severity only sets binary `bad`).
- Occlusion/truncation → minor (flags stored but unused in taxonomy).
- Full-image re-check cost when many misses (only `many_missing_threshold: 3` used as a Jev question, [configs/matching.yaml:11]).
- Low/Medium/High effort levels (current levels are density, [configs/web.yaml]).
- Corrupted pre-label generator (delete 10–100% boxes, shift, relabel) producing new prediction parquet + features + targets, with a corruption-level column.
- Weak detector run (un-fine-tuned YOLO26s `yolo26s.pt` on COCO classes → requires a COCO→BDD class mapping; none exists in `src/alce/detectors/`).
- VLM judge: dataset builder (image + numbered boxes + box list → effort level, route, per-box comments), LoRA fine-tune script (Qwen3-VL / Gemma 3 ~4B), inference adapter. No HF/transformers VLM code exists; `judges/` is Jev-HTTP-only.
- Evaluation metrics for the retake criteria: AUROC good vs bad, Spearman(effort, corruption level), correlation of effort with object count on good images, paired judge comparison.

### Inferences
- The `judges/` package (cache, overlay, questions → judgment fields) is a reasonable interface to plug a local VLM judge into, mirroring `JevClient`; the overlay can be reused to render training inputs.
- Fusion code expects Jev "noul" probabilities; a VLM judge outputting effort level + route needs a new judgment schema or a mapping into the same fields.
- The three-route policy (with ACCEPT) should be revived for the retake output (mentor wants ACCEPT/CORRECTION/MANUAL), but ACCEPT never fired on final_test historically (10,000 CORRECTION), so the ACCEPT rule must be redefined in terms of the new effort (e.g. ACCEPT ≈ effort Low with low p_severe).

### Gaps
- Whether the openjev model (huggingface.co/AlexWortega/openjev) is a usable base checkpoint was out of scope (no web access used); nothing in the repo references it.

## 6. Estimated change effort per component

### Takeaway
"Extend, not restart": keep data/detector/features, rewrite the target layer (taxonomy weights + new cost module + schema), retrain estimators (CPU), add two new subsystems (corruption generator + controlled test sets, VLM judge), and adapt routing/service/dashboard. Roughly 8–12 files edited and 4–6 new modules.

### Cited Findings
- Target schema needs a version bump when column meaning changes: "Bump SCHEMA_VERSION whenever a column changes meaning", currently `SCHEMA_VERSION = "2.0"`. — [src/alce/data/schema.py:1-12]
- Handcrafted feature version constant `HANDCRAFTED_FEATURE_VERSION = "hand-v1"` (bump only if feature definitions change). — [src/alce/features/handcrafted.py:29]
- Retake timeline proposed: reproduce old errors 1 day; new effort formula + labels 3–4 days; controlled test sets 2–3 days; retrain LightGBM + thresholds 2 days; judge data + fine-tune 5–7 days (parallel); integration/dashboard/demo 2–3 days (~3 weeks). — [RETAKE §4]
- Success criteria: AUROC good/bad ≥ 0.9 (also report old formula), Spearman(predicted effort, corruption level) ≥ 0.9, effort ~uncorrelated with object count on good images, fine-tuned judge > Jev zero-shot and base VLM, car→truck not flagged severe. — [RETAKE §3]
- Test sets: ~200 good (F1 ≥ 0.9), ~200 bad (F1 ≤ 0.4: night, rain, crowded, backlit), progressive corruption 10–100%, weak un-finetuned detector. — [RETAKE §3]

### Inferences
| Component | Action | Files to edit / add | Rough size |
|---|---|---|---|
| Matching/taxonomy | Extend: per-pair severity weight (class-similarity group, size, occlusion, critical class); keep_iou → 0.7 | edit `configs/matching.yaml` (new keys: `keep_iou: 0.7`, `class_similarity_groups`, severity weights), `src/alce/matching/taxonomy.py` (return weighted counts per op) | medium (1–2 days incl. tests in `tests/test_matching.py`) |
| Effort simulator | New normalized effort `E∈[0,1]` + re-check term + Low/Med/High bins; keep absolute seconds for staffing | edit `src/alce/simulator/cost.py`, `configs/cost_profiles.yaml` (new `effort:` block: weights, recheck threshold, level cut-points); edit `src/alce/simulator/targets.py`, `src/alce/data/schema.py` (TARGETS_SCHEMA new columns `effort`, `effort_level`, `n_*_weighted`, bump SCHEMA_VERSION) | medium (2–3 days) |
| Targets | Regenerate with `alce build-targets` (no GPU) from reused predictions + GT | none beyond above | hours, CPU |
| Controlled test sets | New: selector by `f1_50` (good/bad), corruption generator (delete fraction, shift, similar vs dissimilar relabel) producing prediction-like parquet + `corruption_level`; weak-detector run with COCO→BDD mapping | new `src/alce/evaluation/controlled_sets.py` (or `src/alce/simulator/corruption.py`), new CLI commands in `pipeline.py`, tests | medium-large (2–3 days); weak detector needs one GPU inference pass |
| Features for corrupted pre-labels | Recompute handcrafted (CPU); reuse DINOv3 global; dense needs DINOv3 re-run or skip | reuse `build_feature_frame`/`extract_features`; note that corrupted boxes need a synthetic confidence (handcrafted uses confidence stats) | small-medium |
| LightGBM estimator | Retrain on new targets: add regression head for effort (cross-entropy on [0,1] like Q), multiclass/ordinal for level, Poisson for weighted counts; keep OOF/PCA/CQR machinery | edit `src/alce/estimators/estimator.py` `_targets()`/`predict()`, `configs/estimator.yaml`; `train-estimator` reruns on CPU | small-medium (1–2 days) |
| Routing | Revive 3-route policy, define ACCEPT/CORRECTION/MANUAL from effort + p_severe + critical miss; keep `locked_routing_policy` and Clopper-Pearson | edit `src/alce/routing/policy.py`, `configs/routing.yaml`, possibly retire `routing/binary.py` | small-medium |
| Evaluation | New metrics: AUROC good/bad, Spearman vs corruption, corr(effort, n_gt) on good set, old-vs-new formula comparison, paired judge table | edit `src/alce/evaluation/metrics.py`, new report script replacing `binary_v3.py` | medium |
| VLM judge | New subsystem: dataset builder (reuse `judges/overlay.py`, targets as labels, 30–50k samples from estimator_train + corruptions), LoRA training script/notebook (Kaggle GPU), local inference adapter with same cache interface, zero-shot base VLM + Jev zero-shot baselines | new `src/alce/judges/vlm_dataset.py`, `src/alce/judges/vlm_judge.py`, `kaggle/judge_finetune.ipynb`, `configs/judge.yaml`; extend fusion to new judgment fields | large (5–7 days per RETAKE) |
| Service/dashboard | Show effort level + route; replace density "difficulty" | edit `src/alce/service/web.py` (lines 77-102, 209-211, 457-478), `src/alce/service/inference.py`, `configs/web.yaml`, frontend | medium |
| Docs | Update PROJECT_PLAN (new §), ROADMAP status, EXPERIMENT_REPORT | docs | small |

### Gaps
- Effort for the VLM LoRA fine-tune depends on GPU availability (Kaggle T4×2, 12-h sessions per notebook header) and model choice; not estimable from the repo.
- Whether Jev zero-shot can still be called (needs `TYPESAFE_API_KEY`, image-rights check per ROADMAP step 5) is unknown.
