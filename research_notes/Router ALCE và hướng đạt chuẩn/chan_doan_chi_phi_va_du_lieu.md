# Chẩn đoán: vì sao router ALCE tiết kiệm ≈ 0 so với "luôn CORRECTION", và dữ liệu/target có sai từ đầu không

Phạm vi: nhánh `origin/sandbox` HEAD `063da2f` (13/12/2026), bản checkout chỉ đọc. Không có dữ liệu BDD/model trong container, nên mọi con số lấy từ báo cáo trong repo; các phép tính tổng hợp tự làm bằng script `/tmp/claude-0/s/301471358112/scratchpad/calc/econ.py` (ghi rõ là suy luận). Đường dẫn nguồn bên dưới là tương đối so với gốc repo.

Số liệu gốc (calibration, 3.926 ảnh, profile `base_v1`, B5 logistic / B5c): luôn vẽ lại 189,5 s/ảnh; luôn ACCEPT 193,9; luôn CORRECTION 106,28; B5 106,35 (B5c 106,4, MANUAL 1,0%); oracle 96,94 (ACCEPT 17,5%; oracle MANUAL chỉ 10 ảnh) — [reports/Báo cáo tiến độ - kasdie.md, nhật ký 04:50 và 19:09](../../reports/Báo%20cáo%20tiến%20độ%20-%20kasdie.md).

## Câu hỏi 1: Kinh tế học của mô hình chi phí — MANUAL có cấu trúc gần như không bao giờ rẻ hơn CORRECTION? Tiết kiệm tối đa đến từ đâu?

### Takeaway
Có. Trong công thức, ADD và scan triệt tiêu khỏi C_m − C_c, mỗi box giữ đúng làm CORRECTION rẻ hơn 8 s (base_v1), nên MANUAL chỉ thắng khi ≈ 70% box của pre-label là box thừa — chỉ 10/3.926 ảnh calibration (0,25%), và oracle hai nhánh của V3 chỉ tiết kiệm 0,0115%. Toàn bộ khoảng tiết kiệm của oracle (9,34 s = 8,8%) gần như 100% đến từ ACCEPT 17,5% ảnh "không bad" (C_c trung bình suy ra ≈ 53 s/ảnh), không phải từ MANUAL.

### Cited Findings
- Công thức: C_c = scan + verify·N_P + add·N_add + delete·N_del + resize·N_res + relabel·N_rel; C_m = scan + add·N_G; N_G = N_P − N_del + N_add; ACCEPT sai bị phạt λ·min(C_c, C_m), λ = 2 — [src/alce/simulator/cost.py:3-8, 70-90, 109-139](../../src/alce/simulator/cost.py); [configs/cost_profiles.yaml:7-10](../../configs/cost_profiles.yaml).
- Một box được ghép vừa RESIZE vừa RELABEL bị tính cả hai phí (n_resize và n_relabel cùng tăng) — [src/alce/matching/taxonomy.py:112-128](../../src/alce/matching/taxonomy.py). Bất biến N_GT = N_pred − N_delete + N_add được assert — [taxonomy.py:150-151](../../src/alce/matching/taxonomy.py).
- Oracle: ACCEPT nếu không `bad`, ngược lại CORRECTION nếu C_c < C_m **chặt**, hòa → MANUAL — [cost.py:93-99](../../src/alce/simulator/cost.py). Hệ quả: ảnh N_P = 0 có C_c = C_m nên oracle gán MANUAL dù tiết kiệm 0 (V3 final_test: 32 ảnh GT MANUAL, trong đó 10 ca hòa; cả 9 quyết định MANUAL của V3 đều là ca hòa) — [EXPERIMENT_REPORT_V3.md:5, 24](../../EXPERIMENT_REPORT_V3.md).
- Nhóm đã tự ghi nhận từ W9: "N_add triệt tiêu… C_m−C_c = 8N_P − 11,5N_delete − 4N_resize − 2,5N_relabel… MANUAL chỉ rẻ hơn khi khoảng 70% box là thừa… lợi ích so với always-correction chủ yếu đến từ ACCEPT" — commit `bc402a5` (PROJECT_PLAN v2.1); comment cấu hình [configs/cost_profiles.yaml:56-59 (noisy_prelabel_scenarios)](../../configs/cost_profiles.yaml).
- V3 (hai nhánh, không ACCEPT): 9.991 AI_ASSISTED + 9 MANUAL, tiết kiệm thêm 0%; "Oracle hai luồng có thể tiết kiệm thêm khoảng 0,0115%"; regret 143 s tổng; ba profile fast/base/careful đều chọn cùng 9 ảnh, 0% tiết kiệm thêm — [EXPERIMENT_REPORT_V3.md:10-24, 62-68](../../EXPERIMENT_REPORT_V3.md).
- Calibration hiện tại: oracle MANUAL 10 ảnh; B5c bắt 6/10; MANUAL của B5c 1,0% — [kasdie report, 19:09](../../reports/Báo%20cáo%20tiến%20độ%20-%20kasdie.md).
- Luật τ_manual (E dự đoán ≥ 0,7 → MANUAL): estimator_val chuyển 23 ảnh, tốn thêm 224 s; calibration chuyển 34 ảnh, tốn thêm 286 s — [kasdie report §4.4](../../reports/Báo%20cáo%20tiến%20độ%20-%20kasdie.md); lý do trong code: "keeping a correct box always saves seconds, so a mostly-missed image is never cheaper to redo on cost alone" — [configs/routing.yaml (manual_effort_minimum)](../../configs/routing.yaml); [src/alce/routing/policy.py:10-14, 116-124](../../src/alce/routing/policy.py).
- Ngưỡng pre-label 0,25 cũng được chọn bằng chính mô hình chi phí này ("keeping a box pays verify + (1 − p)·delete, dropping it pays p·add… worth keeping above p ≈ 0,30"; P 0,68, R 0,46) — [configs/detector.yaml:21-25](../../configs/detector.yaml).

### Inferences
- **Lợi nhuận biên C_m − C_c theo từng loại box** (tính từ công thức, script `econ.py`):

  | Profile | KEEP | RESIZE | RELABEL | RESIZE+RELABEL | DELETE | ADD, scan | % box thừa để MANUAL hòa vốn (phần còn lại KEEP) |
  |---|---|---|---|---|---|---|---|
  | base_v1 | +8,00 | +4,00 | +5,50 | +1,50 | −3,50 | 0 | 69,6% |
  | literature_v2 | +8,55 | +2,89 | +5,45 | **−0,21** | −4,20 | 0 | 67,1% |
  | fast | +6 | +4 | +5 | +3 | −2 | 0 | 75% |
  | careful | +21 | +13 | +16 | +8 | −7 | 0 | 75% |

  Vì các profile co giãn cùng chiều, điểm hòa vốn gần như bất biến (67–75%), nên đổi profile fast/base/careful không thể làm MANUAL xuất hiện (khớp V3: cả ba profile chọn cùng 9 ảnh). Chỉ kịch bản "pre-label nhiễu" (tăng riêng verify/delete) mới hạ điểm hòa vốn: verify 4/delete 3 → 46%; 6/4 → 29%; 8/4 → 14%; 9,5/5 → 3%.
- **MANUAL thắng khi nào:** ảnh mà phần lớn box dự đoán là false positive (delete) và gần như không có box giữ được; số object bị sót (ADD) không ảnh hưởng, vì phải vẽ ở cả hai nhánh. Với YOLO26s fine-tune trên BDD (precision 0,68 ở ngưỡng 0,25), loại ảnh này hiếm: 0,25% calibration, ~0,2–0,3% final_test V3 (22 ca thật + 10 ca hòa/10.000).
- **Mâu thuẫn trực giác "ảnh sót nhiều → nên vẽ lại":** công thức không có phí "tìm vật bị sót trong ảnh đã có pre-label" khác với vẽ từ đầu (C_c không có term R/recheck; term này chỉ có trong E, [src/alce/simulator/effort.py:89-115](../../src/alce/simulator/effort.py)). Do đó τ_manual luôn mất tiền trong mô phỏng: 286 s/34 ảnh ≈ 8,4 s/ảnh ≈ đúng 1 box KEEP.
- **Phân rã chi phí B5:** 106,35 − 106,28 = 0,07 s/ảnh × 3.926 ≈ 275 s ≈ 286 s của τ_manual (trừ vài giây lợi từ 6 ảnh MANUAL đúng). Tức policy B5 = "luôn CORRECTION" + luật τ_manual; mô hình học không thay đổi chi phí ở chiều nào.
- **Phân rã oracle (suy ra đại số, base_v1, calibration):** luôn ACCEPT = λ·Σ_bad min/N ⇒ Σ_bad min/N = 193,9/2 = 96,95 ≈ chi phí oracle 96,94 (khớp, nên oracle = đúng phần min của ảnh bad). Tiết kiệm oracle = Σ_good C_c/N + Σ_bad (C_c − C_m)⁺/N = 9,34 s (8,8%). Với 10 ảnh MANUAL, phần MANUAL ≤ cỡ 10·(vài–vài chục giây)/3.926 < 0,1 s/ảnh, nên **ACCEPT chiếm > 99% khoảng tiết kiệm tối đa**. C_c trung bình của ảnh oracle-ACCEPT ≈ (106,28 − 0,825·117,5)/0,175 ≈ 53,3 s; C_c trung bình ảnh bad ≈ 117,5 s.
- Phần lớn giá trị của hệ thống đến từ chính pre-label (luôn CORRECTION rẻ hơn luôn vẽ lại 43,9%), không phải từ router.

### Gaps
- Không có trong repo kết quả thực của `sensitivity` cho `noisy_prelabel_scenarios`, `relabel_seconds_grid`, `false_acceptance_penalty_grid` trên target hiện tại (schema 3.2); chỉ có ngưỡng hòa vốn lý thuyết. Không biết oracle MANUAL share thực tế dưới verify 6–9,5.
- Không có phân phối C_c − C_m theo ảnh (chỉ có trung bình), nên phần MANUAL trong tiết kiệm oracle chỉ là cận trên ước lượng.

## Câu hỏi 2: Định nghĩa `bad` và cổng ACCEPT — vì sao 82,5% bad làm ACCEPT bất khả ở rủi ro 5%? Định nghĩa có quá chặt không?

### Takeaway
`severe_or_effort` đẩy tỉ lệ bad từ ~54% (chỉ `severe`) lên 82,4%, nên ảnh "tốt" chỉ còn 17,6%; cổng ACCEPT đòi cận trên Clopper-Pearson ≤ 5% trên từng ảnh, trong khi ngay 2% ảnh an toàn nhất vẫn 23% bad. Điều đáng chú ý: theo chính mô hình chi phí (λ = 2), ACCEPT có lời khi tỉ lệ bad trong lát ACCEPT dưới ≈ 31% — cổng 5% là ràng buộc **chất lượng/an toàn**, chặt hơn mức tối ưu chi phí ~6 lần; nhưng kể cả nới hết cổng, với estimator hiện tại phần lời chỉ ≈ 0,3–0,5%.

### Cited Findings
- Định nghĩa: `image_is_bad` — `severe_or_effort` = có lỗi severe **hoặc** effort_level ≠ Low (E > 0,2) — [src/alce/simulator/targets.py:36-47](../../src/alce/simulator/targets.py); [configs/matching.yaml (bad_definition, severe_error)](../../configs/matching.yaml); ngưỡng Low 0,2 lấy từ verify/draw = 1,6/10,15 — [configs/cost_profiles.yaml (effort.low_maximum)](../../configs/cost_profiles.yaml).
- Lỗi severe: sót/thừa vật ≥ 32×32 (người/rider ≥ 16×16), sai lớp khác nhóm, IoU < 0,5; còn lại minor — [taxonomy.py:158-177](../../src/alce/matching/taxonomy.py).
- Oracle ACCEPT: 13.652/29.861 ảnh (45,7%) dưới `severe` → 5.263/29.861 (17,6%) dưới `severe_or_effort`. Lý do đổi: 1.037 ảnh High-effort (recall TB 0,33) được ACCEPT miễn phí dưới định nghĩa cũ — [research_notes/Kế hoạch retake ALCE/decisions_2026-12-12.md:5-24](../Kế%20hoạch%20retake%20ALCE/decisions_2026-12-12.md); [kasdie report §4.1](../../reports/Báo%20cáo%20tiến%20độ%20-%20kasdie.md).
- Phương án lỏng hơn (bad khi E > 0,5) bị loại vì "ảnh Medium vẫn cần sửa gần nửa công vẽ lại"; phương án cộng chi phí lỗi nhẹ khi ACCEPT bị loại vì cần hệ số ≥ 4 — [decisions_2026-12-12.md:12-20](../Kế%20hoạch%20retake%20ALCE/decisions_2026-12-12.md).
- Cổng: ACCEPT giữ khi cận trên Clopper-Pearson một phía (95%) ≤ 0,05 và ≥ 30 ảnh được ACCEPT; ngoài ra p_bad ≤ 0,02, p_critical_miss ≤ 0,10, E dự đoán Low, Q ≥ 0,8, không OOD — [configs/routing.yaml (accept)](../../configs/routing.yaml); [src/alce/routing/policy.py:155-189](../../src/alce/routing/policy.py).
- "Ngay cả 50 ảnh có p_bad thấp nhất vẫn có cận trên 12–34%… đúng với **cả ba** định nghĩa bad" — [kasdie report §4.5](../../reports/Báo%20cáo%20tiến%20độ%20-%20kasdie.md). Calibration B5 logistic: 2% thấp nhất 23% bad, 5% thấp nhất 32%; trong 10% an toàn nhất, ảnh bad sót TB 3,0 vật (ảnh tốt 1,0), khoảng nửa số ảnh bad chỉ vượt ngưỡng effort chút ít (E 0,2–0,3) — [kasdie report, nhật ký 14:40](../../reports/Báo%20cáo%20tiến%20độ%20-%20kasdie.md).
- "Oracle tie fix" (`8684192`) chỉ sửa đường tham chiếu B11 trong risk–coverage (thêm nhiễu thứ tự để bỏ hòa; AURC tham chiếu 0,68 → 0,52), không đụng target/chi phí — [src/alce/pipeline.py:2100-2104](../../src/alce/pipeline.py).

### Inferences
- **Cận dưới vật lý của AURC:** với prevalence 0,825, xếp hạng hoàn hảo cho AURC = 0,825 − 0,175·ln(1/0,175) ≈ 0,520 (khớp số 0,52 sau tie fix); xếp ngẫu nhiên = 0,825; B5 logistic 0,644, B5c 0,638 ⇒ B5 lấy được ≈ 59% khoảng cải thiện có thể.
- **Điểm hòa vốn chi phí của ACCEPT** (từ số tổng hợp: C_c ảnh tốt ≈ 53,3 s, min ảnh bad ≈ 117,5 s): ACCEPT một lát có tỉ lệ bad b có lời khi b·(λ−1)·117,5 < (1−b)·53,3 ⇒ b* ≈ 31% (λ = 2); λ = 1,5 → 48%; λ = 3 → 18%; λ = 1 → 100% (vì lúc đó always-ACCEPT hòa oracle, như comment ở [cost_profiles.yaml:7-9](../../configs/cost_profiles.yaml)). Với lát 2% (b = 23%), lời ≈ 0,77·53,3 − 0,23·117,5 ≈ 14 s/ảnh được ACCEPT ⇒ ≈ 0,28 s/ảnh toàn tập (0,26%); lát 5% (b = 32%) ≈ hòa. Giả định: chi phí trong lát giống trung bình toàn tập (thực tế lát p_bad thấp là ảnh ít vật nên cả hai số đều nhỏ hơn; tỉ lệ có thể giữ).
- **Định nghĩa có quá chặt so với QA thực?** `severe_or_effort` là chuẩn *mỗi ảnh phải gần như xong* (E ≤ 0,2 nghĩa là công sửa còn lại ≤ 20% công vẽ lại, cộng 0 lỗi severe). Với recall pre-label 0,46, phần lớn ảnh vượt chuẩn này — đây là phát hiện đúng về chất lượng pre-label, không phải lỗi. Nhưng QA thực tế thường đo theo tỉ lệ lỗi **mức object/lô**, không đòi mỗi ảnh sạch; một ảnh 20 vật có 1 lỗi severe là "bad" 100% ở mức ảnh nhưng chỉ 5% lỗi ở mức object. Chuẩn per-image + Clopper-Pearson 5% vì vậy là lựa chọn thiết kế khắt khe nhất có thể, nên ACCEPT bị chặn bởi thiết kế nhiều hơn là bởi kinh tế.
- Hệ quả quan trọng: đổi định nghĩa bad (13.652 → 5.263) làm **giảm trần tiết kiệm của oracle** (V3 ba nhánh: oracle 103,25 so với 124,82 = 17,3% trên final_test với target cũ; nay 8,8% trên calibration) — tức đã có một nửa "tiết kiệm lý thuyết" cũ là ảo (ACCEPT ảnh High miễn phí).

### Gaps
- Không có tỉ lệ `bad_any` và `bad_severe` riêng trên calibration trong báo cáo (chỉ suy được severe ≈ 54% bad từ 13.652/29.861 trên toàn 4 tập).
- Không có số đo tỉ lệ lỗi mức object của các ảnh oracle-ACCEPT hoặc của lát p_bad thấp nhất (cần để đánh giá batch-QC).
- Không tìm/kiểm chứng tài liệu ngoài về chuẩn AQL/QA lô trong gán nhãn (chưa search web trong lượt này) — nhận định "QA thực đo theo object/lô" là suy luận, cần nguồn.

## Câu hỏi 3: Giới hạn chất lượng estimator — estimator hoàn hảo có giúp không?

### Takeaway
Có, nhưng chỉ qua ACCEPT: estimator hoàn hảo + cho phép ACCEPT → tiết kiệm tối đa 8,8% (9,3 s/ảnh); với MANUAL thì gần như không (trần ≈ 0,01–0,1%). Ở AUROC 0,83 (hiện tại), ngay cả khi bỏ cổng an toàn và chọn ngưỡng tối ưu chi phí, mô phỏng binormal chỉ cho ≈ 0,5% (thực tế còn kém hơn vì đuôi thấp của estimator tệ hơn binormal); để đạt ≥ 5% cần AUROC ≈ 0,97–0,99.

### Cited Findings
- B5 estimator_val: MAE E 0,099, Spearman 0,61, AUROC bad 0,828, critical_miss 0,842; B4–B7 MAE E đều 0,099 — [kasdie report §4.4](../../reports/Báo%20cáo%20tiến%20độ%20-%20kasdie.md).
- E dự đoán bị co: SD 0,112 so với 0,169; ảnh E thật > 0,6 chỉ được đoán TB 0,50 — [kasdie report §7.2](../../reports/Báo%20cáo%20tiến%20độ%20-%20kasdie.md).
- Đặc trưng mạnh nhất là YOLO tự đánh giá; dự đoán số vật sót Spearman 0,65; "đây là nguyên nhân ACCEPT không đạt mức an toàn" — [kasdie report §7.1](../../reports/Báo%20cáo%20tiến%20độ%20-%20kasdie.md).
- Mọi nỗ lực thêm tín hiệu đều ≈ 0 với bad: openjev 4B đọc ảnh (+0,0001 AUROC), 0.8B LoRA đọc state card (≈ 0), DINOv3 B6/B7 (≈ 0), re-score ứng viên (−0,002); chỉ B5c context cải thiện có ý nghĩa: AUROC bad 0,829 → 0,837, critical_miss 0,861 → 0,897 — [kasdie report, nhật ký 09:00–15:21](../../reports/Báo%20cáo%20tiến%20độ%20-%20kasdie.md).
- Ngưỡng pre-label 0,15–0,35: ACCEPT không qua cận ở mọi ngưỡng; 0,20 rẻ hơn 1,8 s/ảnh (1,7%) nhờ pre-label tốt hơn, không nhờ router — [kasdie report §7.6](../../reports/Báo%20cáo%20tiến%20độ%20-%20kasdie.md).
- Dự đoán chi phí khá tốt: C_c dự đoán TB 107,0 vs thật 106,3 (r = 0,82); C_m r = 0,91 — [kasdie report 19:09](../../reports/Báo%20cáo%20tiến%20độ%20-%20kasdie.md). V3: Spearman Δ 0,940 — [EXPERIMENT_REPORT_V3.md:26](../../EXPERIMENT_REPORT_V3.md).

### Inferences
- **Mô phỏng binormal** (prevalence 0,825; C_c tốt 53,3 s, min bad 117,5 s; λ = 2; ngưỡng tối ưu chi phí, không cổng rủi ro) — script `econ.py`:

  | AUROC bad | bad ở 2% thấp nhất | bad ở 5% | Tiết kiệm tối đa vs luôn CORRECTION | Coverage tại ngưỡng đó | Coverage khi rủi ro ≤ 5% |
  |---|---|---|---|---|---|
  | 0,83 | 16% (thực đo 23%) | 26% (thực đo 32%) | 0,57 s (0,5%) | 2,9% | 0,1% |
  | 0,90 | 5% | 11% | 1,9 s (1,8%) | 7,4% | 2,2% |
  | 0,95 | 1% | 3% | 3,8 s (3,5%) | 10,7% | 6,9% |
  | 0,99 | 0% | 0% | 6,8 s (6,4%) | 15,2% | 15,1% |
  | 1,00 | 0% | 0% | 9,3 s (8,7%) | 17,4% | 18,3% |

  Đuôi thực tế (23% ở 2%) tệ hơn binormal (16%), nên trần thực với B5 ≤ 0,5%.
- Phần sai của MAE E/co về giữa ảnh hưởng τ_manual và mức Low/Medium/High, nhưng không ảnh hưởng chi phí đáng kể vì quyết định CORRECTION/MANUAL gần như luôn đúng (Δ dự đoán dương ở > 99% ảnh, khớp oracle).
- Kết luận: estimator **là** nút thắt của ACCEPT, nhưng ngay cả estimator hoàn hảo chỉ mở được 8,8% — và chỉ khi cổng ACCEPT cho phép; với MANUAL thì estimator tốt hơn không mua được gì.

### Gaps
- Không có đường chi phí–coverage thực (chi phí theo ngưỡng p_bad khi bỏ cổng) trên calibration; bảng trên là mô phỏng binormal với chi phí trung bình, cần chạy lại `policy_replay`/risk_coverage với chi phí theo lát.

## Câu hỏi 4: Dữ liệu huấn luyện có "sai từ đầu" không? (lỗi dữ liệu vs giả định thiết kế vs phát hiện thật)

### Takeaway
Không tìm thấy lỗi code trong chuỗi target (matching, chi phí, split). Vấn đề nằm ở **giả định thiết kế**: (a) giây mô phỏng chưa từng được hiệu chuẩn với thời gian người thật; delete/resize/relabel là giả định; (b) GT BDD được coi là chân lý tuyệt đối; (c) detector fine-tune cùng miền nên lỗi pre-label "dễ" hơn triển khai thật; (d) target V3/v4 ban đầu có hai lỗi định nghĩa (keep_iou 0,85; bad = severe cho ACCEPT miễn phí ảnh High) — đã sửa ở retake. Riêng kết quả "0% tiết kiệm" của V3 là **tất yếu theo thiết kế** (hai nhánh, không ACCEPT), không phải do dữ liệu sai.

### Cited Findings
- **Split/leakage:** official val → final_test; group = tiền tố tên file (chuyến quay) + file trùng sha256 không bao giờ vượt split; ảnh train chạm nhóm final_test bị loại; phân tầng theo thời tiết × giờ × cảnh × mật độ; sha256 split được khóa — [src/alce/data/splits.py:1-11](../../src/alce/data/splits.py); [configs/dataset.yaml (splits, expected_split_sha256)](../../configs/dataset.yaml). Số ảnh: 45.011 detector_train, 4.987 detector_val, 11.963 estimator_train, 3.972 estimator_val, 3.926 calibration, 10.000 final_test — [EXPERIMENT_REPORT_V3.md:5](../../EXPERIMENT_REPORT_V3.md). Đặc trưng không đọc GT — [repo_audit.md:136](../Kế%20hoạch%20retake%20ALCE/repo_audit.md). Tune trên estimator_val, hiệu chuẩn trên calibration, final_test chưa chạy — [kasdie report §9](../../reports/Báo%20cáo%20tiến%20độ%20-%20kasdie.md).
- **Detector:** YOLO26s fine-tune trên detector_train BDD, checkpoint chọn trên detector_val, mAP50 0,532, P 0,68/R 0,46 ở ngưỡng 0,25 — [configs/detector.yaml:1-25](../../configs/detector.yaml). "Detector yếu (YOLO chưa fine-tune) chưa chạy" — [kasdie report 19:25](../../reports/Báo%20cáo%20tiến%20độ%20-%20kasdie.md).
- **Matching:** Hungarian class-agnostic có cột dummy, min IoU 0,2, phạt sai lớp 0,1, unmatched 0,5 (2×0,5 > cost cặp lớn nhất) — [src/alce/matching/hungarian.py:1-13, 52-57](../../src/alce/matching/hungarian.py); [configs/matching.yaml](../../configs/matching.yaml). keep_iou đổi 0,85 → 0,7 vì 0,85 "nằm ngay trong vùng hai chuyên gia vốn đã lệch nhau" (≈ 0,88 mIoU, Papadopoulos 2017; Russakovsky 2015 thỏa hiệp 0,7) — [reports/Kế hoạch retake ALCE.md:38, 75](../../reports/Kế%20hoạch%20retake%20ALCE.md); [configs/matching.yaml (keep_iou)](../../configs/matching.yaml). Nhóm lớp gần nghĩa [car, truck, bus], [bicycle, motorcycle] (Hoiem 2012, TIDE) — [configs/matching.yaml](../../configs/matching.yaml).
- **GT coi là đúng tuyệt đối:** target là hàm tất định của GT + pre-label + ngưỡng + bảng chi phí; "GT noise in BDD100K, especially missed small boxes, means part of the ADD target is GT error"; KITTI pedestrians có 18–24% box thiếu/sai (REC✓D) — [research_notes/Kế hoạch retake ALCE/framing_and_evaluation.md:35, 87, 92, 129](../Kế%20hoạch%20retake%20ALCE/framing_and_evaluation.md).
- **Giây chưa từng hiệu chuẩn với người thật:** "All weights are assumptions, not measured human times" — [configs/cost_profiles.yaml:1-2](../../configs/cost_profiles.yaml); "Không dùng người thật: mọi thời gian là giây mô phỏng từ GT, không phải thời gian đo" — [CLAUDE.md:3](../../CLAUDE.md); "so với chênh lệch thời gian đo được ở annotator thì hiện chưa có dữ liệu" — [EXPERIMENT_REPORT_V3.md:24](../../EXPERIMENT_REPORT_V3.md); nghiên cứu đo CVAT (2–3 người × 30–50 ảnh) chỉ là đề xuất, cần trưởng nhóm đồng ý — [kasdie report §7.4](../../reports/Báo%20cáo%20tiến%20độ%20-%20kasdie.md).
- **Nguồn hằng số:** base_v1: verify 2 s (Papadopoulos 2016 đo 1,6 s) và add 10 s (Adhikari 2018 đo 10,15 s) "Supported"; delete 1,5 "chỉ bảo vệ được như verify + 1 click"; resize 4 và relabel 2,5 "Not measured anywhere — Assumption"; scan 5 (Su 2012 đo 7,8) — [research_notes/Kế hoạch retake ALCE/annotation_cost_literature.md:19, 91-98](../Kế%20hoạch%20retake%20ALCE/annotation_cost_literature.md). literature_v2 có delete/resize/relabel = "design assumption" — [configs/cost_profiles.yaml (literature_v2 comment)](../../configs/cost_profiles.yaml). Trọng số severity 1,5/1,0/0,3, recheck 0,5 là giả định — [configs/matching.yaml (error_severity_weights)](../../configs/matching.yaml); [annotation_cost_literature.md:231](../Kế%20hoạch%20retake%20ALCE/annotation_cost_literature.md).
- **Không nhất quán profile:** đánh giá chi phí/policy dùng `base_v1` (default_profile), còn E và bad dùng `literature_v2`; commit chuyển routing sang literature_v2 (`e1efa4b`) bị revert ở `a850414` vì "the default cost profile switch made the v4/v5 targets and models refuse to load" — [git show a850414](../../configs/cost_profiles.yaml); [kasdie report 19:09 ("base_v1")](../../reports/Báo%20cáo%20tiến%20độ%20-%20kasdie.md).
- **Các "fix" trong lịch sử:** `8684192` oracle tie fix — chỉ đường tham chiếu AURC ([pipeline.py:2100-2104](../../src/alce/pipeline.py)); `fa3fc52` đổi bad sang `severe_or_effort` (sửa định nghĩa oracle ACCEPT ảnh High); `242fef3` + nhật ký 05:40 sửa `calibrate` ghi đè cột D-LLM (plumbing đánh giá); `6b58763` sửa web ghi đè cột effort; `a850414` revert đổi profile. Không fix nào sửa công thức C_c/C_m hay matching — [git log](../../CLAUDE.md); [kasdie report §3, nhật ký](../../reports/Báo%20cáo%20tiến%20độ%20-%20kasdie.md).
- V3 lịch sử ba nhánh (target cũ): oracle 103,25 vs luôn AI 124,82 (17,3%); V3 hai nhánh: oracle 124,81 (0,0115%) — [EXPERIMENT_REPORT_V3.md:10-19](../../EXPERIMENT_REPORT_V3.md).

### Inferences
- **Phân loại nguyên nhân:**

  | Loại | Mục | Ảnh hưởng tới "≈ 0 tiết kiệm" |
  |---|---|---|
  | Lỗi dữ liệu/code | Không tìm thấy (split, Hungarian, bất biến, công thức đều nhất quán; fix trong lịch sử chỉ ở đường tham chiếu/plumbing) | 0 |
  | Lỗi định nghĩa target (đã sửa) | keep_iou 0,85 thổi phồng RESIZE; bad = severe → oracle ACCEPT 1.037 ảnh High miễn phí | Làm trần oracle cũ (17%) bị thổi phồng; không gây ra 0% |
  | Giả định thiết kế | Công thức tuyến tính, ADD/scan triệt tiêu, không phạt "tìm vật sót"; per-image certification Clopper-Pearson 5%; `severe_or_effort` khắt khe; λ = 2; giây không hiệu chuẩn; GT là chân lý; detector cùng miền | **Chính** |
  | Phát hiện thật | Pre-label fine-tune đã đủ tốt để CORRECTION thắng MANUAL gần như mọi ảnh; YOLO-self features không thấy vật bị sót nên không chứng nhận được ảnh sạch | **Chính** |

- **Xếp hạng nguyên nhân của ≈ 0 tiết kiệm (bằng chứng định lượng):**
  1. *Cổng ACCEPT bị tắt* (per-image risk ≤ 5% không đạt; 2% thấp nhất 23% bad) — vì ACCEPT là nguồn của > 99% trần 8,8%, tắt nó = mất gần toàn bộ. Đây là yếu tố đơn lẻ lớn nhất; nó là tích của (2) và (3).
  2. *Prevalence bad 82,5% do định nghĩa `severe_or_effort` + recall pre-label 0,46* — làm trần ACCEPT chỉ 17,5% ảnh và đẩy đuôi p_bad lên.
  3. *Estimator không thấy vật bị sót* (AUROC bad 0,83; đuôi thấp tệ) — kể cả bỏ cổng, chỉ ≈ 0,3–0,5%.
  4. *Cấu trúc công thức làm MANUAL vô nghĩa* (ADD triệt tiêu, KEEP +8 s) — trần MANUAL ≈ 0,01–0,1%; τ_manual còn làm tệ đi 0,07 s/ảnh.
  5. *Giả định không hiệu chuẩn* — không gây 0% trực tiếp, nhưng nghĩa là mọi con số (kể cả 8,8%) chưa có giá trị ngoại suy sang người thật.
- **Điều gì đổi được kinh tế:**
  - *Profile khác (fast/careful):* không — tỉ lệ hòa vốn 67–75% bất biến; V3 đã cho 0% ở cả 3 profile.
  - *Pre-label nhiễu (verify/delete cao, detector ngoài miền/chưa fine-tune):* có — điểm hòa vốn box thừa giảm 70% → 29% (verify 6) → 14% (verify 8); đây là kịch bản MANUAL có nghĩa, nhưng chưa có kết quả chạy.
  - *Thêm phí "tìm vật sót" vào C_c* (vd. R/recheck như trong E, hoặc add_in_correction > add_manual do automation bias): làm ảnh sót nhiều rẻ hơn khi vẽ lại → τ_manual có cơ sở chi phí; hiện là giả định chưa đo.
  - *Cho phép ACCEPT với mục tiêu chi phí (b* ≈ 31% với λ = 2) hoặc nới rủi ro:* với B5 chỉ mở ≈ 0,3–0,5%; cần AUROC ≳ 0,95 để có ≥ 3,5%.
  - *QC theo lô thay vì chứng nhận từng ảnh:* đổi ràng buộc từ "P(ảnh bad) ≤ 5%" sang tỉ lệ lỗi object/lô (lấy mẫu kiểm tra), cho phép ACCEPT ảnh có lỗi minor; vì ảnh oracle-ACCEPT có C_c ≈ 53 s, mỗi 10% ảnh ACCEPT được ≈ 5 s/ảnh (≈ 5%) trước chi phí rework/lấy mẫu. Đây là hướng duy nhất có thể đưa tiết kiệm lên mức vài % mà không cần estimator gần hoàn hảo — suy luận, chưa có dữ liệu.
  - *Ngưỡng pre-label 0,20:* −1,8 s/ảnh nhưng là cải thiện pre-label, không phải router.

### Gaps
- Chưa có nghiên cứu đo thời gian thật nào; không thể nói 8,8% hay 43,9% có đúng với người gán nhãn không.
- Không có phép đo GT noise riêng của BDD100K (chỉ "mostly clean", nguồn gián tiếp) — phần ADD là lỗi GT chưa định lượng.
- Chưa chạy pipeline với detector chưa fine-tune/ngoài miền, nên không biết MANUAL share khi pre-label kém.
- Không có kết quả `sensitivity` (keep_iou 0,85/0,9; λ 1–3; relabel 2–5,2 s) cho target schema 3.2 trong repo.
