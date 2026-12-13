# Chuẩn học thuật và giải pháp cho router ALCE (ACCEPT / CORRECT / MANUAL)

Phạm vi: các yêu cầu mà tài liệu đã công bố và thực hành đánh giá phổ biến đặt ra để ALCE "đạt chuẩn", cùng các cách khắc phục cụ thể cho router hiện tiết kiệm gần 0. Số liệu hiện tại: router 106.35 s/ảnh, always-CORRECT 106.28, oracle 96.94. Như vậy khoảng cách tới oracle là 9.34 s/ảnh (khoảng 8.8%), và router lấy được khoảng −0.7% khoảng cách đó.

Ghi chú về nguồn: trong phiên này các host arxiv.org/ar5iv, proceedings.mlr.press bị proxy chặn khi fetch, nên phần lớn chi tiết lấy từ snippet tìm kiếm (search engine). Chi tiết nào chưa đối chiếu với toàn văn được đánh dấu [CHƯA KIỂM CHỨNG]. Các nguồn đã có trong `research_notes/Kế hoạch retake ALCE/` (annotation_cost_literature.md, framing_and_evaluation.md) được dẫn lại khi cần, không tìm lại.

---

## 1. Selective prediction / risk control cho auto-accept: đảm bảo nào khả thi khi base rate "bad" = 82.5%?

### Takeaway
Mọi khung (SGR, CRC, LTT, PAC labeling, Conformal Labeling) chỉ certify được rủi ro ≤ ε khi **có một tập con** điểm mà tỉ lệ lỗi thật sự < ε. Với định nghĩa "bad" hiện tại (base rate 82.5%, ngay cả 2% thấp nhất vẫn 23% bad), không phương pháp nào, và không kích thước calibration nào, cho phép ACCEPT ở ε = 5%. Hướng đúng chuẩn là: (a) định nghĩa lại loss/rủi ro gắn với nhiệm vụ (ví dụ lỗi nghiêm trọng hoặc sót người đi bộ quan trọng, không gộp "effort > Low"); (b) báo cáo trung thực "coverage = 0 tại ε = 5%" kèm risk–coverage curve và ε nhỏ nhất đạt được; (c) chuyển sang guarantee cấp dataset (PAC labeling) hoặc cấp lô (acceptance sampling) thay vì cấp từng ảnh.

### Cited Findings
- **SGR (Geifman & El-Yaniv, NeurIPS 2017).** Với rủi ro mục tiêu r* và độ tin δ, SGR binary-search một ngưỡng confidence sao cho P(selective risk > r*) < δ và coverage lớn nhất, dùng chặn đuôi nhị thức (binomial tail) trên mẫu có nhãn. Kết quả ví dụ: top-5 error ImageNet 2% đảm bảo với xác suất 99.9% ở coverage khoảng 60%. — [NeurIPS PDF](https://papers.NeurIPS.cc/paper_files/paper/2017/file/4a8423d5e91fda00bb7e46540e2b0cf1-Paper.pdf); [arXiv 1705.08500](https://arxiv.org/abs/1705.08500) (đã tóm tắt trong framing_and_evaluation.md)
- **Conformal Risk Control (Angelopoulos, Bates, Fisch, Lei, Schuster, ICLR 2024).** CRC mở rộng conformal để kiểm soát kỳ vọng của **loss đơn điệu bất kỳ** (ví dụ FNR) ở mức α. Có chặn dưới α − 2B/(n+1), tức thủ tục chặt đến hệ số 2B/(n+1). Nếu loss không đơn điệu thì thuật toán **không** kiểm soát được rủi ro. Guarantee là **marginal, theo kỳ vọng**, không phải "với xác suất cao". — [arXiv 2208.02814](https://arxiv.org/abs/2208.02814); [ICLR 2024 proceedings](https://proceedings.iclr.cc/paper_files/paper/2024/hash/f3549ef9b5ff520a7e41ff3cc306ab2b-Abstract-Conference.html)
- **Ứng dụng CRC cho object detection** (đường sắt): có tiền lệ dùng conformal prediction và CRC để làm detector "confident" ở mức box. — [arXiv 2304.06052](https://arxiv.org/pdf/2304.06052) [CHƯA KIỂM CHỨNG chi tiết]
- **Learn-then-Test (Angelopoulos, Bates, Candès, Jordan, Lei).** LTT xem calibration là bài toán kiểm định đa giả thuyết: mỗi giá trị ngưỡng λ là một giả thuyết "rủi ro(λ) > α". Thủ tục chọn tập λ kiểm soát rủi ro tùy chọn với guarantee hữu hạn mẫu (cho rủi ro bị chặn) và không cần refit mô hình. Ứng dụng gồm FDR multi-label, IoU trong instance segmentation, và nhiều rủi ro đồng thời. — [arXiv 2110.01052](https://arxiv.org/abs/2110.01052v4); [Stanford GSB](https://www.gsb.stanford.edu/faculty-research/working-papers/learn-then-test-calibrating-predictive-algorithms-achieve-risk). P-value cụ thể (Hoeffding–Bentkus) [CHƯA KIỂM CHỨNG trong lần tìm này].
- **PAC labeling (Candès, Ilyas, Zrnic; ICML 2026, PMLR 306).** Phương pháp trộn nhãn rẻ (AI, crowd, heuristic) với ngân sách nhãn chuyên gia hạn chế. Mục tiêu: dataset có tỉ lệ nhãn sai ≤ ε với xác suất ≥ 1 − α, guarantee phi tiệm cận và distribution-free (dữ liệu coi là cố định). Tiết kiệm nhãn chuyên gia khoảng 14–60% trên GPT labeling, ImageNet, sentiment và AlphaFold. Baseline "AI-only" vi phạm mục tiêu lỗi. Code: github.com/tijana-zrnic/pac-labels. — [arXiv 2506.10908](https://arxiv.org/abs/2506.10908); [PMLR v306](https://proceedings.mlr.press/v306/candes26a.html)
- **Conformal Labeling / Selective labeling with FDR control (arXiv 2510.14581, poster NeurIPS 2026).** Phương pháp xây conformal p-value cho từng nhãn tự động từ một tập calibration nhỏ, rồi dùng Benjamini–Hochberg (có hệ số hiệu chỉnh) để chọn tập con nhãn AI sao cho **false labeling rate / FDR trong tập được chọn** được kiểm soát, distribution-free và hữu hạn mẫu. Thí nghiệm trên ImageNet, ImageNet-V2, MedMCQA, MMLU. Bài này phân biệt mình với PAC labeling: PAC kiểm soát lỗi **toàn dataset**, còn Conformal Labeling kiểm soát lỗi **trong tập được auto-accept**. — [NeurIPS 2026 poster](https://neurips.cc/virtual/2026/poster/154352); [arXiv 2510.14581v3](https://arxiv.org/html/2510.14581v3)
- **Báo cáo risk–coverage.** AURC (Geifman, Uziel, El-Yaniv, ICLR 2019) là diện tích dưới đường risk–coverage. — [arXiv 1805.08206](https://www.arxiv.org/abs/1805.08206). Traub et al. (NeurIPS 2024) chỉ ra AURC dựa trên selective risk, khái niệm không phù hợp để gộp qua nhiều ngưỡng. Họ đề xuất **AUGRC** (diện tích dưới generalized risk–coverage), diễn giải trực tiếp là "rủi ro trung bình của lỗi không bị phát hiện" và có cùng chi phí tính toán. AUGRC thay đổi đáng kể thứ hạng các phương pháp trên 5/6 dataset. — [arXiv 2407.01032](https://arxiv.org/abs/2407.01032v2); [NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/047c84ec50bd8ea29349b996fc64af4b-Abstract.html)

### Inferences
- **Không thể certify ở base rate này, độc lập với n.** Với mọi ngưỡng, rủi ro của tập được chọn ≥ tỉ lệ bad thực nghiệm trong tập đó. Tập tốt nhất (2% thấp nhất p_bad) có 23% bad, gấp hơn 4 lần ε = 5%. Mọi upper confidence bound (Clopper–Pearson, Hoeffding, Bentkus) đều > 23% > 5%, nên SGR/LTT/Conformal Labeling đều cho coverage = 0. Đây không phải lỗi phương pháp mà là kết luận đúng, và cần báo cáo đúng như vậy.
- **Calibration size tối thiểu (tự tính, Clopper–Pearson một phía, k = 0 lỗi):** để certify rủi ro ≤ 5% với δ = 0.1 cần ít nhất ⌈ln 0.1 / ln 0.95⌉ = **45** mẫu được ACCEPT trong calibration mà **không có lỗi nào**; với δ = 0.05 cần **59**. Nếu cho phép vài lỗi thì cần hàng trăm mẫu (ví dụ k = 5 cần khoảng 180 mẫu ở δ = 0.1, ước lượng gần đúng). Vì vậy coverage khả thi bị chặn bởi số ảnh "sạch thật" trong calibration. Với base rate good 17.5% thì về nguyên tắc vẫn đủ mẫu, nhưng chỉ khi score tách được nhóm good gần như thuần.
- **Định nghĩa "bad" là nút thắt.** Khi gộp "effort > Low" vào "bad", ACCEPT bị phạt cả với ảnh không có lỗi nghiêm trọng nào. Hướng chuẩn: đặt loss theo nhiệm vụ, ví dụ ℓ = 1[có severe error] hoặc ℓ = số người đi bộ quan trọng bị sót / tổng. Đây là loss đơn điệu theo ngưỡng nên phù hợp CRC. Phần effort thì để cho lớp quyết định CORRECT vs MANUAL. Nếu base rate severe-error thấp hơn nhiều so với 82.5% thì ACCEPT có thể khả thi.
- **CRC kiểm soát kỳ vọng, SGR/LTT kiểm soát với xác suất cao.** Đề cương hứa "error escape ≤ ε" thì cần nói rõ là loại nào. Với n calibration nhỏ (vài nghìn), CRC kém bảo thủ hơn.
- **Báo cáo trung thực khi không đạt:** (1) vẽ risk–coverage curve trên test kèm CI bootstrap; (2) báo cáo ε* nhỏ nhất certify được ở coverage ≥ 5%/10%/20% ("ở coverage 10%, rủi ro certify được là X%"); (3) nêu rõ "ACCEPT không khả thi ở ε = 5%", coi đó là negative result có giá trị; (4) báo cáo AURC/AUGRC để so sánh các score (LightGBM vs confidence C3 vs ObjectLab), vì các chỉ số này không cần ngưỡng.
- **PAC labeling phù hợp hơn với framing của ALCE** ("dataset cuối có ≤ ε% ảnh lỗi"): cho phép chấp nhận một số ảnh lỗi miễn tổng lỗi dataset ≤ ε, rồi dùng uncertainty để chọn ảnh gửi người. Kết quả tiết kiệm 14–60% của họ là trên bài toán classification, không phải detection.

### Gaps
- Chưa đọc được toàn văn PAC labeling để biết họ xử lý thế nào khi base rate lỗi AI cao (> 50%), và kích thước tập expert tối thiểu. (arXiv/PMLR bị chặn.)
- Chưa xác minh dạng p-value (Hoeffding–Bentkus, WSR) mà LTT khuyến nghị.
- Chưa tìm thấy bài nào áp dụng CRC/LTT trực tiếp cho quyết định accept **ở mức ảnh** trong annotation detection.

---

## 2. Chi phí annotation human-in-the-loop: thời gian từng thao tác, pre-annotation, và kiểm chứng mô hình chi phí mô phỏng

### Takeaway
Các con số chuẩn trong tài liệu là: vẽ box khoảng 25–42 s, verify yes/no khoảng 1.8 s (giá trị mô phỏng của Konyushkova), sửa box khoảng 5 s so với vẽ khoảng 10 s, và tỉ lệ fix:verify khoảng 3–4 (CLARIFIER). Tuy nhiên các paper có uy tín đều **đo thật** hoặc ít nhất calibrate tham số từ user study. Pre-annotation tiết kiệm khoảng 23–53% thời gian ở một số nghiên cứu nhưng gây **anchoring**: người duyệt chấp nhận gợi ý sai nhiều hơn, nhất là khi việc sửa tốn công. Vì vậy cost model mô phỏng của ALCE phải được validate bằng pilot timing thật và có planted errors để đo catch rate.

### Cited Findings
- **Vẽ box:** giao thức ILSVRC khoảng 30 s/box (Konyushkova trích). — [arXiv 1712.08087](https://arxiv.org/pdf/1712.08087). Theo Papadopoulos 2017 (extreme clicking): 34.5 s/box (25.5 s vẽ + 9.0 s verify), median 55 s khi tính cả box bị loại phải vẽ lại; extreme clicking 7 s/box. — [arXiv 1708.02750](https://arxiv.org/pdf/1708.02750) (trích từ annotation_cost_literature.md). Papadopoulos 2016 dùng baseline 42 s/box MTurk và cho thấy annotation chỉ bằng verify giảm thời gian 6–9×. — [CVF CVPR 2016](https://openaccess.thecvf.com/content_cvpr_2016/html/Papadopoulos_We_Dont_Need_CVPR_2016_paper.html)
- **Konyushkova et al. CVPR 2018 (IAD):** dùng **người dùng mô phỏng**: verify mất t_V = 1.8 s (trích [34] = Papadopoulos 2016), vẽ thủ công t_M = 25.5 s, extreme clicking t_X = 7 s. Người mô phỏng chấp nhận proposal một cách tất định nếu IoU ≥ α. Một chuỗi verify dài có thể chậm hơn vẽ. IAD nhanh hơn chỉ vẽ, nhanh hơn chỉ verify, và nhanh hơn mọi tổ hợp cố định trong đa số kịch bản. — [arXiv 1712.08087](https://arxiv.org/abs/1712.08087v1); [Google Research](https://research.google/pubs/learning-intelligent-dialogs-for-bounding-box-annotation/)
- **CLARIFIER (arXiv 2306.01277, 2023):** human study trên 4 dataset đo chi phí sửa nhãn gợi ý sai (c_a) so với chi phí verify nhãn gợi ý đúng (c_v), được **c_a : c_v ≈ 3–4**. Khung gồm active learning cho mẫu khó, label suggestion cho mẫu trung bình, và auto-label cho mẫu dễ, confident. Đánh giá trên classification (CIFAR-100, CUB, Stanford Dogs), không có detection. — [arXiv 2306.01277](https://arxiv.org/pdf/2306.01277)
- **Adhikari 2018:** sửa một box 5.20 s so với vẽ 10.15 s (tỉ lệ khoảng 0.51). Fluid Annotation nhanh hơn LabelMe 3×. — [arXiv 1807.03142](https://arxiv.org/pdf/1807.03142); [arXiv 1806.07527](https://arxiv.org/abs/1806.07527v5) (từ annotation_cost_literature.md)
- **Yao et al. CVPR 2012:** cost model được fit từ user study: sửa FN mất khoảng 2× thời gian sửa FP. Hệ thống dự đoán chi phí annotation của từng ảnh chưa gán nhãn, đúng ý tưởng gốc của ALCE. — [CVPR 2012 PDF](https://projet.liris.cnrs.fr/imagine/pub/proceedings/CVPR2012/data/papers/410_P3B-43.pdf)
- **Settles, Craven, Friedland 2008:** chi phí thật biến thiên lớn giữa các instance, và giả định chi phí đều có thể gây hiểu sai. — [academia.edu](https://www.academia.edu/111147939/Active_Learning_with_Real_Annotation_Costs)
- **Gutiérrez et al. (pre-annotation video, các phiên bản 2025–2026):** v1 báo cáo giảm 35% thời gian cho 70% annotator. Bản 2026 dùng A/B counterbalanced với 18 annotator, có telemetry giao diện. Bản ICML 2026 với 180 session cho thấy thời gian trung bình giảm từ 190.44 s xuống 146.42 s (−23.11%), 72% annotator nhanh hơn, và cảnh báo pre-annotation có thể **làm sụp bất đồng** giữa các annotator. Lưu ý: đây là video temporal labeling, không phải box. Con số khác nhau giữa các phiên bản. — [arXiv 2510.21798](https://arxiv.org/abs/2510.21798v1); [ICML 2026](https://icml.cc/virtual/2026/75673)
- **Tenckhoff et al. 2025:** nền tảng bán tự động cho box giảm thời gian đến 53% so với thủ công, và tăng dần qua các vòng khi model tốt lên. — [arXiv 2411.19835](https://arxiv.org/pdf/2411.19835) [CHƯA KIỂM CHỨNG con số trong toàn văn]
- **Beck, Eckman, Kern, Kreuter, "Bias in the Loop" (arXiv 2509.08514, 2025):** thí nghiệm ngẫu nhiên với 2,784 người. Khi **bắt buộc nhập giá trị sửa** để flag lỗi AI, người tham gia sửa ít hơn và chấp nhận gợi ý sai nhiều hơn. Bonus tài chính và độ chính xác của vài gợi ý đầu không ảnh hưởng đáng kể. Thái độ với AI là yếu tố dự báo mạnh nhất: người hoài nghi bắt lỗi tốt hơn, người ưa tự động hóa chấp nhận gợi ý sai nhiều hơn. Chỉ số đánh giá: accuracy, correction activity, overcorrection, undercorrection. — [arXiv 2509.08514](https://arxiv.org/abs/2509.08514v1); [luận án Beck, LMU](https://edoc.ub.uni-muenchen.de/36241/)
- **Sbeyti et al. 2026 (KIT, arXiv 2605.12303, đang review):** hiển thị **uncertainty định vị theo từng cạnh box** bằng màu (xanh = chắc, đỏ = không chắc). User study với 120 người: nhóm có cue đạt chất lượng nhãn cao hơn **và** nhanh hơn. Xác suất sửa box tăng theo uncertainty, trong khi nhóm baseline lại sửa nhiều các box ít uncertainty. — [arXiv 2605.12303](https://arxiv.org/pdf/2605.12303); [project MUHA](https://mos-ks.github.io/MUHA/)

### Inferences
- **Cost model ALCE nên có các tham số tối thiểu sau, mỗi tham số lấy từ pilot:** t_verify_image (nhìn và chấp nhận cả ảnh), t_verify_box, t_adjust_box, t_delete, t_relabel, t_draw_box, và overhead mỗi ảnh. Các prior từ tài liệu (1.8 / 5.2 / 25–35 s, fix:verify 3–4) chỉ dùng làm điểm khởi đầu và để làm sensitivity analysis.
- **Validate mô phỏng với timing thật (theo thực hành trong tài liệu):** Yao 2012 fit cost model từ user study rồi mới tối ưu; Papadopoulos/Fluid Annotation báo cáo thời gian đo thật. Đề xuất cho pilot khoảng 300 ảnh:
  - log thời gian từng thao tác trong CVAT;
  - fit mô hình hồi quy thời gian = Σ (số thao tác × hệ số) + overhead, với **random effect theo annotator** (mixed-effects; Gutiérrez dùng thiết kế counterbalanced A/B nên cần tính đến biến thiên giữa annotator);
  - báo cáo tương quan (Spearman) giữa chi phí mô phỏng và chi phí thật cho từng ảnh, và sai số trung bình;
  - chạy lại so sánh router vs baseline bằng **chi phí thật** trên pilot.
  Đây là suy luận từ thực hành; chưa tìm được hướng dẫn chuẩn về cỡ mẫu.
- **Anchoring làm sai lệch giả định "CORRECT bắt hết lỗi".** Beck 2025 cho thấy khi sửa tốn công thì người ta chấp nhận sai nhiều hơn. Do đó planted-error / catch-rate (như kế hoạch) là bắt buộc để chi phí CORRECT phản ánh cả lỗi lọt.
- **Hệ quả cho savings:** nếu verify một ảnh tốt mất khoảng 1.8–5 s so với chi phí CORRECT trung bình khoảng 106 s, thì ACCEPT chỉ tiết kiệm phần "nhìn và kiểm tra" trên một số ít ảnh. Nguồn tiết kiệm lớn hơn nhiều nằm ở việc chọn MANUAL so với CORRECT đúng lúc (Konyushkova: chuỗi verify dài chậm hơn vẽ) và ở việc giảm thời gian bên trong CORRECT (box-level cue, Sbeyti 2026).

### Gaps
- Chưa tìm được hướng dẫn chuẩn về cỡ mẫu cho pilot timing. Cần tính bằng power analysis trên phương sai thời gian trong pilot nhỏ.
- Chưa có con số đo thật cho thao tác delete/relabel trên dữ liệu driving (BDD).
- Bản Gutiérrez 2025 dạng ảnh/box mà đề bài nhắc tới không tìm thấy; chỉ có nghiên cứu video.

---

## 3. Hệ thống và baseline tương đương: các bài báo cáo chỉ số gì, thế nào là "win có ý nghĩa"

### Takeaway
Các bài tương đương báo cáo **thời gian (hoặc chi phí) tổng để đạt cùng chất lượng**, so với các chính sách cố định (chỉ vẽ, chỉ verify, tổ hợp cố định) và oracle. Bài về label-error detection báo cáo precision/recall/AP theo loại lỗi (thường dùng lỗi tiêm vào). "Win có ý nghĩa" là thắng **mọi** chính sách cố định, kể cả baseline đơn giản (always-CORRECT, ngưỡng confidence), có CI không chứa 0, và trên nhiều kịch bản chi phí. ALCE hiện chưa thắng always-CORRECT.

### Cited Findings
- **Konyushkova CVPR 2018:** so IAD với verify-only, draw-only và mọi tổ hợp cố định; chỉ số là thời gian annotation để đạt box chất lượng. Kết quả: thắng tất cả trong đa số kịch bản. — [arXiv 1712.08087](https://arxiv.org/abs/1712.08087v1)
- **Russakovsky CVPR 2015 (Best of Both Worlds):** MDP kết hợp nhiều model CV và nhiều loại input người, với ràng buộc precision / utility / human cost. — [CVF](https://openaccess.thecvf.com/content_cvpr_2015/html/Russakovsky_Best_of_Both_2015_CVPR_paper.html)
- **CLARIFIER:** phân tầng hard / intermediate / easy, và báo cáo accuracy tăng ở cùng ngân sách (tăng đến 3% trên CIFAR-100, 5% trên CUB/Dogs). — [arXiv 2306.01277](https://arxiv.org/pdf/2306.01277)
- **ObjectLab (Tkachenko, Thyagarajan, Mueller, 2023):** score chất lượng nhãn cho từng ảnh, nhắm vào box bị bỏ sót, box lệch vị trí và sai lớp. Thắng các score khác về precision/recall trên COCO và SYNTHIA-AL; baseline chính là per-image mAP. Đã tích hợp trong cleanlab. — [arXiv 2309.00832](https://arxiv.org/abs/2309.00832); [cleanlab blog](https://cleanlab.ai/blog/learn/object-detection/). Một benchmark 2026 cho thấy lợi thế của ObjectLab phụ thuộc dataset (dẫn trên COCO, thua baseline đơn giản trên KITTI). — [arXiv 2609.21822](https://arxiv.org/pdf/2609.21822) [CHƯA KIỂM CHỨNG, chỉ có snippet]
- **Schubert et al. WACV 2024 (loss inspection):** tiêm 4 loại lỗi (drop, flip, shift, spurious) rồi xếp hạng instance theo tổng loss classification và regression của cả hai stage. Đây là phương pháp duy nhất trong các baseline phát hiện hiệu quả cả 4 loại. Trên dataset thật, precision đạt đến 71.5%. — [CVF WACV 2024](https://openaccess.thecvf.com/content/WACV2024/html/Schubert_Identifying_Label_Errors_in_Object_Detection_Datasets_by_Loss_Inspection_WACV_2024_paper.html)
- **REC✓D (Penquitt et al. 2025):** khung sửa lỗi bán tự động bằng microtask của người để xác nhận box do detector đề xuất. Trên KITTI pedestrian: ít nhất 24% box bị thiếu hoặc không chính xác (18% ở bản sau). Kết hợp với label-error detection, khung này khôi phục hàng trăm lỗi với ít công người hơn nhiều so với gán nhãn lại từ đầu. — [arXiv 2508.06556](https://arxiv.org/html/2508.06556v2)
- **Learning to defer (Mao, Mohri, Mohri, Zhong):** NeurIPS 2023 "Two-Stage Learning to Defer with Multiple Experts": predictor đã train cố định, sau đó học hàm deferral; surrogate loss có H-consistency bounds (suy ra Bayes-consistency). Bài ICML 2025 mở rộng sang realizable H-consistency với chi phí dựa trên lỗi. Thiết lập "chuyên gia nhiều mức chi phí" của họ khớp với ACCEPT / CORRECT / MANUAL. — [NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/0b17d256cf1fe1cc084922a8c6b565b7-Abstract.html); [arXiv 2506.20650 (ICML 2025)](https://arxiv.org/abs/2506.20650v2). Mozannar & Sontag ICML 2020 quy L2D về cost-sensitive learning. — [PMLR](https://proceedings.mlr.press/v119/mozannar20b.html)
- **Domino (Eyuboglu et al., ICLR 2022)**, cho phần "data mining / slice discovery": dùng embedding cross-modal (CLIP) để tìm slice lỗi có hệ thống, đánh giá bằng precision@10 trên 1,235 slice setting. Domino tìm ra 36% số setting, hơn phương pháp trước 12 điểm; CLIP hơn BiT khoảng 9 điểm precision@10. — [arXiv 2203.14960](https://arxiv.org/abs/2203.14960); [Stanford AI blog](https://ai.stanford.edu/blog/domino)

### Inferences
- **Bộ baseline tối thiểu để đạt chuẩn:** (1) always-CORRECT, (2) always-MANUAL, (3) random router với cùng tỉ lệ route, (4) C3 = ngưỡng confidence hiệu chỉnh theo lớp (đơn giản nhưng hay mạnh; benchmark 2026 cho thấy baseline score đơn giản có thể thắng ObjectLab), (5) ObjectLab score với cùng quy tắc route, (6) Konyushkova-style "verify nếu P(accept)·t_V + (1−P)(t_V + t_draw) < t_draw" ở mức box, (7) oracle. Báo cáo % oracle gap closed = (C_always-CORR − C_policy) / (C_always-CORR − C_oracle).
- **Cách đóng gói thay thế:** vì LightGBM AUROC 0.84/0.90 là tốt cho **ranking**, có thể đánh giá ALCE như một label-error / hard-example detector (theo khung Schubert / ObjectLab: precision@k, AP trên lỗi tiêm và lỗi thật, theo loại lỗi). Cách này thể hiện "routing is data mining" của mentor, kể cả khi cost-routing không thắng.
- **L2D cho router:** có thể học trực tiếp chính sách 3 lựa chọn bằng cost-sensitive surrogate (Mozannar & Sontag; Mao et al.) thay vì ngưỡng trên p_bad. Đây là bài toán cost-sensitive classification, loss = chi phí của route trên từng ảnh. Lợi ích chỉ có nếu chi phí giữa các route thực sự khác nhau trên tập con nào đó (oracle gap 8.8% cho thấy có, nhưng nhỏ).

### Gaps
- Chưa có bảng kết quả số cụ thể của Konyushkova (bị chặn fetch).
- Chưa tìm được bài nào báo cáo router 3 hành động trên BDD100K để so trực tiếp.

---

## 4. Thiết kế routing thực tế để có tiết kiệm

### Takeaway
Tài liệu và tiêu chuẩn công nghiệp gợi ý bốn đòn bẩy, khả thi hơn certify từng ảnh: (a) **acceptance sampling theo lô** (ISO 2859-1: kiểm một mẫu, chấp nhận hoặc loại cả lô theo AQL); (b) **review nhiều tầng** (quick verify vs full correction, CLARIFIER / Konyushkova); (c) **highlight ở mức box** để giảm thời gian trong CORRECT (Sbeyti 2026); (d) **xếp hạng theo ngân sách** (review top-k% theo score, đo lỗi lọt theo k), gắn với PAC labeling / Conformal Labeling.

### Cited Findings
- **ISO 2859-1 (bản 2026, Edition 3; bản trước 1999):** hệ thống acceptance sampling plan cho kiểm tra theo thuộc tính. Gồm sample size code letter, inspection level, plan đơn / kép / đa, và switching rules (normal / tightened / reduced) theo dõi kết quả qua thời gian. Cỡ lô, inspection level và AQL xác định code letter, từ đó suy ra cỡ mẫu và số chấp nhận / loại. ISO 2859-0 là phần hướng dẫn có ví dụ. — [ISO 2859-1 preview (ANSI)](https://webstore.ansi.org/preview-pages/ISO/preview_ISO+2859-1-2026.pdf); [iTeh ISO 2859-1:1999](https://standards.iteh.ai/catalog/standards/iso/15ffc59c-9f33-46dc-8518-f4163282a638/iso-2859-1-1999). Bảng số cụ thể [CHƯA KIỂM CHỨNG, không có trong kết quả tìm].
- **Nhiều tầng:** CLARIFIER chia hard → active learning / gán nhãn đầy đủ, intermediate → label suggestion (verify / fix), easy → auto-label. — [arXiv 2306.01277](https://arxiv.org/pdf/2306.01277). Konyushkova: verify chỉ đáng làm khi chi phí kỳ vọng (gồm cả trường hợp verify thất bại rồi phải vẽ) < t_draw. — [arXiv 1712.08087](https://arxiv.org/pdf/1712.08087)
- **Box-level highlighting:** cue uncertainty theo cạnh box làm tăng chất lượng **và** giảm thời gian (120 người). — [arXiv 2605.12303](https://arxiv.org/pdf/2605.12303)
- **Gánh nặng sửa → anchoring:** yêu cầu nhập giá trị sửa làm tăng tỉ lệ chấp nhận gợi ý sai. — [arXiv 2509.08514](https://arxiv.org/abs/2509.08514v1)
- **Guarantee cấp dataset hoặc cấp tập được chọn:** PAC labeling ([arXiv 2506.10908](https://arxiv.org/abs/2506.10908)); Conformal Labeling với FDR ([arXiv 2510.14581](https://arxiv.org/html/2510.14581v3)).

### Inferences
- **Acceptance sampling thay cho certify từng ảnh.** Chia ảnh có p_bad thấp nhất thành lô; trong mỗi lô kiểm n ảnh ngẫu nhiên; nếu số ảnh lỗi ≤ c thì chấp nhận phần còn lại, nếu không thì đưa cả lô về CORRECT. Guarantee mang tính quy trình (OC curve), không phải per-image. **Nhưng** với tỉ lệ lỗi 23% ở lô tốt nhất và AQL 5%, gần như mọi lô sẽ bị loại. Acceptance sampling chỉ có ích sau khi định nghĩa lại "bad" theo lỗi nghiêm trọng (mục 1).
- **Tầng "quick review" là nguồn tiết kiệm thực tế nhất.** Thay ACCEPT (không ai nhìn) bằng QUICK-VERIFY (nhìn ảnh vài giây, bấm OK hoặc chuyển sang CORRECT). Chi phí = t_quick + P(bad) · C_correct. Hành động này luôn an toàn hơn ACCEPT và rẻ hơn CORRECT khi P(bad) đủ thấp và t_quick nhỏ. Cần catch rate của quick review từ planted errors.
- **Highlight box rủi ro trong CORRECT:** nếu LightGBM hoặc feature cấp box chỉ ra box hay vùng nghi lỗi, có thể giảm thời gian bên trong CORRECT mà không cần quyết định accept/reject cả ảnh. Đây là cách tiết kiệm không bị chặn bởi base rate 82.5%. Phải đo bằng timing thật (như Sbeyti).
- **Xếp hạng theo ngân sách:** báo cáo đường "fraction of severe errors caught vs % ảnh được review" (recall@budget) và so với random / confidence-C3. Đây là chỉ số mà AUROC 0.90 cho critical missed pedestrian có thể thắng rõ, kể cả khi tổng cost không giảm.
- **Sắp xếp lại hàng đợi:** review ảnh có p_bad cao trước giúp, với ngân sách cố định, bắt được nhiều lỗi hơn; hoặc ở cùng ngân sách, chất lượng dataset tốt hơn. Đây là "giá trị" có thể chứng minh bằng đường cong trên.

### Gaps
- Không truy cập được bảng code letter / AQL của ISO 2859-1. Có thể thay bằng tính OC curve nhị thức trực tiếp.
- Không tìm thấy nghiên cứu nào áp dụng ISO 2859 cho data labeling.

---

## 5. Giao thức đánh giá "đạt chuẩn" cho luận văn / bài báo

### Takeaway
Chuẩn thực hành: test held-out chỉ chạy một lần; CI bằng (paired) bootstrap hoặc kiểm định có ý nghĩa; báo cáo phương sai theo seed và theo lần chia dữ liệu; nhiều baseline kể cả baseline tầm thường và oracle; % oracle gap closed; sensitivity analysis cho các hằng số chi phí; và báo cáo negative result rõ ràng.

### Cited Findings
- **Dror et al. ACL 2018 (Hitchhiker's Guide):** khảo sát các bài ACL/TACL 2017 cho thấy kiểm định ý nghĩa thống kê thường bị bỏ qua hoặc dùng sai. Bài đề xuất quy trình chọn test (bao gồm bootstrap / permutation). — [ACL Anthology P18-1128](https://aclanthology.org/P18-1128/)
- **Bouthillier et al. MLSys 2021:** phương sai do lấy mẫu dữ liệu, khởi tạo và lựa chọn hyperparameter ảnh hưởng đáng kể đến kết quả. Không nên kết luận A > B chỉ dựa trên điểm trung bình. Việc randomize thêm nhiều nguồn biến thiên giúp ước lượng tốt hơn với chi phí thấp hơn 51×. — [arXiv 2103.03098](https://arxiv.org/abs/2103.03098); [MLSys 2021](https://proceedings.mlsys.org/paper_files/paper/2021/hash/0184b0cd3cfb185989f858a1d9f5c1eb-Abstract.html)
- **Traub et al. NeurIPS 2024:** dùng chỉ số không phụ thuộc ngưỡng (AUGRC) và đánh giá nhiều ngưỡng; AURC có thể đổi thứ hạng sai. — [arXiv 2407.01032](https://arxiv.org/abs/2407.01032v2)
- **Settles 2008; Yao 2012:** chi phí phải đo thật hoặc calibrate từ user study; chi phí giả định đều gây hiểu sai. — [academia.edu](https://www.academia.edu/111147939/Active_Learning_with_Real_Annotation_Costs); [CVPR 2012](https://projet.liris.cnrs.fr/imagine/pub/proceedings/CVPR2012/data/papers/410_P3B-43.pdf)
- **Planted / injected errors là giao thức chuẩn trong label-error detection** (Schubert WACV 2024 tiêm drop / flip / shift / spurious). — [CVF WACV 2024](https://openaccess.thecvf.com/content/WACV2024/html/Schubert_Identifying_Label_Errors_in_Object_Detection_Datasets_by_Loss_Inspection_WACV_2024_paper.html)
- **Ground truth không hoàn hảo:** KITTI pedestrian có 18–24% box thiếu hoặc sai, nên gold set cần double annotation và adjudication. — [arXiv 2508.06556](https://arxiv.org/html/2508.06556v2)

### Inferences (checklist đề xuất cho ALCE)
1. **Khóa split:** train / calib / test; final_test = BDD val chính thức, chỉ chạy **một lần** sau khi đóng băng mọi lựa chọn (ngưỡng, feature, cost constants). Ghi lại commit hash.
2. **Paired bootstrap trên ảnh** (≥ 1,000 lần, resample cùng tập ảnh cho mọi policy) để có CI cho Δcost = C_policy − C_always-CORR và cho % oracle gap closed. Với Δ hiện tại +0.07 s/ảnh, gần như chắc chắn CI chứa 0. Báo cáo là "không khác biệt có ý nghĩa", không phải "thua".
3. **Nhiều seed LightGBM** và nhiều lần chia calib/train (theo Bouthillier) → báo cáo mean ± sd.
4. **Baseline:** always-CORR, always-MANUAL, random-matched, C3, ObjectLab, Konyushkova-rule, oracle (xem mục 3).
5. **Chỉ số:** expected cost (s/ảnh), % oracle gap closed, error escape rate của dataset cuối, risk–coverage curve + AUGRC/AURC cho ACCEPT, recall@budget cho lỗi nghiêm trọng, AUROC/AUPRC (AUPRC quan trọng vì base rate lệch).
6. **Sensitivity analysis:** quét t_draw ∈ [10, 42] s, t_verify ∈ [1.8, 10] s, tỉ lệ fix:verify ∈ [2, 4], hệ số phạt lỗi lọt λ. Vẽ heatmap "router thắng hay thua always-CORR" theo các tham số. Nếu router chỉ thắng ở một vùng hẹp thì phải nói rõ.
7. **Kiểm chứng cost model:** pilot CVAT khoảng 300 ảnh, mô hình mixed-effects (annotator là random effect), báo cáo Spearman giữa chi phí mô phỏng và chi phí thật, rồi chạy lại bảng kết quả bằng chi phí thật.
8. **Gold set** 300 ảnh double-annotate + adjudicate, báo cáo inter-annotator agreement (KαLOS như kế hoạch); planted errors để đo catch rate của CORRECT / quick-verify.
9. **Negative results:** viết rõ "ACCEPT không certify được ở ε = 5% với định nghĩa bad hiện tại; ε* nhỏ nhất ở coverage 10% là X%". Nêu nguyên nhân (base rate 82.5%, định nghĩa gộp effort) và hướng khắc phục. Đây là kết luận có giá trị, không cần che giấu.

### Gaps
- Không tìm được chuẩn cụ thể (cỡ mẫu, test) cho validate cost model mô phỏng so với thời gian thật. Phần mixed-effects là suy luận từ thực hành thống kê chung, không có nguồn riêng cho annotation detection.
- Chưa có nguồn chính thức về quy định luận văn ở trường tại Việt Nam; checklist dựa trên thực hành hội nghị ML/CV.
