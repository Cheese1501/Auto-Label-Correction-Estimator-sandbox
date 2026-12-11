# Judge VLM tự fine-tune thay Jev (jev-1.14.0): openjev, chọn backbone, công thức huấn luyện, tài liệu

Ghi chú phương pháp (11/12/2026): trong phiên nghiên cứu này **huggingface.co, arxiv.org, pirateface.co, dev.classmethod.jp bị chặn mạng** (cả `curl` lẫn WebFetch). Vì vậy KHÔNG đọc trực tiếp được model card openjev, config.json, dataset card hay toàn văn paper. Các dữ kiện dưới đây lấy từ: (a) đoạn trích của công cụ tìm kiếm trỏ về đúng trang Hugging Face/arXiv gốc, (b) README GitHub đọc được (github.com truy cập được). Mọi con số lấy từ đoạn trích cần kiểm lại trên trang gốc khi mở được mạng. Mục nào chỉ dựa trên hiểu biết nền (không có nguồn trong phiên) được đánh dấu **[CHƯA KIỂM CHỨNG]** và đưa vào Gaps. Không dữ liệu dự án nào được gửi đi.

## 1. openjev là gì (AlexWortega/openjev)

### Takeaway
openjev **không phải VLM sinh văn bản**: đó là Qwen3.5-4B fine-tune thành **cross-encoder NLI 3 lớp** (contradiction / entailment / neutral) với đầu phân loại tuyến tính, giấy phép MIT, có bản 4B/2B/0.8B; ảnh được đưa vào phần premise qua token thị giác của Qwen3.5. Nó tái tạo đúng "kiểu" Jev (trả xác suất cho câu hỏi có đáp án định sẵn), nên hợp làm judge chấm điểm/xác suất hơn là judge sinh lời bình từng box.

### Cited Findings
- Model là "text-classification model (qwen3_5 architecture), a fine-tune of Qwen/Qwen3.5-4B"; backbone 32 lớp, trộn linear attention và full attention — [HF model card (qua trích dẫn tìm kiếm)](https://huggingface.co/AlexWortega/openjev)
- Kiến trúc: "Qwen3.5 text backbone with a linear score head over the last non-pad token's hidden state", 3 nhãn: 0 = contradiction, 1 = entailment, 2 = neutral — [README.md @4b5f9a6](https://huggingface.co/AlexWortega/openjev/blob/4b5f9a67fa2ebe77466bce0656ce350effc3148c/README.md); [modeling_openjev.py](https://huggingface.co/AlexWortega/openjev/blob/4b5f9a67fa2ebe77466bce0656ce350effc3148c/modeling_openjev.py)
- "The model never generates text. It scores statements and the argmax entailment is the answer." (bản tái tạo độc lập, chạy openjev chơi Doom) — [GitHub mikesmullin/openjev](https://github.com/mikesmullin/openjev)
- Checkpoint v5: 4B · 2B · 0.8B · demo Space; có thêm "Bigger jev" dùng backbone Qwen3.5-35B-A3B (MoE) — [HF model card](https://huggingface.co/AlexWortega/openjev); commit tài liệu bản 0.8B "v2s-long" mà Space đang phục vụ — [commit 4395b29](https://huggingface.co/AlexWortega/openjev/commit/4395b29714015162db6112de91c35688e6e42717)
- Thư mục khuyến nghị `qwen3.5-4b-nli-v2/`; bản gốc chỉ văn bản là `qwen3.5-4b-nli`. v2 "much stronger on adversarial NLI … and on image claims (0.52 → 0.84)", MNLI không đổi — [README.md @4b5f9a6](https://huggingface.co/AlexWortega/openjev/blob/4b5f9a67fa2ebe77466bce0656ce350effc3148c/README.md)
- Ảnh: "Images go inside the premise as … with pixel_values / image_grid_thw from the Qwen3.5 image processor" — [HF model card](https://huggingface.co/AlexWortega/openjev)
- API tiện ích: `jev.predict_hypotheses(premise, [hyp1, hyp2, ...])` chấm nhiều hypothesis với một premise dùng chung prefix (chia sẻ prefix cache); có helper rerank trắc nghiệm và grading — [HF model card](https://huggingface.co/AlexWortega/openjev); [commit 65ae5e7 "Share Qwen3.5 prefix cache across NLI hypotheses"](https://huggingface.co/AlexWortega/openjev/commit/65ae5e741ec424587be886cd4944669a5bf109dd)
- Dữ liệu huấn luyện: dataset đi kèm `AlexWortega/openjev-data` ("the mixture behind AlexWortega/openjev") — [HF dataset](https://huggingface.co/datasets/AlexWortega/openjev-data). Thành phần mixture không đọc được (trang bị chặn).
- Một dataset chưng cất bên thứ ba `openjev-flash-mix`: 1,30 triệu cặp (premise, hypothesis, label) tiếng Anh kèm logits từ teacher `qwen3.5-4b-nli-v5` — [HF dataset xxparthparekhxx/openjev-flash-mix](https://huggingface.co/datasets/xxparthparekhxx/openjev-flash-mix)
- Số liệu tự báo cáo: 0.8B v2s MNLI 0.871 (matched) / 0.880 (mismatched) trong bảng v5; một lần chạy khác 86.63/86.64; changelog 86.2/87.1 — các con số lệch nhau — [HF model card](https://huggingface.co/AlexWortega/openjev); [commit 4395b29](https://huggingface.co/AlexWortega/openjev/commit/4395b29714015162db6112de91c35688e6e42717)
- **Cảnh báo nhiễm bẩn benchmark**: card nói v5 cố ý đưa cả TRAIN và TEST của MMLU, ARC, GSM8K, HellaSwag, WinoGrande, GPQA-diamond, CLINC-150, Banking77, ESCI vào huấn luyện, nên số v5 trên các tác vụ này không phải zero-shot sạch; card v2 thì nói "strictly zero-shot" — [HF model card / README](https://huggingface.co/AlexWortega/openjev/blob/4b5f9a67fa2ebe77466bce0656ce350effc3148c/README.md)
- Giấy phép: MIT (các nguồn tìm kiếm đều ghi "Licence MIT"; bản tái tạo nói MIT "like his") — [HF model card](https://huggingface.co/AlexWortega/openjev); [GitHub mikesmullin/openjev](https://github.com/mikesmullin/openjev)
- Nhiều dự án trùng tên không liên quan (TheoLeeCJ, mjdileep/OpenJev, markusbuchholz/openjev, daseinlabs/open-jev): cần chỉ rõ đúng repo AlexWortega — [classmethod (qua trích dẫn)](https://dev.classmethod.jp/en/articles/openjev-non-generative-ai-alternatives/); [GitHub mjdileep/OpenJev](https://github.com/mjdileep/OpenJev); [GitHub daseinlabs/open-jev](https://github.com/daseinlabs/open-jev)
- Bản tương tự đáng tham khảo: **togethercomputer/tev1** — "Jev-inspired decision model" trên Qwen3.5-4B, **LoRA SFT thường dùng đầu LM có sẵn**, rank 8, 1 epoch, lr 5e-5, độ dài 2.048 token; 37.840 mẫu train + 4.568 val (phân loại ngôn ngữ, policy, routing, phân loại tổng hợp); đầu vào context + câu hỏi + 2–24 lựa chọn, đầu ra một chữ cái + logprob; tắt thinking, ràng buộc đáp án vào chữ cái lựa chọn; README nói logprob "not calibrated confidence"; không dùng đáp án Jev làm nhãn; MIT; không nhắc thị giác — [GitHub togethercomputer/tev1](https://github.com/togethercomputer/tev1)
- Về Jev gốc: Jev (TypeSafe "System One") trả lời câu hỏi có kiểu (Noun/Choice/Score) bằng xác suất, không sinh lý do; chỉ trả lời câu hỏi có tập đáp án định trước; Arize phản bác tuyên bố "can't hallucinate" — [Arize blog](https://arize.com/blog/typesafe-jev-llm-judge/); [Langfuse docs](https://langfuse.com/docs/evaluation/evaluation-methods/jev-as-a-judge)
- Paper "LLM-as-Jev: LLMs Are Already Jev-Style Decision Models — When and How to Fine-Tune Them" (arXiv 2610.02076): full fine-tune 4B lr đỉnh 2e-6, 0.6B lr 5e-6, LoRA lr 1e-4, 1 epoch (theo đoạn trích; không đọc được toàn văn) — [arXiv 2610.02076v2](https://arxiv.org/html/2610.02076v2)

### Inferences
- openjev **dùng được làm điểm khởi đầu** cho một judge "kiểu Jev" có ảnh: đặt ảnh overlay box đánh số + danh sách box vào premise, hypothesis dạng "Box 3 khoanh đúng một chiếc xe hơi", "Mọi người đi bộ trong ảnh đều có box", "Ảnh này cần vẽ lại từ đầu"… → xác suất entailment. Cách này khớp với cách ALCE đang gọi Jev (câu hỏi typed → xác suất) và cho xác suất trực tiếp để đưa vào fusion/gate, nhưng **không sinh được lời bình từng box** (mục tiêu "per-box comments" của nhóm).
- Fine-tune openjev = fine-tune một bộ phân loại 3 lớp (cross-entropy trên score head) — đơn giản hơn SFT sinh văn bản, ổn định hơn trên Kaggle, và cho ra xác suất (vẫn cần hiệu chuẩn isotonic như `probability_calibration` hiện có).
- Năng lực ảnh của openjev chỉ được kiểm trên "image claims" chung (0.52→0.84), không có bằng chứng về phát hiện lỗi box nhỏ/đếm; cần thử zero-shot trên ~200 ảnh val trước khi chọn.
- Nếu muốn đầu ra sinh (Low/Medium/High + route + bình luận), Qwen3-VL-4B / Qwen3.5-4B LoRA SFT kiểu tev1 (ràng buộc đáp án vào chữ cái, đọc logprob) là con đường hợp hơn; có thể kết hợp: dòng đầu là chữ cái đáp án (lấy logprob làm xác suất), phần sau là bình luận.

### Gaps
- Không đọc được: config.json, số tham số chính xác từng checkpoint, mixture trong `openjev-data`, siêu tham số huấn luyện (full FT hay LoRA, lr, epoch), hiệu năng trên ảnh ngoài "image claims", VRAM suy luận. Cần mở `huggingface.co` để kiểm (tối thiểu: README.md, config.json, dataset card `openjev-data`).
- Không xác minh được openjev có liên hệ chính thức với TypeSafe hay không (tên gợi ý là bản mở "bắt chước" Jev; tev1 tự nhận là độc lập).
- Không đọc được toàn văn paper LLM-as-Jev (2610.02076) để biết kết luận "khi nào nên fine-tune".

## 2. Chọn backbone: openjev vs Qwen3-VL-4B vs Gemma 3 4B; VRAM trên T4

### Takeaway
Qwen3-VL (Apache-2.0, có grounding box/point, Unsloth hỗ trợ fine-tune kể cả object detection) là lựa chọn an toàn nhất cho judge sinh văn bản; Gemma 3 4B có SigLIP 400M ảnh vuông 896×896 (đóng băng) và giấy phép Gemma Terms riêng; openjev (MIT) hợp nếu chọn dạng phân loại/xác suất kiểu Jev. Con số VRAM QLoRA cho Qwen3-VL-4B trên T4 chưa tìm được nguồn chính thức.

### Cited Findings
- Qwen3-VL: báo cáo kỹ thuật nói cả họ model phát hành theo Apache 2.0; hỗ trợ grounding bằng bounding box và point; model card 4B-Instruct: "stronger 2D grounding and enables 3D grounding" — [Qwen3-VL Technical Report, arXiv 2511.21631](https://arxiv.org/pdf/2511.21631); [unsloth/Qwen3-VL-4B-Instruct-GGUF](https://huggingface.co/unsloth/Qwen3-VL-4B-Instruct-GGUF)
- Unsloth: hướng dẫn Qwen3-VL có fine-tune "for video and object detection"; notebook Qwen3-VL (8B) vision, có thể đổi sang 2B/4B — [Unsloth Qwen3-VL guide](https://unsloth.ai/docs/models/tutorials/qwen3-how-to-run-and-fine-tune/qwen3-vl-how-to-run-and-fine-tune); [unslothai/notebooks](https://github.com/unslothai/notebooks)
- Unsloth nói Qwen3 (14B, văn bản) vừa GPU T4 16 GB trên Colab khi nạp 4-bit — [Unsloth Qwen3 guide](https://unsloth.ai/docs/models/tutorials/qwen3-how-to-run-and-fine-tune); [Qwen docs: Unsloth](https://qwen.readthedocs.io/en/latest/training/unsloth.html)
- Gemma 3: bộ mã hóa thị giác SigLIP 400M, ảnh vuông 896×896, dùng chung cho 4B/12B/27B và **đóng băng khi huấn luyện**; ảnh không vuông/độ phân giải cao dùng "pan & scan" cắt thành các ô 896×896 — [Gemma 3 Technical Report, arXiv 2503.19786](https://arxiv.org/abs/2503.19786); [Google Developers Blog: Introducing Gemma 3](https://developers.googleblog.com/introducing-gemma3/)
- Gemma 3 giấy phép: thẻ `gemma` + Gemma Terms of Use (không đọc được nội dung điều khoản) — [HF card unsloth/gemma-3-4b-pt](https://huggingface.co/unsloth/gemma-3-4b-pt/blame/main/README.md)
- Có ví dụ cộng đồng fine-tune Gemma 3 4B cho object detection — [ariG23498/gemma-3-4b-pt-object-detection](https://huggingface.co/ariG23498/gemma-3-4b-pt-object-detection)
- openjev backbone là Qwen3.5-4B, ảnh đi qua image processor của Qwen3.5 (pixel_values, image_grid_thw), MIT — [HF openjev](https://huggingface.co/AlexWortega/openjev)

### Inferences
- Ảnh BDD 1280×720: Gemma 3 ép vuông 896 (hoặc pan&scan tốn token) → box nhỏ dễ mất; Qwen-VL dùng độ phân giải động (image_grid_thw) nên giữ tỉ lệ khung hình tốt hơn — điểm cộng cho Qwen3-VL/Qwen3.5/openjev với vật thể nhỏ.
- Nhóm nên cố định một ngân sách pixel (ví dụ max_pixels ≈ 1280×720 hoặc thấp hơn) để kiểm soát token ảnh và VRAM trên T4.
- T4 không hỗ trợ bf16 → huấn luyện fp16 (Unsloth tự xử lý); P100 cũng không bf16 và không có tensor core → chậm hơn T4 đáng kể cho fp16 [suy luận từ kiến trúc GPU, CHƯA KIỂM CHỨNG trong phiên].

### Gaps
- **[CHƯA KIỂM CHỨNG]** Các cỡ Qwen3-VL (theo hiểu biết nền: 2B, 4B, 8B, 32B dense và 30B-A3B, 235B-A22B MoE; có bản Instruct và Thinking) — không có trang chính thức trong phiên xác nhận.
- **[CHƯA KIỂM CHỨNG]** Qwen-VL dùng tọa độ tương đối thang 0–1000 cho grounding ở Qwen3-VL (Qwen2.5-VL dùng tọa độ pixel tuyệt đối) — cần kiểm model card.
- Không có số VRAM/throughput chính thức cho QLoRA Qwen3-VL-4B hay Gemma 3 4B trên T4/P100. Ước lượng thô [CHƯA KIỂM CHỨNG]: 4B nạp 4-bit ≈ 3–4 GB trọng số; với ảnh ~1.000–1.500 token thị giác + 500 token văn bản, batch 1, gradient checkpointing, LoRA r=16 thường vừa 16 GB. Nhóm nên đo trên Kaggle với 50 bước trước khi lên kế hoạch.
- Kaggle T4×2: Unsloth bản miễn phí trước đây chỉ dùng 1 GPU [CHƯA KIỂM CHỨNG trạng thái 12/2026].

## 3. Công thức thực hành (LoRA/QLoRA, số mẫu, thời gian, framework)

### Takeaway
Công thức tham chiếu gần nhất có nguồn là tev1 (Qwen3.5-4B, LoRA r=8, 1 epoch, lr 5e-5, ~38k mẫu) và paper LLM-as-Jev (LoRA lr 1e-4, 1 epoch); với ALCE 30–50k mẫu ảnh, 1 epoch QLoRA trên T4 là khả thi về VRAM nhưng thời gian phải đo thực tế — nhiều khả năng cần nhiều phiên 12 h với checkpoint/resume.

### Cited Findings
- tev1: LoRA SFT, rank 8, 1 epoch, lr 5e-5, max 2.048 token, 37.840 mẫu train / 4.568 val; ràng buộc đáp án vào chữ cái lựa chọn, đọc logprob — [GitHub togethercomputer/tev1](https://github.com/togethercomputer/tev1)
- LLM-as-Jev: LoRA lr 1e-4; full FT 4B lr 2e-6; 1 epoch — [arXiv 2610.02076v2 (qua trích dẫn)](https://arxiv.org/html/2610.02076v2)
- daseinlabs/open-jev (head trên đặc trưng Gemma đóng băng): AdamW lr 5e-4 (2e-3 phân kỳ), weight decay 1e-4, clip 1.0, 8 epoch, batch 64, giữ epoch val tốt nhất — [GitHub daseinlabs/open-jev](https://github.com/daseinlabs/open-jev)
- Unsloth có notebook vision cho Qwen3-VL và hỗ trợ fine-tune object detection — [Unsloth Qwen3-VL guide](https://unsloth.ai/docs/models/tutorials/qwen3-how-to-run-and-fine-tune/qwen3-vl-how-to-run-and-fine-tune)

### Inferences
- Đề xuất khởi điểm (cần đo lại): QLoRA 4-bit, LoRA r=16, alpha=16–32, dropout 0, target cả attention+MLP của LLM (đóng băng vision encoder), lr 1e-4 → 2e-4 cosine, warmup 3%, 1 epoch, batch hiệu dụng 16 (batch 1–2 × grad-accum), gradient checkpointing, fp16 trên T4. Tách mỗi ~1.000 bước một checkpoint để `--resume-from` (đúng quy tắc job dài của repo).
- Một phương án rẻ hơn theo daseinlabs: đóng băng VLM, trích embedding cuối (như DINOv3 hiện tại) rồi train head nhỏ — tận dụng hạ tầng LightGBM sẵn có; nên làm như baseline "VLM-feature + head".
- Số mẫu: tev1 cho thấy ~38k mẫu đủ cho một decision model 4B; với ALCE 30–50k mẫu là cùng cỡ. Nên ưu tiên đa dạng ảnh (12k ảnh × vài biến thể corrupt) hơn số biến thể trên cùng ảnh, và giữ toàn bộ biến thể của một ảnh trong cùng split (quy tắc chia theo session).
- Định dạng đầu ra: dòng đầu là token đáp án ràng buộc (A/B/C cho Low/Medium/High; hoặc route) để lấy xác suất từ logprob, sau đó mới tới bình luận per-box — vừa có xác suất cho fusion, vừa có giải thích.
- Framework: TRL `SFTTrainer` (chuẩn HF), Unsloth (tiết kiệm VRAM, có notebook Qwen3-VL), LLaMA-Factory / ms-swift (cấu hình YAML, hỗ trợ Qwen-VL) — chỉ Unsloth được xác minh trong phiên.

### Gaps
- Không có số giờ/epoch đo được cho 4B VLM trên T4/P100. **[CHƯA KIỂM CHỨNG]** ước lượng: ~1–3 giây/mẫu với ảnh ~1k token trên T4 QLoRA → 40k mẫu ≈ 11–33 giờ GPU, tức 1–3 phiên Kaggle 12 h. Phải đo bằng 50 bước thử.
- Chưa xác minh tài liệu TRL, LLaMA-Factory, ms-swift về hỗ trợ Qwen3-VL/Qwen3.5 (chưa truy cập trong phiên).

## 4. Visual prompting bằng box đánh số; VLM làm judge; VLM kiểm tra nhãn

### Takeaway
Set-of-Mark chứng minh overlay dấu đánh số giúp GPT-4V grounding tốt hơn; judge VLM mã nguồn mở được huấn luyện (Prometheus-Vision, LLaVA-Critic) có thể sánh hoặc vượt GPT-4V/4o trong việc chấm điểm — nhưng đó là chấm câu trả lời văn bản, không phải kiểm tra box; chưa tìm thấy bằng chứng trực tiếp về VLM kiểm lỗi nhãn detection ở mức box nhỏ.

### Cited Findings
- Set-of-Mark (Yang et al., 2023): chia ảnh thành vùng có nghĩa rồi phủ dấu (số, chữ, mask, box); "drastically unleash the grounding capability of GPT-4V" — [arXiv 2310.11441](https://arxiv.org/pdf/2310.11441); [GitHub microsoft/SoM](https://github.com/microsoft/SoM)
- Một nghiên cứu sau dùng SoM thấy cải thiện grounding nhưng không tăng đáng kể chất lượng câu trả lời của GPT-4V trong bối cảnh của họ — [arXiv 2406.15359](https://arxiv.org/pdf/2406.15359)
- Prometheus-Vision: judge dựa trên LLaVA, huấn luyện trên 15k rubric do GPT sinh và 150k phản hồi GPT-4V; nghiên cứu người dùng 135 mẫu: phản hồi được đánh giá tốt hơn hoặc ngang GPT-4V 57,78% — [arXiv 2401.06591](https://arxiv.org/pdf/2401.06591)
- LLaVA-Critic (ByteDance + UMD, CVPR 2025): "first LMM specifically designed for evaluation"; bản 72B đạt 73,6% chính xác so sánh cặp (không hòa), vượt GPT-4o và GPT-4V; Prometheus-Vision không theo được prompt so sánh cặp — [arXiv 2410.02712](https://arxiv.org/html/2410.02712); [CVPR 2025 paper](https://openaccess.thecvf.com/content/CVPR2025/papers/Xiong_LLaVA-Critic_Learning_to_Evaluate_Multimodal_Models_CVPR_2025_paper.pdf)

### Inferences
- Overlay box đánh số + danh sách tọa độ (dạng SoM) là thiết kế đầu vào có cơ sở; nên vẽ số ngoài box (tránh che vật nhỏ), màu theo lớp, và luôn kèm danh sách text (số, lớp, tọa độ) để model không phải "đọc" số trên ảnh.
- Lỗi ADD (vật bị sót, không có box để đánh số) là điểm yếu tự nhiên của SoM: model phải tự tìm vật không có dấu — nên có câu hỏi riêng "còn người/xe nào chưa có box?" và chấp nhận recall thấp với vật nhỏ.
- Bằng chứng "judge nhỏ fine-tune thắng judge lớn đóng" có (Prometheus-Vision, LLaVA-Critic) nhưng ở bài toán chấm câu trả lời đa phương thức, không phải kiểm box BDD; LLaVA-Critic thắng ở 72B, không phải 4B.

### Gaps
- Chưa tìm được (trong giới hạn lượt tìm) paper trực tiếp dùng VLM kiểm/hiệu chỉnh box detection, và số liệu VLM đếm/vật nhỏ (ví dụ benchmark counting). Gợi ý tìm tiếp: "VLM verify bounding box annotation", "CountBench", "VLM small object hallucination".
- Chưa có survey LLM-as-a-judge (ví dụ Gu et al. 2024; Zheng et al. 2023 MT-Bench) xác minh trong phiên **[CHƯA KIỂM CHỨNG]**.

## 5. Bằng chứng judge nhỏ fine-tune thắng judge zero-shot lớn/đóng

### Takeaway
Có bằng chứng tự báo cáo: LLaVA-Critic-72B vượt GPT-4o/GPT-4V trong chấm cặp; Prometheus-Vision ngang/hơn GPT-4V 57,78% theo đánh giá người; tev1/LLM-as-Jev cho thấy decision model 4B fine-tune là hướng khả thi. Chưa có bằng chứng độc lập trong miền detection.

### Cited Findings
- LLaVA-Critic-72B 73,6% pairwise, vượt GPT-4o và GPT-4V — [arXiv 2410.02712](https://arxiv.org/html/2410.02712)
- Prometheus-Vision ≥ GPT-4V 57,78% (135 mẫu, người chấm) — [arXiv 2401.06591](https://arxiv.org/pdf/2401.06591)
- tev1 (4B LoRA): 880/1.000 decision chính, 300/300 policy-transfer — tự ghi là "reused development benchmarks, not untouched final tests" — [GitHub togethercomputer/tev1](https://github.com/togethercomputer/tev1)
- Jev được quảng bá rẻ hơn 40–400× và nhanh hơn 20–200× so với LLM tiên phong (tuyên bố của nhà cung cấp) — [Arize blog](https://arize.com/blog/typesafe-jev-llm-judge/)

### Inferences
- Điểm yếu hiện tại của ALCE (Jev zero-shot "có ít nhất một lỗi?" gần như luôn cao) là triệu chứng câu hỏi quá rộng + không có hiệu chuẩn miền: fine-tune trên nhãn miền (hoặc ít nhất câu hỏi theo từng box + isotonic) nhiều khả năng giúp; nhưng đây là suy luận.

### Gaps
- Không có nghiên cứu so sánh trực tiếp judge 4B fine-tune vs judge đóng trên kiểm tra nhãn detection.

## 6. Corruption nhãn tổng hợp làm dữ liệu huấn luyện

### Takeaway
Văn liệu kiểm lỗi nhãn detection dùng đúng 4 loại lỗi mô phỏng: thiếu box (drop), box ma (spawn), sai lớp (flip), lệch vị trí (shift) — Schubert et al. (WACV 2024) benchmark trên **chính BDD100K**; ObjectLab (ICML-W 2023) chấm chất lượng ảnh bằng detector đã huấn luyện. Xác suất corrupt cụ thể chưa đọc được.

### Cited Findings
- Schubert, Riedlinger, Kahl, Kröll, Schoenen, Šegvić, Rottmann, WACV 2024: "four types of bounding box label errors: missing labels, labels that do not correspond to any object, labels with wrong class, and labels with inaccurate localization", mô phỏng ngẫu nhiên trên train và test của dataset sạch; benchmark gồm **BDD100k** và EMNIST-Det; phương pháp dựa trên loss của detector hai tầng (cộng loss phân loại + hồi quy cả hai tầng); kiểm thủ công trên dataset thật — [arXiv 2303.06999](https://arxiv.org/html/2303.06999v3); [WACV 2024](https://openaccess.thecvf.com/content/WACV2024/html/Schubert_Identifying_Label_Errors_in_Object_Detection_Datasets_by_Loss_Inspection_WACV_2024_paper.html)
- ObjectLab (Tkachenko, Thyagarajan, Mueller, 2023): phát hiện box bị bỏ sót, box đặt sai, sai lớp; dùng bất kỳ detector đã huấn luyện để chấm chất lượng nhãn từng ảnh, xếp ưu tiên review; benchmark SYNTHIA và COCO; báo cáo precision/recall tốt hơn các điểm chất lượng nhãn khác — [arXiv 2309.00832](https://arxiv.org/pdf/2309.00832); [ICML 2023 DMLR](https://icml.cc/virtual/2023/26919)
- Bên thứ ba (CLOD) báo cáo AUROC phát hiện box thiếu cao hơn ObjectLab trung bình 30% — [arXiv 2508.06556](https://arxiv.org/pdf/2508.06556)
- Hướng mới: "Learning to Detect Label Errors by Making Them" (học phát hiện lỗi bằng cách tự tạo lỗi, cho segmentation và detection) — [arXiv 2508.17930](https://arxiv.org/pdf/2508.17930); "Object Detection Benchmarks are Incomplete: The Role of Label Errors and Annotation Uncertainty" — [arXiv 2609.21822](https://arxiv.org/html/2609.21822v1)

### Inferences
- Kế hoạch corrupt của nhóm (xóa 10–100% box, dịch box, đổi lớp) trùng 3/4 loại của Schubert; nên thêm loại thứ 4 "spawn" (box ma) để model học DELETE, và thêm "scale" bên cạnh "shift" cho RESIZE.
- Lỗi tổng hợp phân bố khác lỗi thật của YOLO (YOLO sót vật nhỏ/che khuất, không sót ngẫu nhiên) → nên trộn: (a) pre-label YOLO thật với nhãn từ công thức (phân bố thật), (b) corrupt có kiểm soát để phủ đuôi High/MANUAL. Đánh giá cuối chỉ trên pre-label thật.
- ObjectLab/Schubert là baseline không cần VLM cho cùng câu hỏi (ảnh có lỗi không) — có thể thêm làm baseline rẻ.

### Gaps
- Không đọc được xác suất/biên độ corrupt (ví dụ % box drop, độ lệch shift) và metric chi tiết (AUROC/AP) của Schubert và ObjectLab (arXiv bị chặn).
- Không tìm được Chadwick & Newman 2019 "Training object detectors with noisy data" trong lượt tìm **[CHƯA KIỂM CHỨNG thông tin xuất bản]**.

## 7. Rủi ro (rò rỉ nhãn từ công thức) và cách đánh giá

### Takeaway
Judge học từ nhãn sinh bởi cùng công thức effort sẽ chủ yếu học lại công thức (vốn tính từ GT so với pre-label) — giá trị gia tăng so với LightGBM chỉ xuất hiện nếu judge thấy thông tin ảnh mà đặc trưng DINOv3/handcrafted bỏ lỡ; phải đánh giá theo cặp trên cùng ảnh test, có CI bootstrap và metric thứ bậc.

### Cited Findings
- Card openjev v5 tự thừa nhận đưa TEST của benchmark vào train → minh họa rủi ro nhiễm bẩn đánh giá — [HF openjev README](https://huggingface.co/AlexWortega/openjev/blob/4b5f9a67fa2ebe77466bce0656ce350effc3148c/README.md)
- tev1 nhấn mạnh benchmark tái sử dụng không phải test sạch và logprob không phải độ tin cậy đã hiệu chuẩn — [GitHub togethercomputer/tev1](https://github.com/togethercomputer/tev1)

### Inferences
- Rò rỉ: (1) mọi biến thể corrupt của một ảnh phải cùng split với ảnh gốc, theo chia session/hash hiện có; (2) không train judge trên `estimator_val`/`calibration`/`final_test`; (3) không đưa tên file/đường dẫn hay số liệu target vào prompt; (4) danh sách box trong prompt chỉ là pre-label, không phải GT.
- "Judge học công thức" là bình thường (đó là target), nhưng rủi ro thật là đánh giá trên corrupt tổng hợp → điểm cao giả. Báo cáo riêng: test trên pre-label YOLO thật (`final_test`) vs test trên corrupt.
- So sánh: McNemar (đúng/sai route trên cùng ảnh) cho cặp judge vs LightGBM; bootstrap theo ảnh (đã có `evaluation/bootstrap`) cho chênh lệch chi phí policy và AURC; metric thứ bậc Low/Medium/High: quadratic weighted kappa + macro-F1 + ma trận nhầm lẫn; cho xác suất: Brier/ECE sau isotonic; cho pipeline: chi phí mô phỏng tổng, false-acceptance rate với λ = 2 như plan v2.1.
- "LightGBM + judge chỉ khi bất định" nên đánh giá theo đường chi phí–tỷ lệ gọi judge (giống `tune-gate`), vì lợi ích phụ thuộc ngưỡng gate.

### Gaps
- Phương pháp thống kê (McNemar, QWK, bootstrap) là kiến thức chuẩn; không có nguồn trích trong phiên **[CHƯA KIỂM CHỨNG trích dẫn]**.
