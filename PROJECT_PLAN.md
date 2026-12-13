# AUTO-LABEL CORRECTION ESTIMATOR

## Kế hoạch nghiên cứu và triển khai dự án end-to-end

**Kiến trúc:** YOLO26s + DINOv3 + LightGBM + Jev + điều phối thích ứng theo chi phí  
**Công cụ gán nhãn:** CVAT self-hosted (giả định triển khai; có thể kết nối CVAT hiện có)  
**Dữ liệu:** BDD100K — Object Detection  
**Phương pháp:** GT-based proxy supervision, không tổ chức thí nghiệm với người thật  
**Phiên bản:** 2.1 | 08/12/2026 (thay đổi so với 2.0: mục 13.3)  
**Trạng thái:** Thiết kế đề xuất, chưa chạy thực nghiệm.

---

## Mục lục

1. [Bài toán và phạm vi](#1-bài-toán-và-phạm-vi)
2. [Mục tiêu và câu hỏi nghiên cứu](#2-mục-tiêu-và-câu-hỏi-nghiên-cứu)
3. [Dữ liệu và phân chia](#3-dữ-liệu-và-phân-chia)
4. [Tạo nhãn chi phí từ GT](#4-tạo-nhãn-chi-phí-từ-gt)
5. [Kiến trúc tổng thể](#5-kiến-trúc-tổng-thể)
6. [Thiết kế các module](#6-thiết-kế-các-module)
7. [Huấn luyện và hiệu chỉnh](#7-huấn-luyện-và-hiệu-chỉnh)
8. [Thiết kế thực nghiệm](#8-thiết-kế-thực-nghiệm)
9. [Sản phẩm và giao diện](#9-sản-phẩm-và-giao-diện)
10. [Kỹ thuật triển khai](#10-kỹ-thuật-triển-khai)
11. [Roadmap và tài nguyên](#11-roadmap-và-tài-nguyên)
12. [Rủi ro và tiêu chí hoàn thành](#12-rủi-ro-và-tiêu-chí-hoàn-thành)
13. [Đóng góp và tài liệu tham khảo](#13-đóng-góp-và-tài-liệu-tham-khảo)

## 1. Bài toán và phạm vi

### 1.1. Bối cảnh

Trong gán nhãn ảnh có AI hỗ trợ, detector sinh bounding box trước để annotator không phải vẽ tất cả từ đầu. Nhưng nếu detector bỏ sót nhiều đối tượng, tạo nhiều box thừa hoặc sai vị trí, việc sửa nhãn có thể tốn nhiều công hơn gán từ đầu. Confidence cao không đảm bảo nhãn đầy đủ hoặc localization chính xác.

Dự án giải quyết câu hỏi: **với một ảnh chưa có nhãn, nên giữ nguyên pre-label, hiệu chỉnh pre-label hay gán nhãn từ đầu?**

Không xây dựng detector mới từ đầu, không xây dựng công cụ gán nhãn hoàn chỉnh và không dùng người thật để thu thập timestamp. BDD100K cung cấp GT object detection, nhưng không cung cấp thời gian sửa nhãn. Do đó mọi thời gian trong nghiên cứu là **giây mô phỏng theo mô hình chi phí**, không phải thời gian lao động đo được.

### 1.2. Phạm vi

- 2D bounding box detection trên ảnh BDD100K, 10 lớp theo release được chọn.
- YOLO26s là detector chính; DINOv3 là backbone trích xuất đặc trưng ảnh độc lập, không thay detector.
- LightGBM dự đoán chất lượng, lỗi và chi phí; Jev là mô hình đánh giá bổ sung có điều kiện.
- Routing cấp ảnh gồm đúng ba nhánh: `ACCEPT` (giữ nguyên pre-label), `CORRECTION` (kiểm tra và sửa), `MANUAL` (gán từ đầu). ACCEPT là chấp nhận tự động trong mô phỏng; trong CVAT mặc định lưu dưới dạng ứng viên cần kiểm soát chất lượng, không tự đánh dấu job đã được người duyệt.
- Dự đoán lỗi cấp object là thành phần nâng cao; lane, segmentation, tracking và human study nằm ngoài phạm vi.

### 1.3. Phát biểu toán học

Cho ảnh $I$, detector cố định $f_\theta$ sinh tập $P=f_\theta(I)$ gồm box, lớp, confidence. GT $G$ chỉ được dùng khi tạo target và chấm offline. Hệ thống học:

- $\hat Q=g(I,P)$: chất lượng dự đoán, từ 0 đến 1.
- $\hat{\mathbf n}=h(I,P)$: số thao tác sửa kỳ vọng (ADD, DELETE, RESIZE, RELABEL).
- $\hat C_c,\hat C_m$: chi phí mô phỏng sửa và gán từ đầu.
- $\hat\Delta=\hat C_m-\hat C_c$: lợi ích kỳ vọng của assisted.
- $a=\pi(I,P)$: lựa chọn ACCEPT/CORRECTION/MANUAL.
- $\hat p_{bad}$: xác suất pre-label có ít nhất một lỗi cần sửa theo taxonomy GT; không phải xác suất lỗi sau khi con người sửa.

Chất lượng là độ đúng và đầy đủ của nhãn; effort là lượng công cần sửa. Ảnh 40 box đúng có thể tốn nhiều thời gian kiểm tra hơn ảnh 2 box sai. Vì vậy hai output phải tách biệt.

## 2. Mục tiêu và câu hỏi nghiên cứu

| RQ | Câu hỏi | Đánh giá |
|---|---|---|
| RQ1 | Có dự đoán được chất lượng tốt hơn raw confidence? | Quality MAE, AUROC lỗi |
| RQ2 | Dự đoán từng loại thao tác có tốt hơn hồi quy trực tiếp chi phí? | Proxy MAE, count MAE |
| RQ3 | DINOv3 có giúp phát hiện dấu hiệu object bị bỏ sót và độ khó cảnh? | FN MAE, ablation DINOv3 |
| RQ4 | Jev có cung cấp thông tin bổ sung ngoài YOLO và DINOv3? | Regret, proxy MAE, calibration |
| RQ5 | Gọi Jev có chọn lọc có tối ưu chi phí hơn gọi toàn bộ? | Net cost, call rate, latency |
| RQ6 | Hệ thống có bền vững khi thay đổi thời tiết, ngày/đêm và trọng số chi phí? | Subgroup test, sensitivity analysis |

Giả thuyết, không phải kết quả: embedding DINOv3 giúp biểu diễn ngữ cảnh và những vùng detector bỏ qua; Jev có thể cải thiện các trường hợp khó; routing thích ứng có thể giảm chi phí mô phỏng so với always-assisted. Không giả định các giả thuyết chắc chắn đúng.

## 3. Dữ liệu và phân chia

BDD100K được giới thiệu tại CVPR 2020 [1]. Sử dụng detection release có ảnh và box 2D; 10 lớp thường gồm car, truck, bus, train, person/pedestrian, rider, motorcycle, bicycle, traffic light, traffic sign. Tên lớp phải lấy từ schema thực tế; lập bảng mapping và không tự động gộp rider với pedestrian. Kiểm tra ignored/crowd và attribute theo release.

### 3.1. Phân chia chống rò rỉ

| Tập | Số ảnh mục tiêu (quy mô danh nghĩa) | Vai trò |
|---|---:|---|
| Detector train | 45.000 | Fine-tune YOLO26s |
| Detector validation | 5.000 | Early stopping, detector selection |
| Estimator train | 12.000 | Tạo proxy, học estimator và fusion |
| Estimator validation | 4.000 | Chọn feature, tham số, gate và routing |
| Calibration | 4.000 | Hiệu chỉnh khoảng dự đoán sau khi khóa thiết kế |
| Final test | 10.000 | Dùng official validation có GT làm test nội bộ |

Tổng 70.000 ảnh từ official train và 10.000 ảnh official validation theo quy mô danh nghĩa. Điều chỉnh theo số ảnh hợp lệ; không giả định public test 20.000 ảnh có GT. Không báo cáo kết quả trên official validation như official benchmark test. Group theo video/nguồn nếu nhận diện được, kiểm tra trùng ảnh bằng hash. Stratify thời tiết, time-of-day, scene và density khi khả thi.

MVP 10.000–20.000 ảnh có thể chia cùng tỷ lệ, giữ ít nhất một test độc lập. Không cho detector học trên ảnh estimator/test. Nếu dùng checkpoint pretrained bên ngoài, ghi nguồn và giới hạn về khả năng trùng dữ liệu pretraining.

### 3.2. Tiền xử lý

1. Kiểm kê ảnh và annotation, kiểm tra box hợp lệ, clipping, category mapping, ID duy nhất.
2. Chuyển BDD JSON sang YOLO format cho detector; giữ GT gốc dạng `xyxy` pixel cho matching.
3. Lưu manifest chứa image_id, path, width, height, split, group, metadata và checksum.
4. Không dùng GT count, GT occlusion, GT truncation làm feature inference. Metadata chỉ dùng nếu thật sự có sẵn hoặc được dự đoán; có cấu hình tắt metadata.
5. Giữ ảnh không có object hợp lệ, không đánh đồng ảnh rỗng với nhãn thiếu hoặc annotation lỗi.

## 4. Tạo nhãn chi phí từ GT

### 4.1. Đối sánh và taxonomy lỗi

Sử dụng IoU và Hungarian assignment (SciPy). Taxonomy lấy cảm hứng từ TIDE [2], nhưng định nghĩa thao tác là đề xuất riêng.

Với mỗi cặp prediction $p$ và GT $g$, đặt cost matching `1 - IoU + alpha * class_mismatch`, alpha khởi tạo 0,1. Chỉ cho phép cặp có IoU >= 0,2; bổ sung dummy rows/columns với chi phí unmatched thích hợp. Không chạy Hungarian rồi loại cặp tùy tiện nếu làm mất matching tốt; dùng assignment có dummy và kiểm thử trường hợp không có cặp hợp lệ.

| Điều kiện | Thao tác |
|---|---|
| GT không ghép | ADD |
| Prediction không ghép | DELETE |
| Ghép, IoU < 0,85 | RESIZE |
| Ghép, class sai | RELABEL |
| Ghép, IoU >= 0,85 và class đúng | KEEP |

RESIZE và RELABEL có thể đồng thời xảy ra. Một box DELETE không tính RESIZE/RELABEL. Không matching cứng theo class vì sẽ biến lỗi đổi class thành ADD+DELETE. Hai ngưỡng là giả định nghiên cứu, không phải tiêu chuẩn BDD100K. Kiểm tra thêm sai lệch pixel cho box nhỏ.

Có thể nâng cao bằng minimum-cost edit assignment: chi phí ghép bằng chi phí chỉnh/đổi lớp, chi phí dummy bằng ADD/DELETE; chỉ ghép các cặp có quan hệ hình học hợp lý. Phải phân biệt taxonomy matching cố định với oracle phụ thuộc cost profile và không trộn target giữa hai phương pháp.

### 4.2. Target chất lượng

Định nghĩa score cấp ảnh:

$$Q=\frac{2\sum_{(p,g)\in M_{correct}} IoU(p,g)}{|P|+|G|}$$

`M_correct` là các cặp một-một đúng class và IoU >= 0,5 theo một matching chất lượng cố định (tách với matching thao tác). Nếu cả hai tập rỗng, Q=1; nếu chỉ một tập rỗng, Q=0. Score này do dự án đề xuất, không phải mAP. Báo cáo thêm precision, recall, F1@0.5 và matched IoU; mAP dùng đánh giá detector.

### 4.3. Cost simulator

| Thao tác | Cost unit | Giây mô phỏng cơ sở |
|---|---:|---:|
| Scan và submit | 0,5 | 5 |
| Verify mỗi prediction | 0,2 | 2 |
| ADD | 1 | 10 |
| DELETE | 0,15 | 1,5 |
| RESIZE | 0,4 | 4 |
| RELABEL | 0,25 | 2,5 |

Các trọng số là giả định; Extreme Clicking [5] báo cáo khoảng 7 giây/box trong protocol riêng, không xác nhận các trọng số trên CVAT hay BDD100K. Dùng cost unit làm thước đo chính, giây mô phỏng là biểu diễn bổ sung.

$$C_c=b+w_v N_P+w_a N_{add}+w_d N_{delete}+w_r N_{resize}+w_l N_{relabel}$$
$$C_m=b+w_a N_G$$
$$N_G=N_P-N_{delete}+N_{add}$$

Chi phí ADD giả định đã bao gồm kiểm tra box mới. Có thể bổ sung verification cho box mới ở cả hai workflow và chi phí scan phụ thuộc mật độ trong sensitivity analysis. Không tính VERIFY hai lần. Số thao tác sửa chính là ADD+DELETE+RESIZE+RELABEL; scan/verify báo cáo riêng.

**Ví dụ:** GT 5 box, prediction 5 box, ADD=1, DELETE=1, RESIZE=1, RELABEL=1. C_c=33 giây mô phỏng, C_m=55; lợi ích 22 giây (40%).

**Hệ quả cho CORRECTION/MANUAL (v2.1).** Thay $N_G$ vào hai công thức:

$$C_m-C_c=(w_a-w_v)N_P-(w_a+w_d)N_{delete}-w_r N_{resize}-w_l N_{relabel}$$

$N_{add}$ triệt tiêu: object bị sót phải vẽ ở cả hai nhánh, nên không ảnh hưởng lựa chọn CORRECTION hay MANUAL (chỉ ảnh hưởng ACCEPT và tổng chi phí). Với bảng cơ sở, $C_m-C_c=8N_P-11{,}5N_{delete}-4N_{resize}-2{,}5N_{relabel}$: mỗi box đúng tiết kiệm 8 giây cho CORRECTION, và MANUAL chỉ rẻ hơn khi khoảng 70% box là thừa (khoảng 30% nếu box còn lại cũng lệch và sai lớp). Tỷ lệ này gần như không đổi giữa các profile fast/base/careful vì chúng co giãn cùng chiều. Với detector đã fine-tune, MANUAL dự kiến hiếm; lợi ích so với always-correction chủ yếu đến từ ACCEPT. Báo cáo trung thực điều này, không chỉnh bảng chi phí để MANUAL xuất hiện; kịch bản "pre-label nhiễu" ở mục 8.4 cho thấy điểm hòa vốn.

### 4.4. Chi phí và oracle ba nhánh

Lưu hai định nghĩa (v2.1). `bad_any = (ADD + DELETE + RESIZE + RELABEL > 0)` (chặt, chỉ để báo cáo). `bad` = có **lỗi nghiêm trọng** (`n_severe > 0`), dùng cho oracle, p_bad, false acceptance và rework. Một object "quan trọng" khi diện tích hộp ≥ 32×32 px (ranh giới "small" của COCO), hoặc ≥ 16×16 px với pedestrian/rider. Lỗi nghiêm trọng: sót object quan trọng (ADD), hộp thừa mà nếu đúng thì quan trọng (DELETE, xét theo hộp và lớp dự đoán), sai lớp trên object quan trọng (RELABEL), hộp quan trọng ghép với IoU < 0,5 (RESIZE thô). RESIZE với IoU 0,5–0,85 và mọi lỗi trên object nhỏ là lỗi nhẹ: vẫn tính vào C_c, vẫn báo cáo tỷ lệ ảnh ACCEPT còn lỗi nhẹ. Lý do: ảnh BDD trung bình ~18 object, một phần ba là đèn/biển báo; với định nghĩa chặt hầu như không ảnh nào hợp lệ để ACCEPT và bài toán ba nhánh suy biến thành hai nhánh. `matching.yaml: bad_definition: any` khôi phục định nghĩa chặt (ablation). Thêm `critical_miss` = sót pedestrian/rider quan trọng. ACCEPT giữ nguyên P và có chi phí mô phỏng $C_a=0$ (không có thao tác người dùng; overhead xuất dữ liệu/API báo cáo riêng). ACCEPT chỉ hợp lệ theo oracle khi `bad=False`; ngưỡng KEEP ở mục 4.1 xác định dung sai localization. CORRECTION và MANUAL giả định sửa đủ lỗi tới tiêu chuẩn đó. Trong mô phỏng, có thể thay toàn bộ bằng GT để tạo kết quả lý tưởng; phải ghi rõ đây là oracle, không phải kết quả annotation thật.

Oracle chọn ACCEPT khi không có lỗi cần sửa; nếu có lỗi, chọn CORRECTION khi $C_c<C_m$, ngược lại MANUAL (tie chọn MANUAL). Khi policy chọn ACCEPT sai, ghi nhận vi phạm chất lượng và báo cáo cả chi phí rework mô phỏng: $C_a^{eval}=C_a+bad\,\lambda\,\min(C_c,C_m)$ với hệ số phạt $\lambda=2$ (`false_acceptance_penalty_factor`, sensitivity 1/1,5/2/3). Với $\lambda=1$ một ACCEPT sai tốn đúng bằng chi phí oracle trả cho ảnh đó, nên always-ACCEPT có regret 0 và chi phí không phân biệt được policy cẩn thận với policy liều; $\lambda>1$ phản ánh việc phát hiện lại ảnh muộn và mở lại. Không che giấu lỗi bằng rework, báo cáo quality trước rework. Regret so với oracle dùng cùng chi phí đánh giá. So sánh thêm savings chưa rework và chỉ kết luận có lợi khi đạt quality constraint.

### 4.5. Pseudocode tạo target

```python
# Pseudocode; chưa phải implementation hoàn chỉnh.
def build_targets(pred, gt, profile):
    matches, unmatched_p, unmatched_g = match_with_dummies(pred, gt)
    n_add, n_delete = len(unmatched_g), len(unmatched_p)
    n_resize = sum(iou(pred[j], gt[k]) < 0.85 for j, k in matches)
    n_relabel = sum(pred[j].cls != gt[k].cls for j, k in matches)
    assert len(gt) == len(pred) - n_delete + n_add
    corr = profile.scan + profile.verify * len(pred) + (
        profile.add * n_add + profile.delete * n_delete
        + profile.resize * n_resize + profile.relabel * n_relabel)
    manual = profile.scan + profile.add * len(gt)
    bad_any = (n_add + n_delete + n_resize + n_relabel) > 0
    n_severe = count_severe(matches, unmatched_p, unmatched_g)  # object quan trọng, IoU < 0,5
    bad = n_severe > 0                                           # bad_definition: severe
    return dict(bad=int(bad), bad_any=int(bad_any), n_severe=n_severe, accept_proxy=0.0, add=n_add, delete=n_delete, resize=n_resize,
                relabel=n_relabel, quality=quality_score(pred, gt),
                corr_proxy=corr, manual_proxy=manual,
                delta_proxy=manual-corr,
                oracle='ACCEPT' if not bad else ('CORRECTION' if corr < manual else 'MANUAL'))
```

Test các trường hợp: P/G rỗng, perfect match, duplicate, sai class, lệch box, vừa lệch vừa sai class, box nhỏ, không ghép được, thứ tự input thay đổi. Test tính bất biến `N_GT=N_pred-N_delete+N_add`.

## 5. Kiến trúc tổng thể

### 5.1. Luồng huấn luyện ngoại tuyến (có GT)

```mermaid
flowchart TD
    A[BDD100K] --> S[Chia tập độc lập]
    S --> T[Fine-tune YOLO26s trên detector train]
    T --> P[Pre-label trên estimator splits]
    S --> G[GT tương ứng]
    P --> M[Hungarian matching]
    G --> M
    M --> Y[Target chất lượng và số lỗi]
    Y --> C[Cost simulator]
    S --> D[DINOv3 frozen encoder]
    P --> F[Feature ảnh và YOLO]
    D --> F
    F --> L[LightGBM base]
    Y --> L
    C --> L
    L --> O[OOF predictions]
    O --> J[Jev đánh giá tập huấn luyện]
    P --> J
    S --> J
    J --> U[Fusion model]
    O --> U
    Y --> U
    U --> V[Validation và khóa gate]
    L --> V
    V --> K[Calibration độc lập]
    K --> E[Test cuối và báo cáo]
```

### 5.2. Luồng inference (không GT)

```mermaid
flowchart TD
    A[Ảnh chưa có nhãn] --> B[YOLO26s]
    A --> D[DINOv3 frozen]
    A --> F[Đặc trưng ảnh]
    B --> F
    D --> F
    F --> L[LightGBM: Q, lỗi, delta]
    L --> G{Gate: có đáng gọi Jev?}
    G -->|Không| R[Cost-sensitive policy]
    G -->|Có| J[Jev: ảnh và pre-label nếu hỗ trợ]
    J -->|Thành công| U[Fusion: cập nhật Q và lỗi]
    L --> U
    U --> R
    J -->|Lỗi API| R
    R -->|ACCEPT| X[CVAT: giữ nguyên pre-label]
    R -->|CORRECTION| W[CVAT: task có pre-label]
    R -->|MANUAL| Y[CVAT: task trống]
    X --> V[CVAT Adapter]
    W --> V
    Y --> V
    R --> Z[Log dự đoán và dashboard]
```

GT không có trong service inference. Evaluation service riêng đọc GT sau khi dự đoán đã lưu. DINOv3 và YOLO chạy song song nếu tài nguyên cho phép; MVP chạy tuần tự và cache.

| Module | Input | Output |
|---|---|---|
| Data | Ảnh, BDD JSON | Manifest, split, normalized labels |
| YOLO26s | Ảnh | P: box, class, score |
| DINOv3 | Ảnh, vị trí box | Global/dense embeddings |
| Matching/simulator | P, GT | Targets offline |
| Features | Ảnh, P, embeddings | Vector x |
| LightGBM | x | Q, số lỗi, cost, uncertainty |
| Gate | Delta, interval, OOD signals | Gọi/bỏ qua Jev |
| Jev | Ảnh, box, state | Typed judgments |
| Fusion | x, base output, judgments | Ước lượng cập nhật |
| Policy | Costs, profile, uncertainty, p_bad | Route, reasons |
| CVAT Adapter | Route, ảnh, P | Task/job, annotation import/export, mapping |
| Evaluation | Frozen predictions, GT | Metrics, CI, báo cáo |

## 6. Thiết kế các module

### 6.1. YOLO26s — mô hình sinh pre-label

YOLO26 hỗ trợ detection và end-to-end NMS-free inference; checkpoint `yolo26s.pt` có trong tài liệu Ultralytics [7]. Dùng pretrained checkpoint rồi fine-tune trên BDD100K. Không lấy COCO benchmark làm kết quả BDD100K.

Cấu hình thử ban đầu: imgsz=640, epochs=50, batch=auto hoặc 8–16 tùy VRAM, seed=42; thử 960 nếu small-object recall thấp. Khóa class mapping, confidence threshold, chế độ end-to-end/NMS và max_det sau validation. Đánh giá conf 0,15/0,25/0,4/0,5; nếu thay chế độ head cần tạo lại proxy và calibrate estimator. Không giả định logits hoặc raw proposals được public API trả về; nếu cần thì viết adapter có kiểm thử.

```python
from ultralytics import YOLO
model = YOLO('yolo26s.pt')
model.train(data='configs/bdd100k.yaml', imgsz=640, epochs=50,
            batch=8, seed=42, device=0)
# Sau huấn luyện, nạp best.pt đã chọn từ detector validation.
```

Lưu checkpoint hash, version Ultralytics, detector config, preprocessing và box tọa độ ảnh gốc. Detector evaluation: mAP50, mAP50-95, recall, AP theo class/size/domain. Dùng YOLO26n/m làm ablation detector strength nếu đủ tài nguyên, không giả định variant mạnh luôn giảm effort.

### 6.2. DINOv3 — nhánh đặc trưng thị giác độc lập

DINOv3 là vision foundation model học tự giám sát, cung cấp global và dense visual features [8]. Chọn `facebook/dinov3-vits16-pretrain-lvd1689m` (ViT-S/16, khoảng 21M tham số) làm mặc định tiết kiệm GPU; thử ViT-B/16 khi cần. DINOv3 không tự sinh box/class trong kiến trúc này và không thay YOLO26s. Freeze weights, eval mode, inference_mode; không fine-tune ban đầu.

**Nhánh global:** CLS embedding của toàn ảnh, pooling patch tokens, thống kê norm và variance; PCA từ embedding xuống 32–64 chiều (fit chỉ trên estimator train hoặc train fold). Dùng để nhận diện scene difficulty, ảnh khác miền, ngữ cảnh object chưa được detect.

**Nhánh dense (nâng cao):** lấy patch tokens (loại CLS/register tokens theo model API), reshape theo grid thực tế. Resize giữ tỷ lệ hoặc letterbox kích thước chia hết cho 16; lưu mapping và padding mask. Thử 640x384 hoặc 896x512; kiểm tra alignment bằng synthetic box test. Không hard-code shape nếu processor thay đổi ảnh.

- Pool patch features nằm trong predicted box, so sánh object với context xung quanh (cosine distance), tính variance trong box.
- Pool vùng ngoài hợp các box để tạo global uncovered-region embedding và thống kê; padding phải bị loại.
- Có thể học patch-level missing-objectness bằng GT unmatched boxes chỉ ở training; target xác định theo giao patch/GT, kiểm soát class imbalance. Inference dùng heatmap từ head đã học, không dùng GT. Báo cáo riêng như extension, không coi vùng ngoài box là FN mặc định.
- Với object nhỏ hơn patch, dùng ROI pooling mềm hoặc crop mở rộng làm ablation; patch features không bảo đảm định vị chính xác.

```python
# Ví dụ khởi tạo; cần được cấp quyền weights và kiểm thử phiên bản.
import torch
from transformers import AutoImageProcessor, AutoModel
model_id = 'facebook/dinov3-vits16-pretrain-lvd1689m'
processor = AutoImageProcessor.from_pretrained(model_id)
encoder = AutoModel.from_pretrained(model_id).eval().to('cuda')
# images là danh sách PIL RGB; kiểm tra resize/crop và register tokens.
with torch.inference_mode():
    inputs = processor(images=images, return_tensors='pt').to('cuda')
    out = encoder(**inputs)
    global_features = out.last_hidden_state[:, 0, :]
```

Cache global embedding bằng float16/float32, patch features chỉ giữ khi cần. Key cache = image hash + encoder revision + preprocessing config. Ví dụ 20.000 ảnh × 384 float32 ~30,7 MB global embeddings; dense 640x384 với 960 patches × 384 float16 ~0,74 MB/ảnh (~14,7 GB cho 20K), chưa tính overhead. Tốt nhất pooling ngay rồi bỏ dense map.

### 6.3. Đặc trưng kết hợp

| Nhóm | Đặc trưng | Ưu tiên |
|---|---|---|
| YOLO confidence | mean/min/std/quantile, near-threshold count | MVP |
| Box geometry | count, class histogram, area, overlap, edge-touch, small ratio | MVP |
| Image statistics | brightness, blur, contrast, dark ratio | MVP |
| DINOv3 global | CLS, PCA, patch pooling, OOD distance | Bắt buộc bản đề xuất |
| DINOv3 dense | ROI/context, uncovered-region stats | Nâng cao |
| Metadata | scene, weather, time nếu sẵn có | Ablation |
| TTA | flip/resize consistency, unmatched candidates | Nâng cao |

Entropy/top-2 margin chỉ khi có class distribution thích hợp. Không tính từ top-1 confidence giả tạo. Với P rỗng, đặt feature thiếu có flag rõ ràng, không đặt confidence=1. Fit PCA, scaling, OOD reference trên train; serialize cùng model. TTA inverse-transform tọa độ và matching ổn định; bổ sung chi phí inference.

### 6.4. LightGBM — ước lượng chất lượng và lỗi

MVP thêm classifier LightGBM nhị phân dự đoán `bad` theo GT và calibration probability trên development data; fusion cũng cập nhật p_bad. Thêm classifier thứ hai dự đoán `critical_miss` → `p_critical_miss` (isotonic trên OOF như p_bad), phục vụ luật an toàn ở mục 6.7. MVP dùng image-level feature vector: train riêng một regression model cho Q và bốn count models. Poisson objective hoặc regression không âm cho counts; giữ predicted expected count dạng thực, không làm tròn trước khi tính cost. Q clip về [0,1]. Dự đoán DELETE không vượt N_pred; RESIZE/RELABEL không vượt expected matched count. ADD >=0. Manual count suy ra từ identity N_pred-delete+add; không cần thêm count head mâu thuẫn.

Nâng cao: object-level classifiers dự đoán P(delete), P(resize), P(relabel) với resize/relabel chỉ trên matched, hoặc unconditional mutually consistent targets; aggregate probabilities và global FN estimator. Tầng image học residual bằng OOF predictions. Không cộng chi phí hai lần. Nghiên cứu MetaDetect [3], IoU-Net [4] là cơ sở cho prediction-quality estimation.

Baseline direct regression dự đoán proxy C_c, C_m hoặc delta. So sánh với operation-aware estimator. Dùng conditional mean để tối ưu expected cost; conditional median có thể tối ưu MAE, báo cáo riêng. LightGBM [6] huấn luyện nhanh trên tabular data nhưng hiệu quả cụ thể phải kiểm chứng.

### 6.5. Độ bất định và cổng gọi Jev

Dự đoán trực tiếp quantiles của delta proxy (P05/P95 cho khoảng danh nghĩa 90%), hiệu chỉnh CQR [9] trên calibration độc lập. Với residual `max(q_low-y, y-q_high)` lấy order statistic `ceil((n+1)*(1-alpha))`; nếu vượt n thì dùng cận vô hạn hoặc báo thiếu calibration. Khoảng này chỉ bao phủ proxy target dưới giả định exchangeability, không bao phủ thời gian người thật. Đo coverage/width riêng từng domain; calibration không bảo đảm khi domain shift.

Gate MVP gọi Jev khi khoảng delta chứa 0, p_bad gần ngưỡng ACCEPT hoặc base OOD score vượt ngưỡng được chọn từ validation. Nâng cao học expected value of information: `E[regret_base - regret_fusion | x]` từ OOF/validation, gọi khi lợi ích vượt chi phí gọi. Không mặc định mọi ảnh bất định đều hưởng lợi từ Jev. Giới hạn tỷ lệ gọi và ngân sách batch.

### 6.6. Jev — mô hình đánh giá bổ sung

TypeSafe AI công bố Jev 1.14 ngày 14/10/2026 có image input thử nghiệm, cần opt-in header; nhà cung cấp cảnh báo độ tin cậy multimodal còn hạn chế [10]. Đây là dependency thử nghiệm, không phải detector hay nguồn GT. Dùng typed judgments để bổ sung feature và làm baseline decision model. Kiểm tra official docs [11] và quyền API trước khi triển khai, khóa model version nếu API cho phép.

**Input:** ảnh RGB, overlay pre-label có class/ID dễ đọc, structured box summaries, metadata khả dụng, base predictions (thử có/không base scores để đo anchoring). Không gửi GT, oracle route, filenames có chứa nhãn hoặc hidden targets. Kiểm tra license BDD100K, điều khoản API và quyền truyền ảnh ra ngoài trước khi dùng ảnh; nếu không được phép chỉ dùng text summaries hoặc local fallback.

| Câu hỏi | Target chấm offline |
|---|---|
| Có ít nhất một object bị bỏ sót? | ADD > 0 |
| Có nhiều object bị bỏ sót? | ADD >= 3 (định nghĩa trước) |
| Có box thừa? | DELETE > 0 |
| Có lỗi localization đáng kể? | RESIZE > 0 |
| Có box sai class? | RELABEL > 0 |
| Có lỗi cần sửa hay không? | bad |
| Quyết định nào phù hợp? (baseline) | Oracle ACCEPT/CORRECTION/MANUAL |

Output chuẩn hóa nội bộ (không phải schema API chính thức):

```json
{"p_missing": 0.72, "p_many_missing": 0.31, "p_delete": 0.21,
 "p_resize": 0.45, "p_relabel": 0.18, "model_version": "pinned-if-available",
 "status": "ok"}
```

Jev không cần thấy raw high-dimensional DINOv3 embedding. Không coi probability của hãng là đã calibration trên BDD100K: đo Brier/ECE, reliability, AUROC; nếu cần hiệu chỉnh logistic/isotonic trên development data. Cache theo ảnh, predictions, question template hash, model version. Log latency, token usage, chi phí, error; retry giới hạn cho lỗi tạm thời, timeout, fallback base. Không lưu API key trong code/log. Không giả lập output ngẫu nhiên rồi báo như kết quả Jev thật.

**Fusion:** model LightGBM nhỏ hoặc linear residual model nhận base OOF outputs + Jev features + x, cập nhật Q, p_bad và count estimates; tính lại cả correction và manual cost từ cùng count identity. Không cộng risk penalty tùy ý vào cost đã bao gồm lỗi. Train trên representative subset gồm cả ảnh dễ/khó (ví dụ 2.000–4.000 development images); báo cáo hiệu năng trên phân bố thật và gated subset. Nếu API không khả dụng, dùng base system và tùy chọn detector disagreement/TTA làm secondary judge; không tuyên bố đã tích hợp Jev.

### 6.7. Bộ ra quyết định theo chi phí

Chính sách ba nhánh: ACCEPT chỉ khi score chất lượng cao, xác suất có lỗi nghiêm trọng thấp, ảnh không có tín hiệu OOD và **xác suất sót pedestrian/rider quan trọng ≤ 0,10** (luật an toàn cố định, không tune theo chi phí; thiếu ước lượng này thì không ACCEPT). "Sót" nghĩa là pedestrian/rider quan trọng không được đóng khung là người: bị sót (ADD), bị ghép với box lớp khác, hoặc ghép với IoU < 0,5; nhầm pedestrian ↔ rider chỉ là lỗi nghiêm trọng, không phải sót. **ACCEPT theo nguồn ước lượng:** `calibrate` kiểm cận false acceptance riêng cho ước lượng của mô hình gốc (mọi ảnh calibration) và riêng cho ước lượng đã fusion với Jev (chỉ những ảnh gate gọi và Jev trả lời thành công). Một ảnh chỉ được ACCEPT khi nguồn ước lượng của nó đã qua kiểm. Chưa calibrate thì không ACCEPT. API (chỉ mô hình gốc) và ảnh Jev lỗi (quay về mô hình gốc) dùng kết quả kiểm của mô hình gốc. Ngưỡng khởi tạo Q ≥ 0,8; p_bad ≤ 0,02; giới hạn expected operations tắt (v2.1). Q = 2ΣIoU/(|P|+|G|) nên ảnh mà mọi hộp đều đạt (IoU ~0,85–0,9) chỉ có Q ~0,85; ngưỡng 0,95 của v2.0 tự chặn ACCEPT. Expected operations đếm cả lỗi nhẹ nên chỉ là tham số tùy chọn trong lưới tune (2, 5, tắt). Đây là tham số thử nghiệm, không phải mức an toàn đã được chứng minh. Chọn ngưỡng trên validation, khóa trước final test; báo cáo risk-coverage và cận trên một phía của false acceptance rate trên calibration/test độc lập. Nếu không đủ mẫu để chứng minh rủi ro dưới giới hạn, tắt ACCEPT (fallback CORRECTION/MANUAL). Khi không ACCEPT, chọn CORRECTION nếu predicted expected delta > margin, ngược lại MANUAL. Margin không đại diện rủi ro human QA. Không suy ra xác suất có lỗi từ 1-Q.

```python
# Pseudocode inference: không truy cập GT.
p = detector(image)
x = features(image, p, dinov3(image))
base = estimator.predict(x)
final = base
if gate.should_call(base, x) and budget.available():
    judgment = jev_adapter.evaluate(image, p, base)
    if judgment.ok:
        final = fusion.predict(x, base, judgment)
counts = enforce_consistency(final.counts, len(p))
c_corr, c_manual = cost_engine(counts, len(p), profile)
if (accept_enabled and not is_ood(x) and final.quality >= tau_q
        and final.p_bad <= tau_bad and sum(counts.values()) <= tau_ops
        and final.p_critical_miss <= pi_max):
    route = 'ACCEPT'
elif c_manual - c_corr > margin:
    route = 'CORRECTION'
else:
    route = 'MANUAL'
cvat_adapter.enqueue(image, p if route != 'MANUAL' else [], route)
```

Chi phí gọi Jev đã phát sinh là sunk cost chung cho mọi route sau khi gọi; không cộng riêng vào CORRECTION để quyết định. Tính chi phí gọi trước ở gate và trong tổng chi phí policy. Nếu quy đổi tiền API/GPU sang cost unit hoặc proxy seconds, công bố tỷ lệ quy đổi và sensitivity; nếu không thì báo cáo Pareto trade-off thay vì cộng đơn vị khác nhau.

## 7. Huấn luyện và hiệu chỉnh

### 7.1. Quy trình thực hiện

1. Chốt dataset manifest, class mapping, split và seed. Khóa test set.
2. Fine-tune YOLO26s chỉ trên detector train; chọn checkpoint bằng detector validation.
3. Batch inference trên estimator train/val/cal/test, lưu P theo image_id.
4. Tạo target matching/quality/operation cho các tập; không join target vào feature inference.
5. Trích xuất handcrafted features và DINOv3 embeddings; fit preprocessing trên train.
6. Train direct regression baseline, sau đó operation-aware LightGBM. Tune số leaves, learning rate, min_data_in_leaf bằng estimator validation; sử dụng early stopping.
7. Tạo 5-fold OOF base predictions trong estimator train (mọi preprocessing fit trong fold); dùng chúng cho fusion. Chọn subset Jev theo thiết kế cố định trước khi xem test, phân tầng theo domain và predicted uncertainty.
8. Train fusion; so sánh text-only và image-assisted Jev nếu đủ quyền/nguồn lực. Khóa question templates, thresholds và cost profiles.
9. Chọn gate trên estimator validation bằng tổng proxy cost và overhead (hoặc Pareto trade-off). Sau khi khóa gate/fusion, hiệu chỉnh interval base/fusion trên calibration; nếu gate sử dụng interval thì hiệu chỉnh gate trên validation riêng, sau đó giữ nguyên gate và dùng calibration cuối để kiểm tra interval của pipeline cố định. Không tối ưu gate lặp trên final calibration/test.
10. Chạy final test một lần theo protocol đã khóa; lưu predictions trước khi đọc GT để đánh giá. Báo cáo cả trường hợp không cải thiện.

### 7.2. Thiết kế schema

| Tệp | Cột chính |
|---|---|
| `manifest.parquet` | image_id, path, split, group_id, width, height, weather, scene, time_of_day, sha256 |
| `predictions.parquet` | image_id, pred_id, xyxy, class_id, confidence, detector_version |
| `targets.parquet` | image_id, n_add, n_delete, n_resize, n_relabel, quality, proxy_corr, proxy_manual, proxy_delta, proxy_accept, bad, oracle_route |
| `features.parquet` | image_id, feature_version, numeric features, embedding columns |
| `jev_cache.jsonl` | request_hash, normalized_judgments, status, version, latency_ms, token_usage |
| `decisions.parquet` | image_id, estimated counts, Q, p_bad, costs, delta interval, route, called_jev, reason, model_version |

Tách target store khỏi inference store. Không sử dụng `image_id` làm predictor; metadata có thể là categorical feature nếu có ở inference. Train/val/test rows phải có IDs duy nhất và join 1:1 cấp ảnh.

### 7.3. Quản lý version và reproducibility

- Khóa Python, PyTorch, CUDA, Ultralytics, Transformers, LightGBM và SciPy sau khi smoke test trên máy thực. Không giả định version mới nhất luôn tương thích.
- Lưu config YAML, random seed, git commit, model hash, manifest hash và environment lock file.
- Lưu output Jev theo version thực tế trả về; nếu nhà cung cấp không cho pin hoặc model thay đổi, báo cáo giới hạn reproducibility và dùng cache để tái lập phân tích.
- Không dùng final test cho early stopping, lựa chọn feature, prompt engineering hay chọn cost profile thuận lợi.

## 8. Thiết kế thực nghiệm

### 8.1. Baselines và proposed models

| ID | Phương pháp | Mục tiêu |
|---|---|---|
| B0 | Always manual | Chi phí gán từ đầu |
| B1 | Always correction (always assisted) | Lợi ích pre-label không routing |
| B1a | Always accept | Tham chiếu coverage tối đa, không giả định đạt quality constraint |
| B1b | Binary correction/manual | Ablation giá trị của nhánh ACCEPT |
| B2 | Mean confidence threshold | Routing đơn giản; threshold tune trên val |
| B2b | Per-class calibrated confidence | Isotonic theo lớp: confidence → P(hộp đúng) trên box của estimator_train; risk ảnh = 1 − ∏ P(đúng); ngưỡng tune trên val. Baseline mạnh nhất không cần estimator |
| B3 | Count + confidence linear regression | Baseline dự đoán effort |
| B4 | YOLO26s + handcrafted + LightGBM direct | ML baseline |
| B5 | YOLO26s + operation-aware LightGBM | Giá trị phân rã lỗi |
| B6 | B5 + DINOv3 global | Giá trị embedding toàn ảnh |
| B7 | B6 + DINOv3 dense | Giá trị đặc trưng vùng/patch |
| B8 | YOLO26s + Jev direct decision | Jev độc lập |
| B9 | B7 + Jev fusion gọi toàn bộ | Giá trị bổ sung của Jev |
| B10 | B7 + adaptive Jev fusion | Hệ thống đề xuất |
| B11 | GT oracle | Min proxy cost trong các route hợp lệ theo GT, không deployable |

Nếu ngân sách giới hạn, ưu tiên B0–B6, B9–B11; B7/B8 là đối chứng nâng cao. So sánh Jev trên cùng test subset với các baseline, công bố rõ nếu không gọi được toàn bộ ảnh. Không so sánh tổng chi phí giữa các tập ảnh khác nhau.

### 8.2. Chỉ số chính

$$MAE_{proxy}=\frac{1}{N}\sum_i|\hat C_{c,i}-C_{c,i}|$$
$$TotalCost(\pi)=\sum_i C_{i,\pi(x_i)}$$
$$Saving_{proxy}(\pi,B)=100\cdot\frac{TotalCost(B)-TotalCost(\pi)}{TotalCost(B)}$$
$$Regret(\pi)=\frac{1}{N}\sum_i[C_{i,\pi(x_i)}-C_{i,oracle_i}]$$

Dùng $C_{i,a}$ theo mục 4.4 (ACCEPT có rework nếu sai) trong TotalCost và Regret; báo cáo thêm raw cost trước rework. Các policy chỉ được xem là đạt mục tiêu nếu thỏa quality constraint đã khóa. Báo cáo saving tuyệt đối và phần trăm so với cả always-manual và always-assisted. Chi phí route lấy từ target GT của phương thức được chọn, **không lấy predicted cost để tự chấm**. Nếu baseline total bằng 0, saving % không xác định. Báo cáo overhead GPU/API riêng hoặc quy đổi thống nhất theo mục 6.7.

$$GapClosed(\pi)=\frac{TotalCost(B2b)-TotalCost(\pi)}{TotalCost(B2b)-TotalCost(oracle)}$$

chỉ tính cho policy đạt quality constraint (policy ACCEPT liều có thể có chi phí thấp).

Tách regret thành hai phần cộng lại bằng Regret: phần do quyết định ACCEPT (ACCEPT sai hoặc bỏ lỡ ACCEPT, ảnh mà policy hoặc oracle chọn ACCEPT) và phần do chọn CORRECTION/MANUAL (ảnh cả hai đều không ACCEPT). Bảng `correction_manual_near_tie.csv` chia ảnh không-ACCEPT theo |C_m − C_c dự đoán| (0/5/10/25/50 giây) và báo tỷ lệ chọn sai cùng regret trên estimator_val và final_test. Chọn theo Δ kỳ vọng là tối ưu cho tổng chi phí vì chi phí tuyến tính theo số thao tác; chỉ đổi margin nếu bảng trên estimator_val cho thấy regret đáng kể gần hòa, rồi khóa trước final_test.

| Metric phụ | Mục đích |
|---|---|
| MAE từng count, RMSE, mean bias | Sai số thao tác và chi phí |
| Quality MAE, Spearman | Chất lượng và ranking |
| AUROC/AUPRC, Brier/ECE | Phát hiện lỗi và calibration |
| Routing accuracy, balanced accuracy, macro-F1 | So với oracle 3 lớp; tie rule cố định |
| Acceptance coverage | Số ảnh ACCEPT / tổng ảnh |
| False acceptance rate | Số ảnh ACCEPT có bad=1 / số ảnh ACCEPT; nếu không ACCEPT thì N/A |
| False acceptance incidence | Số ảnh ACCEPT có bad=1 / tổng ảnh |
| Risk–coverage, critical FN recall | Trade-off tự động hóa và lỗi, đặc biệt pedestrian/rider |
| Interval coverage, width | Độ tin cậy của proxy interval |
| Jev call rate, timeout rate | Hiệu quả adaptive gate |
| Latency p50/p95, GPU-hours, API cost | Tài nguyên thực tế |
| Detector mAP50-95, recall | Chất lượng pre-label ban đầu |

Final label quality mô phỏng: giữ nguyên P với ACCEPT, giả định CORRECTION/MANUAL đưa về GT; đo F1/recall/matched IoU và residual errors trước rework, riêng nhóm ACCEPT và toàn bộ tập. Final label quality không thể dùng để chứng minh chất lượng human annotation nếu simulator chỉnh trực tiếp về GT (kết quả hoàn hảo là do thiết kế). Nếu cần, mô phỏng bounded edit budget và đo residual F1/recall với giả định thứ tự/khả năng sửa được công bố; không coi đó là human outcome.

### 8.3. Ablation và domain shift

- Tắt DINOv3 toàn bộ; global only; global+dense; so sánh cùng feature và detector cố định.
- Tắt image statistics, metadata, TTA; so sánh ảnh có/không GT metadata khả dụng.
- Direct proxy regression vs operation-aware; image-level vs hierarchical object-level; có/không FN head.
- Không Jev, Jev text-only, Jev image input, Jev không thấy base score, fusion full-call, selective-call. Đối chứng thêm TTA hoặc detector thứ hai để không quy mọi cải thiện cho Jev.
- Random gate cùng call rate, uncertainty gate, value-of-information gate: kiểm tra lợi ích thật của chính sách gọi.
- Day/night, rainy/clear, city/highway, density quartiles: subgroup metrics và số mẫu. Với unseen-domain test, train estimator không chứa domain mục tiêu và dùng calibration in-domain hoặc riêng biệt được mô tả; không gọi subgroup test là OOD thật.
- YOLO26n/s/m (nếu đủ GPU): tái sinh targets/features và kiểm tra estimator transfer; đánh giá có/không recalibration.

### 8.4. Sensitivity analysis không cần người thật

| Tham số | Fast giả lập | Base giả lập | Careful giả lập |
|---|---:|---:|---:|
| Scan | 3 | 5 | 10 |
| Verify | 1 | 2 | 4 |
| ADD | 7 | 10 | 25 |
| DELETE | 1 | 1,5 | 3 |
| RESIZE | 2 | 4 | 8 |
| RELABEL | 1 | 2,5 | 5 |

Chạy 1.000 bộ trọng số lấy mẫu trong các khoảng trên, seed cố định; bổ sung kịch bản trọng số tương quan và scan phụ thuộc mật độ. Đây là stress test giả định, không phải phân bố hành vi con người được đo. Báo cáo median/P5/P95 savings, tỷ lệ thắng baseline, worst-case regret. Thử ngưỡng ACCEPT, giới hạn false acceptance, chi phí overhead ACCEPT và chất lượng theo domain; báo cáo coverage cùng risk. Thử IoU matching 0,1/0,2/0,3/0,5 và KEEP 0,7/0,85/0,9; hệ số phạt ACCEPT sai λ = 1/1,5/2/3; định nghĩa `bad` nghiêm trọng vs chặt (`build-targets --bad-definition any`). Kịch bản **pre-label nhiễu khó sửa**: giữ bảng base, tăng verify/delete theo các cặp (2; 1,5), (4; 3), (6; 4), (8; 4), (9,5; 5). Với mỗi cặp, báo cáo tỷ lệ MANUAL của oracle và policy, saving và regret (`sensitivity/noisy_prelabel_<variant>.csv`, biểu đồ trên dashboard). Ngưỡng box thừa để MANUAL rẻ hơn giảm từ ~70% (verify 2) xuống ~29% (verify 6) và ~14% (verify 8). Mục đích: kiểm tra policy có tự chuyển sang MANUAL đúng lúc khi sửa khó hơn giả định. Khi thay target definition, phân biệt đánh giá zero-shot transfer với retrain. Nếu thay cost weights mà giữ taxonomy cố định, operation-aware counts tái sử dụng được; direct cost baseline phải được huấn luyện tương ứng hoặc nhận cost profile làm input.

### 8.5. Thống kê và báo cáo

Dùng paired bootstrap theo image/group (ví dụ 2.000 resamples) cho chênh lệch MAE, saving và regret giữa policies; báo cáo 95% CI. Với nhiều phép so sánh, khai báo primary comparison B10 vs B7/B6 trước, các comparison còn lại exploratory hoặc điều chỉnh Holm. Bootstrap đo bất định do lấy mẫu ảnh, không đo bất định của trọng số human cost. Báo cáo nhiều seed cho training nếu đủ tài nguyên. Không đặt mục tiêu phần trăm cải thiện thành kết quả mặc định.

Bảng kết quả để điền sau khi chạy:

| Method | Proxy MAE | Cost/ảnh | Saving vs manual | Saving vs assisted | Regret | Call rate | Latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| B0 | — | TBD | 0% | TBD | TBD | 0% | TBD |
| B1 | — | TBD | TBD | 0% | TBD | 0% | TBD |
| B6 | TBD | TBD | TBD | TBD | TBD | 0% | TBD |
| B9 | TBD | TBD | TBD | TBD | TBD | 100%* | TBD |
| B10 | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| Oracle | — | TBD | TBD | TBD | 0 | 0% | — |

*100% số ảnh thuộc tập đánh giá Jev, nếu API khả dụng; log failures riêng.

## 9. Sản phẩm và giao diện

### 9.1. Dashboard Streamlit

- Trang Overview: tổng ảnh, quality distribution, proxy MAE, saving vs hai baseline, routing distribution, API calls, latency.
- Trang Image inspection: ảnh gốc, pre-label overlay, confidence, predicted quality, predicted ADD/DELETE/RESIZE/RELABEL, costs/interval, route, reason và Jev status.
- Trang Offline evaluation: GT overlay chỉ cho dataset có GT, matching errors, actual proxy target vs predicted, confusion matrix; không hiển thị GT như input cho inference.
- Trang Experiments: baselines, ablations, subgroup results, cost profile sliders, sensitivity charts.
- Trang Batch inference: nhận ảnh hoặc manifest, export predictions và route JSON/CSV; đẩy batch sang CVAT theo ba route; hiển thị task/job ID và trạng thái đồng bộ. CVAT là thành phần chính thức của sản phẩm, không cần người thật để chạy benchmark.

### 9.2. Tích hợp CVAT — công cụ gán nhãn chính thức

Sử dụng CVAT hiện có hoặc triển khai self-hosted bằng Docker Compose. Dùng CVAT SDK/REST API, pin SDK tương thích server. Tài liệu chính thức [16–18] hỗ trợ tạo task từ ảnh và import annotation. Không cần viết lại giao diện editor.

| Route | Task CVAT | Nhãn ban đầu | Trạng thái nghiệp vụ trong ứng dụng |
|---|---|---|---|
| ACCEPT | Nhóm ACCEPT | Giữ nguyên P | `auto_accepted_candidate` (chưa QA người thật) |
| CORRECTION | Nhóm CORRECTION | Import P để sửa | `pending_correction` |
| MANUAL | Nhóm MANUAL | Không import P | `pending_manual` |

Tạo một CVAT project với 10 rectangle labels đúng mapping BDD100K; nhóm ảnh theo batch và route, tạo task riêng cho mỗi nhóm không rỗng. SDK tạo jobs theo segment size; không giả định một ảnh tương ứng một job. Lưu `image_id ↔ task_id ↔ frame_index ↔ job_id` dựa trên metadata server, tên ảnh duy nhất và checksum. Dùng CVAT XML ảnh hoặc format COCO được phiên bản server hỗ trợ; tọa độ pixel gốc, clip hợp lệ, kiểm tra class mapping. Confidence/quality/route lưu sidecar JSON hoặc attribute đã khai báo; không giả định CVAT có sẵn các trường ALCE.

Adapter có các hàm `ensure_project`, `create_routed_tasks`, `import_predictions`, `sync_task_status`, `export_annotations`; retry có giới hạn, idempotency bằng batch_id + route + model_version, kiểm tra trạng thái import trước retry để không nhân bản box. Không upload GT vào project inference. Chỉ project sandbox mô phỏng riêng được phép dùng GT để kiểm tra round-trip; đánh dấu rõ `SIMULATED`, không tự đặt job completed/accepted như đã được người thật duyệt. Không tự xóa hoặc ghi đè task đã có chỉnh sửa.

```mermaid
flowchart LR
    A[Decision Engine] --> B[CVAT Adapter]
    B --> C[ACCEPT task: giữ nguyên P]
    B --> D[CORRECTION task: import P]
    B --> E[MANUAL task: rỗng]
    C --> F[CVAT project]
    D --> F
    E --> F
    F --> G[Export và đồng bộ trạng thái]
    G --> H[Dashboard và provenance]
```

Smoke test tự động với 20–50 ảnh: tạo task mỗi route, kiểm tra số ảnh, label mapping, tọa độ, số box, MANUAL rỗng, import/export round-trip, retry không trùng. Benchmark offline vẫn chạy từ GT simulator, độc lập CVAT; CVAT dùng để chứng minh tích hợp sản phẩm chứ không thu thời gian người thật. Nếu sau này có nhãn thực đã QA, có thể dùng chúng cho feedback/retraining, ngoài phạm vi nghiên cứu hiện tại.

### 9.3. API nội bộ đề xuất

`POST /predict`: nhận ảnh và cost_profile_id, trả về kết quả. `POST /batch`: chạy job batch nội bộ; `GET /jobs/{id}`: tiến độ; `GET /metrics`: đọc báo cáo đã tính. Không bắt buộc FastAPI ở MVP; có thể dùng CLI + Streamlit gọi Python modules.

```json
{
  "image_id": "demo_001",
  "quality_score": 0.78,
  "n_predictions": 10,
  "expected_errors": {"add": 2.0, "delete": 1.0, "resize": 3.0, "relabel": 1.0},
  "expected_operations": 7.0,
  "estimated_gt_count": 11.0,
  "proxy_correction_seconds": 61.0,
  "proxy_manual_seconds": 115.0,
  "proxy_delta_seconds": 54.0,
  "proxy_delta_interval_90": [20, 85],
  "p_bad": 0.91,
  "proxy_accept_seconds": 0.0,
  "route": "CORRECTION",
  "cvat_sync_status": "pending",
  "jev_called": false,
  "reason": "POSITIVE_EXPECTED_SAVING",
  "cost_profile": "base_v1",
  "disclaimer": "Simulated costs, not measured human annotation time"
}
```

JSON minh họa theo công thức mục 4 (không phải output chạy model). Khoảng dự đoán minh họa, chưa calibration.

## 10. Kỹ thuật triển khai

### 10.1. Tech stack

| Layer | Công nghệ |
|---|---|
| ML/DL | Python, PyTorch, Ultralytics YOLO26, Hugging Face Transformers DINOv3 |
| Tabular ML | LightGBM, scikit-learn |
| Matching | SciPy, NumPy |
| Vision processing | OpenCV, Pillow |
| Storage | Parquet/PyArrow, SQLite cho job/cache metadata |
| Jev integration | Official API/SDK, adapter riêng, server-side secrets |
| Uncertainty | LightGBM quantile + CQR tự triển khai có unit tests |
| Evaluation | Pandas, scikit-learn, pycocotools nếu phù hợp schema |
| UI/API | Streamlit, FastAPI (tùy chọn) |
| Annotation | CVAT self-hosted/hiện có, cvat-sdk, REST API |
| Tracking | MLflow hoặc local run manifests |
| Reproducibility | Git, YAML, lock file, pytest, Docker tùy chọn |

### 10.2. Cấu trúc thư mục

```text
auto-label-correction-estimator/
├── README.md
├── pyproject.toml
├── .env.example
├── configs/
│   ├── dataset.yaml
│   ├── bdd100k.yaml
│   ├── detector.yaml
│   ├── dinov3.yaml
│   ├── matching.yaml
│   ├── cost_profiles.yaml
│   ├── estimator.yaml
│   ├── routing.yaml
│   └── cvat.yaml
├── data/                         # gitignore raw data và caches
│   ├── raw/
│   ├── manifests/
│   ├── predictions/
│   ├── targets/
│   └── features/
├── src/alce/
│   ├── data/{prepare.py,splits.py,schema.py}
│   ├── detectors/{train.py,infer.py}
│   ├── matching/{iou.py,hungarian.py,taxonomy.py}
│   ├── simulator/{cost.py,targets.py}
│   ├── features/{handcrafted.py,dinov3.py,dense_pooling.py,tta.py}
│   ├── estimators/{base.py,counts.py,quality.py,uncertainty.py,fusion.py}
│   ├── judges/{jev_adapter.py,questions.py,cache.py}
│   ├── routing/{gate.py,policy.py,budget.py}
│   ├── annotation/{cvat_adapter.py,formats.py,sync.py}
│   ├── evaluation/{metrics.py,policy_replay.py,bootstrap.py,sensitivity.py}
│   └── pipeline.py
├── scripts/                      # CLI orchestration từng stage
├── models/                       # checkpoint, preprocessing, manifests
├── experiments/                  # metrics, configs, run artifacts
├── tests/
├── api/main.py
└── dashboard/app.py
```

### 10.3. Pipeline chạy theo stage

Các lệnh dưới đây là **giao diện CLI dự kiến cần tự triển khai**, không phải script đã được cung cấp trong tài liệu.

```bash
python -m alce.pipeline prepare --config configs/dataset.yaml
python -m alce.pipeline train-detector --config configs/detector.yaml
python -m alce.pipeline predict-detector --splits estimator_train,val,cal,test
python -m alce.pipeline build-targets --config configs/matching.yaml
python -m alce.pipeline extract-features --config configs/dinov3.yaml
python -m alce.pipeline train-estimator --config configs/estimator.yaml
python -m alce.pipeline collect-jev --split estimator_train
python -m alce.pipeline train-fusion
python -m alce.pipeline tune-gate --split val
python -m alce.pipeline calibrate --split cal
python -m alce.pipeline evaluate --split test
python -m alce.pipeline sensitivity
python -m alce.pipeline export-cvat --config configs/cvat.yaml --split demo
streamlit run dashboard/app.py
```

### 10.4. Kiểm thử và bảo mật

- Unit tests: IoU, dummy matching, error taxonomy, cost, route tie, projection counts, empty predictions, DINO patch alignment, quantile order, timeout fallback; ACCEPT risk gate và oracle ba nhánh.
- Integration tests: chạy 20–50 ảnh end-to-end; verify dataset splits không giao nhau, export schema, CVAT round-trip và idempotency, cache invalidation, train/inference feature parity.
- Regression test: cùng inputs/config/cache phải cho metrics lặp lại trong tolerance; GPU nondeterminism ghi nhận nếu có.
- Kiểm tra inference không mở file GT; API key chỉ ở environment/secrets; không log ảnh base64 hoặc credentials không cần thiết.
- Tuân thủ license YOLO26 (AGPL-3.0 hoặc Enterprise theo tài liệu), DINOv3 License, BDD100K terms và Jev terms; xin quyền weights và quyền gửi ảnh trước khi gọi API. Không đưa raw dataset/model weights vào repository công khai nếu không được phép.

## 11. Roadmap và tài nguyên

### 11.1. Kế hoạch 10 tuần (có thể rút còn 8 tuần nếu dùng subset và bỏ dense/TTA nâng cao)

| Tuần | Nhiệm vụ | Deliverable / tiêu chí hoàn thành |
|---|---|---|
| 1 | Chốt RQ, dataset, môi trường và license | Manifest, class mapping, split, smoke test YOLO26/DINOv3/Jev access và CVAT SDK |
| 2 | Fine-tune YOLO26s | Checkpoint + detector validation report |
| 3 | Batch pre-label, Hungarian, cost simulator | Target tables, unit tests pass, examples đối sánh |
| 4 | Handcrafted + DINOv3 global | Feature cache, no-GT checks, shape tests |
| 5 | LightGBM direct/operation-aware | B3–B6, OOF predictions, validation report |
| 6 | Jev benchmark + dense features nếu đủ compute | Normalized judgment cache, AUROC/calibration, B7/B8 |
| 7 | Fusion và gate | B9/B10 trên val, timeout fallback, locked policies |
| 8 | CQR, final offline test | Metrics, paired CI, oracle comparison |
| 9 | Sensitivity/ablation/domain shift | Robustness report, compute overhead |
| 10 | Dashboard, CVAT integration, docs, demo | Reproducible pipeline, source code, báo cáo cuối |

Mốc V1 (tuần 5): YOLO26s + DINOv3 global + proxy + LightGBM + rule routing. V2 (tuần 7): Jev và fusion. V3 (tuần 10): adaptive gate, evaluation và demo. Nếu Jev không khả dụng hoặc không cải thiện, V1 vẫn hoàn chỉnh và kết quả âm được báo cáo.

### 11.2. Tài nguyên dự kiến

| Tài nguyên | MVP subset 10–20K | Full research |
|---|---|---|
| GPU | 12 GB VRAM, batch nhỏ | 24 GB VRAM thuận tiện hơn |
| RAM | 16 GB | 32–64 GB |
| SSD | 50–100 GB | 150–250 GB, tăng nếu lưu dense cache |
| Compute | 20–60 GPU-hours dự trù | 50–180 GPU-hours dự trù |
| Human annotator | 0 | 0 |
| Jev API | thử 50–100 ảnh trước, rồi representative subset | tùy quota/budget và quyền gửi ảnh |

Đây là ước lượng quy hoạch, không phải benchmark đã đo. Đo throughput 100–500 ảnh và một số training batches/epoch trên GPU thực để cập nhật. Cache DINO features và predictions; giới hạn số detector variants. API cost dựa trên usage và pricing chính thức tại thời điểm chạy; không hard-code giá chưa kiểm chứng.

## 12. Rủi ro và tiêu chí hoàn thành

| Rủi ro | Giảm thiểu |
|---|---|
| GT không chứa thời gian thật | Chỉ tuyên bố proxy effort và simulated saving; sensitivity |
| GT noise / bỏ sót annotation | Kiểm tra schema, sample audit offline, báo cáo GT là reference chứ không tuyệt đối đúng |
| Detector leakage | Split độc lập, OOF stacking, kiểm tra hash |
| DINOv3 không giúp dự đoán lỗi | Ablation, global/dense so sánh, giữ baseline |
| Jev multimodal experimental | Benchmark trước, text-only/fallback, version/cache |
| DINOv3 weights/API access | Kiểm tra tuần 1; không báo kết quả giả nếu thiếu quyền |
| Model confidence sai calibration | Brier/ECE, CQR, domain analysis |
| API tốn chi phí hơn lợi ích | Value-of-information gate, call budget, Pareto analysis |
| Cost weights thiên lệch | Profile grid, Monte Carlo, minimum-cost matching sensitivity |
| Quá nhiều module | Hoàn thành V1 trước; dense, TTA, FastAPI là extensions |
| ACCEPT sai / thiếu dữ liệu calibration | Tắt ACCEPT khi không đạt risk constraint; báo cáo coverage và lỗi bỏ sót |
| CVAT import sai frame hoặc trùng box | Mapping theo metadata, idempotency, round-trip test |
| Final quality bị đánh giá vòng tròn | Không tuyên bố human quality từ simulator tự sửa về GT |

### Definition of Done

- [ ] Dataset manifest và split tái lập được, không có giao giữa detector train và estimator/test.
- [ ] YOLO26s sinh pre-label hợp lệ; có detector metrics.
- [ ] GT matching + simulator pass edge cases và tạo đủ target.
- [ ] DINOv3 global features hoạt động, cache và preprocessing được version hóa.
- [ ] LightGBM dự đoán quality, từng loại lỗi và hai chi phí khi không có GT.
- [ ] Routing policy chạy end-to-end với ACCEPT/CORRECTION/MANUAL; có oracle offline và kiểm soát false acceptance.
- [ ] CVAT Adapter tạo đúng ba nhóm task, import/export round-trip và không đưa GT vào project inference.
- [ ] Có comparison B0/B1/B2/B4/B5/B6 tối thiểu và sensitivity analysis.
- [ ] Jev/fusion/gate được benchmark nếu có quyền; fallback được kiểm thử và kết quả âm được báo cáo.
- [ ] Có held-out metrics, CI, domain breakdown, compute cost và ablation DINOv3/Jev.
- [ ] Dashboard và hướng dẫn chạy lại; báo cáo rõ giới hạn proxy, không sử dụng người thật.

Mục tiêu kỹ thuật là giảm proxy MAE/regret và chi phí mô phỏng so với baseline. Không đặt điều kiện tốt nghiệp là Jev nhất định phải cải thiện; kết quả không cải thiện vẫn trả lời RQ nếu thiết kế thực nghiệm hợp lệ.

## 13. Đóng góp và tài liệu tham khảo

### 13.1. Đóng góp nghiên cứu dự kiến

1. GT-derived operation supervision cho bài toán ước lượng chi phí sửa nhãn không có human timestamps.
2. Kết hợp YOLO26s và DINOv3 global/dense features để kiểm chứng khả năng dự đoán lỗi, đặc biệt FN.
3. Operation-aware cost model cho phép đổi trọng số mà không train lại count estimator.
4. Hybrid statistical/typed-judgment fusion và selective Jev gate theo uncertainty/expected value of information.
5. Benchmark offline có oracle ba nhánh, risk–coverage, ablation, domain shift và sensitivity analysis; tích hợp CVAT để kiểm chứng khả năng triển khai.

Các thành phần riêng lẻ không được tuyên bố là hoàn toàn mới; novelty là giả thuyết về thiết kế kết hợp và bằng chứng thực nghiệm. Cần literature review bổ sung nếu muốn công bố khoa học.

### 13.2. Nguồn tham khảo ưu tiên

[1] Yu et al. (2020), *BDD100K: A Diverse Driving Dataset for Heterogeneous Multitask Learning*, CVPR. [Paper](https://openaccess.thecvf.com/content_CVPR_2020/html/Yu_BDD100K_A_Diverse_Driving_Dataset_for_Heterogeneous_Multitask_Learning_CVPR_2020_paper.html) · [Official repository](https://github.com/bdd100k/bdd100k) · [Annotation format](https://github.com/bdd100k/bdd100k/blob/master/doc/source/format.rst).

[2] Bolya et al. (2020), *TIDE: A General Toolbox for Identifying Object Detection Errors*, ECCV. https://arxiv.org/abs/2008.08115

[3] Schubert, Kahl & Rottmann (2021), *MetaDetect: Uncertainty Quantification and Prediction Quality Estimates for Object Detection*, IJCNN. https://arxiv.org/abs/2010.01695

[4] Jiang et al. (2018), *Acquisition of Localization Confidence for Accurate Object Detection*, ECCV. https://arxiv.org/abs/1807.11590

[5] Papadopoulos et al. (2017), *Extreme Clicking for Efficient Object Annotation*, ICCV. https://arxiv.org/abs/1708.02750 — thời gian annotation theo protocol riêng, không phải cost ground truth của dự án.

[6] Ke et al. (2017), *LightGBM: A Highly Efficient Gradient Boosting Decision Tree*, NeurIPS. https://papers.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html

[7] Ultralytics (2026), *YOLO26 documentation* — tài liệu kỹ thuật nhà cung cấp. https://docs.ultralytics.com/models/yolo26/ · https://docs.ultralytics.com/tasks/detect/

[8] Siméoni et al. (2025), *DINOv3*, arXiv:2508.10104. https://arxiv.org/abs/2508.10104 · [Official repository](https://github.com/facebookresearch/dinov3) · [Model card](https://github.com/facebookresearch/dinov3/blob/main/MODEL_CARD.md) · [ViT-S/16 weights](https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m).

[9] Romano, Patterson & Candès (2019), *Conformalized Quantile Regression*, NeurIPS. https://arxiv.org/abs/1905.03222

[10] TypeSafe AI (14/10/2026), *Jev: For the builders AND dreamers* — công bố tính năng image input thử nghiệm. https://typesafe.ai/blog/jev-1-14

[11] TypeSafe AI, official API documentation. https://docs.typesafe.ai/ · https://docs.typesafe.ai/go/images — cần kiểm tra schema, quota, version và access khi triển khai.

[12] *ObjectLab: Automated Diagnosis of Mislabeled Images in Object Detection Data* (2023), arXiv. https://arxiv.org/abs/2309.00832

[13] Küppers et al. (2020), *Multivariate Confidence Calibration for Object Detection*, CVPR Workshops. https://arxiv.org/abs/2004.13546

[14] Su et al. (2012), *Crowdsourcing Annotations for Visual Object Detection*. https://vision.stanford.edu/pdf/bbox_submission.pdf

[15] Papadopoulos et al. (2016), *We Don't Need No Bounding-Boxes*, CVPR. https://arxiv.org/abs/1602.08405

Nguồn [7], [8] (paper/repository/model card), [10] và [1] (schema/repository) được đối chiếu trực tiếp khi lập kế hoạch; các nghiên cứu nền tảng còn lại là danh mục tham khảo từ thiết kế trước, cần đọc toàn văn khi viết luận văn. Chưa gọi API, tải model weights, train hoặc benchmark trong tài liệu này.

---

## Nguồn bổ sung về CVAT

[16] CVAT, Task recipes (SDK). https://docs.cvat.ai/docs/api_sdk/sdk/examples/tasks/

[17] CVAT, Import annotations and data. https://docs.cvat.ai/docs/dataset_management/import-datasets/

[18] CVAT, Annotation recipes (SDK). https://docs.cvat.ai/docs/api_sdk/sdk/examples/annotations/

Các nguồn CVAT được đối chiếu khi cập nhật phiên bản 2.0; chưa chạy server hoặc kiểm tra SDK thực tế.

### 13.3. Thay đổi v2.1 (08/12/2026, trưởng nhóm duyệt)

| Thay đổi | Lý do |
|---|---|
| `bad` = lỗi nghiêm trọng; giữ `bad_any` để báo cáo | Định nghĩa chặt làm gần như mọi ảnh BDD thành bad, ACCEPT suy biến |
| Q ≥ 0,8, p_bad ≤ 0,02, tắt giới hạn expected operations; lưới tune mới | Q ≥ 0,95 và ops ≤ 0,1 không đạt được kể cả khi ảnh đúng |
| Rework ACCEPT sai × λ = 2 | Với λ = 1, always-ACCEPT có chi phí bằng oracle |
| Luật an toàn p_critical_miss ≤ 0,10 (lấy lại π_max của plan v1) | Plan v2.0 chỉ báo cáo critical FN recall, không chặn |
| Baseline B2b + chỉ số GapClosed | B2 (confidence trung bình) quá yếu để làm mốc |
| ACCEPT chỉ cho nguồn ước lượng (gốc / fusion) đã qua calibrate; chưa calibrate thì không ACCEPT | Trước đây `calibrate` không khóa gì: `decide`/API vẫn ACCEPT khi chưa hiệu chỉnh, và API dùng mô hình gốc với cận đo trên fusion |
| `critical_miss` gồm pedestrian/rider bị ghép với lớp khác hoặc lệch IoU < 0,5 | Ghép hộp không phân biệt lớp nên người bị gán là "car" thành RELABEL, không phải ADD |
| Tách regret ACCEPT vs CORRECTION/MANUAL; bảng gần hòa | Biết lợi ích và sai đến từ đâu |
| Ghi rõ MANUAL hiếm (N_add triệt tiêu trong C_m − C_c) + kịch bản pre-label nhiễu | Với bảng chi phí gốc, CORRECTION gần như luôn rẻ hơn; cần biết MANUAL có lợi từ đâu |

## Chốt kiến trúc và thứ tự bắt đầu

**YOLO26s sinh nhãn → DINOv3 cung cấp đặc trưng thị giác → LightGBM ước lượng chất lượng và từng loại lỗi → Cost Engine tính chi phí mô phỏng → Gate chọn có cần Jev hay không → Fusion cập nhật ước lượng → Policy chọn ACCEPT/CORRECTION/MANUAL → CVAT Adapter tạo task tương ứng.**

GT chỉ dùng để tạo target và chấm offline. Việc sử dụng DINOv3, Jev và gate có ý nghĩa nghiên cứu khi được so sánh với baseline không có chúng. Trước khi code, chốt subset/VRAM, quyền sử dụng weights/API và ảnh, matching thresholds, cost profiles và primary metric. Bắt đầu bằng module data + matching + simulator, sau đó YOLO26s/DINOv3 và LightGBM; tích hợp Jev sau khi baseline đã ổn định.
