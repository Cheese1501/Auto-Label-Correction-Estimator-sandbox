# ALCE V3 · Báo cáo thực nghiệm

## Thiết lập

BDD100K gồm 45.011 detector_train, 4.987 detector_val, 11.963 estimator_train, 3.972 estimator_val, 3.926 calibration và 10.000 final_test, cùng bốn ảnh loại khỏi nghiên cứu. Ở bốn tập downstream, số ảnh có GT Manual theo thứ tự là 33, 20, 12 và 32, trong đó số ảnh hòa lần lượt là 8, 5, 3 và 10. Không oversampling tập kiểm thử. Phương pháp dùng chung YOLO26s đã khóa, ngưỡng pre-label 0,25 và profile mặc định `base_v1`. Các nhóm cảnh, thời tiết và ngày đêm trong manifest phục vụ phân tích ngoại tuyến, không dùng làm input estimator.

Thực nghiệm đã chạy smoke 150 ảnh ngẫu nhiên có seed cố định, sau đó chấm đủ 10.000 ảnh bằng đặc trưng đã lưu. B4–B7 tái sử dụng checkpoint và dự đoán gốc. Năm ablation mới huấn luyện với cùng split, profile và loại mô hình thao tác, dùng ngân sách boosting tối đa 450 vòng và early stop 45 vòng. So sánh B5/B6/B7 là cặp dùng chung quy trình huấn luyện lịch sử. Không thể quy mọi khác biệt giữa các ablation mới và B5–B7 riêng cho nhóm đặc trưng do ngân sách training khác nhau.

## Kết quả chính

| Chỉ tiêu | Lịch sử B7, ba luồng | V3 B5, hai luồng |
| --- | ---: | ---: |
| Ảnh kiểm thử | 10.000 | 10.000 |
| Chi phí đề xuất (giây mô phỏng/ảnh) | 124,8208 | 124,8208 |
| Chi phí luôn gán từ đầu | 190,5260 | 190,5260 |
| Chi phí luôn dùng AI để kiểm tra/sửa | 124,8208 | 124,8208 |
| Oracle theo giả định của phiên bản | 103,2524 | 124,8065 |
| Tiết kiệm so với luôn gán từ đầu | 34,4862% | 34,4862% |
| Tiết kiệm thêm so với luôn dùng AI hỗ trợ | 0% | 0% |
| MAE chi phí AI hỗ trợ | 25,7237 | 25,8120 |
| Phân bố đầu ra | 10.000 CORRECTION | 9.991 AI_ASSISTED, 9 MANUAL |
| Jev tự động | 0 | 0 |

Độ chính xác ba luồng lịch sử 75,42% và độ chính xác hai luồng 99,77% dùng hai định nghĩa Oracle khác nhau. V3 có balanced accuracy 64,06%, macro F1 71,89%, recall Manual 28,13% (KTC chính xác 95% theo đếm ảnh 13,75%–46,75%), precision Manual 100% trên 9 quyết định. Cả 9 đều là ca hòa. Recall trên 22 ca gán từ đầu rẻ hơn thực sự là 0%. Confusion theo hàng Oracle và cột ALCE là `[[9968, 0], [23, 9]]`. Mốc luôn dùng AI hỗ trợ đạt balanced accuracy 50% và cùng tổng chi phí 1.248.208 giây mô phỏng. Oracle hai luồng có thể tiết kiệm thêm khoảng 0,0115% so với mốc này. Regret của V3 là 143 giây tổng, 0,0143 giây/ảnh. Những giá trị chi phí và tiết kiệm dùng mô hình giả định, so với chênh lệch thời gian đo được ở annotator thì hiện chưa có dữ liệu.

Sai số V3 của AI hỗ trợ, Manual và Δ lần lượt MAE 25,812 / 28,874 / 8,787 giây, RMSE 36,274 / 40,354 / 11,919 và Spearman 0,872 / 0,917 / 0,940. MAE thao tác Add/Delete/Resize/Relabel lần lượt 2,513 / 0,916 / 1,361 / 0,343. MAE chất lượng 0,067 trên thang 0–1.

| Phương pháp (cùng GT) | MAE Δ (s) | Regret tổng (s) |
| --- | ---: | ---: |
| Luôn gán từ đầu | — | 657.195 |
| Luôn dùng AI hỗ trợ | — | 143 |
| Theo confidence, ngưỡng fit estimator_val | — | 198 |
| Theo số khung, ngưỡng fit estimator_val | — | 143 |
| A · Hồi quy hai chi phí riêng | 9,755 | 169 |
| B · Dự đoán thao tác B5, chọn cho phục vụ | 8,787 | 143 |
| C · Hồi quy Δ trực tiếp | 8,873 | 143 |
| D · Phân loại theo chi phí, trọng số theo \|Δ\| | — | 1.648,5 |
| E · Trung bình Δ của B và C | 8,736 | 143 |
| Oracle | — | 0 |

C và E đều chọn AI hỗ trợ cho 10.000 ảnh, nên MAE tốt hơn không làm lợi ích phân luồng tăng. Trên estimator_val, B5/B6/B7, C và E cùng regret 76,5 giây. B5 được chọn trong nhóm operation vì hỗ trợ nhiều profile, có đủ đầu dự đoán và không cần embedding khi phục vụ. D làm tăng regret lên 546,5 giây trên validation. Kết quả final test không dùng để chọn cấu hình.

## DINOv3

Checkpoint `facebook/dinov3-vits16-pretrain-lvd1689m` revision `114c1379950215c8b35dfcd4e90a5c251dde0d32`. SHA-256 tệp weights trong cache khớp cấu hình `4610ad75…f91d`. Ảnh resize thẳng 640×352, RGB, chuẩn hóa ImageNet. Mô hình lấy CLS và 880 patch tokens, bỏ bốn register tokens. Global gồm CLS 384 chiều, trung bình patch 384 chiều và 4 thống kê. Dense gồm vector vùng chưa phủ 384 chiều và 9 thống kê ROI/context. PCA giữ 32 thành phần mỗi khối embedding trên tập train rồi ghép với đặc trưng vô hướng. Alignment xác minh bằng ID, số pre-label và phiên bản cache. Ở final có 0 dòng vector embedding không hữu hạn, 0 chiều bất biến và 2 dòng vector trùng theo mỗi nhóm. Chín dòng dense có thống kê vùng trống tương ứng ảnh rỗng pre-label. Gain của bốn đầu thao tác dùng DINOv3 15,1% với B6 và tổng 16,9% với B7.

| Bộ đặc trưng | MAE AI hỗ trợ (s) | MAE Δ (s) | Regret tổng (s) |
| --- | ---: | ---: | ---: |
| Chỉ thống kê ảnh | 39,831 | 20,560 | 1.178,5 |
| Chỉ YOLO | 25,997 | 8,783 | 143 |
| Chỉ DINOv3 global + dense | 31,742 | 13,720 | 143,5 |
| YOLO + thống kê ảnh (B5) | 25,812 | 8,787 | 143 |
| YOLO + DINOv3 global | 25,753 | 8,802 | 143 |
| YOLO + DINOv3 dense | 25,807 | 8,810 | 143 |
| YOLO + thống kê ảnh + DINOv3 global (B6) | 25,724 | 8,796 | 143 |
| Bộ đầy đủ (B7) | 25,724 | 8,841 | 143 |

Paired bootstrap 1.000 lần theo ảnh. Chênh MAE B6 − B5 là −0,088 s, KTC 95% [−0,186; 0,014]. B7 − B5 là −0,088 s [−0,185; 0,012]. Cả hai khoảng chứa 0 và regret bằng nhau. Bootstrap theo ảnh chưa hiệu chỉnh phụ thuộc theo chuyến. Báo cáo JSON có độ trễ batch estimator trên cache của ablation mới, khoảng 0,02–0,05 ms/ảnh. Benchmark CPU single-image gồm một ảnh warm-up và năm ảnh BDD100K giống nhau cho mỗi cấu hình. Trung vị từ detector đến quyết định là 151 ms với B5, 522 ms với B6 và 572 ms với B7. Số đo này loại thời gian khởi động mô hình, HTTP và giao diện. Mẫu nhỏ, dùng để so sánh chi phí tính toán tại máy này. Từng lượt đo lưu tại `experiments/v3/inference_benchmark.json`.

## Độ nhạy và bất định

| Profile | ALCE chọn Manual | GT Manual | Giây/ảnh ALCE | Tiết kiệm vs Manual | Regret tổng |
| --- | ---: | ---: | ---: | ---: | ---: |
| Nhanh | 9 | 21 | 73,7990 | 44,46% | 28 |
| Chuẩn | 9 | 32 | 124,8208 | 34,49% | 143 |
| Kỹ | 9 | 21 | 276,1351 | 41,72% | 117 |

Cả ba profile chọn cùng 9 ảnh, đạt 0% tiết kiệm tăng thêm. Cấu hình Nhanh giảm trọng số thao tác và scan, cấu hình Kỹ tăng mức scan và công tạo/sửa so với Chuẩn. Các profile giữ giả định Add và Create có cùng đơn giá, chi phí QA chung bị lược khỏi số giây. Báo cáo JSON lưu thêm tổng chi phí các baseline và Oracle.

Khoảng V3 có coverage 90,75% so với mục tiêu 90%, rộng trung bình 39,01 giây. Có 45 ảnh với khoảng chứa 0, 7 điểm ngoài khoảng và 0 mâu thuẫn dấu khi khoảng loại trừ 0. Coverage Dễ/Vừa/Khó lần lượt 91,87% / 90,92% / 84,44%, với 1.267 / 8.283 / 450 ảnh. Kết quả tổng thể không bảo đảm coverage theo nhóm hay trên ảnh người dùng tải lên.

## Chạy lại

```powershell
.venv\Scripts\python -m pip install -e ".[api,vision,research,dev]"
.venv\Scripts\python -m alce.evaluation.audit_v3
.venv\Scripts\python -m alce.evaluation.rematch_v3
.venv\Scripts\python -m alce.evaluation.binary_v3 --limit 150
.venv\Scripts\python -m alce.evaluation.binary_v3
.venv\Scripts\python -m alce.evaluation.benchmark_v3 --device cpu
.venv\Scripts\python -m pytest -q
```

Các lệnh dùng checkpoint detector, manifest, GT, cache pre-label/feature và B4–B7 đã tạo từ pipeline lịch sử. Nếu thiếu cache, chạy `alce build-targets`, `alce extract-features` và `alce train-estimator` sau khi đã chuẩn bị manifest và dự đoán YOLO theo README gốc. Báo cáo audit lịch sử cũng cần `locked_policy.json` và quyết định cũ. Benchmark cần ảnh test và DINOv3 weights ở revision đã khóa. Có thể đặt `HF_HUB_OFFLINE=1` để dùng cache cục bộ. Smoke ghi riêng vào `experiments/v3_smoke`. Kết quả chính nằm ở `experiments/v3`. Dữ liệu và checkpoint nghiên cứu nằm ngoài Git.

Trong tập này, mô hình dự đoán chênh lệch chi phí với MAE 8,79 giây nhưng chưa nhận ra những ca gán từ đầu thực sự rẻ hơn. Kết luận dựa trên 22 ca thực sự có lợi khi gán từ đầu, giả định cùng mức QA và chi phí thao tác chưa đo trên người gán nhãn. Chưa có đánh giá Jev/Fusion ghép cặp. Cần dữ liệu thời gian thao tác và một tập kiểm tra từ điều kiện detector hoặc miền triển khai khác để đánh giá hiệu quả vận hành.
