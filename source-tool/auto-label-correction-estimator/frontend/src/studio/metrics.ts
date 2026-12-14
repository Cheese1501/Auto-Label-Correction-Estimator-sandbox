// One source for the name and plain-language meaning of every metric shown in the studio.
// Batch overview, image detail and research read these, so a metric is explained the same way everywhere.
// Definitions follow the locked v5-qc protocol (quality_constrained_protocol.py) and the P5 report.

export type MetricKey =
  | 'initialError' | 'residualError' | 'imageResidualError' | 'workload' | 'saving' | 'effortScore' | 'decision' | 'target'
  | 'objective' | 'multiplier' | 'auprc' | 'areaRecall' | 'mae' | 'spearman' | 'auroc' | 'macroF1'
  | 'manualPrecision' | 'manualRecall' | 'oracleCaptured' | 'precision' | 'recall' | 'map50' | 'boxes'

export const METRIC: Record<MetricKey, { name: string; help: string }> = {
  boxes: { name: 'Số box', help: 'Số box nhãn AI (YOLO26s) trên ảnh, ngưỡng tin cậy 0,25.' },
  initialError: {
    name: 'Lỗi ban đầu',
    help: 'Tỉ lệ lỗi của nhãn AI nếu không ai sửa: lỗi có trọng số theo mức nghiêm trọng chia cho số vật kỳ vọng. Với một lô, cộng lỗi của mọi ảnh rồi chia cho tổng số vật của cả lô.',
  },
  residualError: {
    name: 'Lỗi còn lại',
    help: 'Tỉ lệ lỗi dự kiến còn lại sau khi làm theo kế hoạch: tổng lỗi còn lại có trọng số của cả lô chia cho tổng số vật có trọng số của cả lô. Không phải trung bình tỉ lệ của từng ảnh.',
  },
  imageResidualError: {
    name: 'Lỗi còn lại',
    help: 'Tỉ lệ lỗi dự kiến còn lại của riêng ảnh này. Chỉ để tham khảo: mục tiêu áp dụng cho cả lô nên một vài ảnh có thể cao hơn mục tiêu.',
  },
  workload: {
    name: 'Công sức',
    help: 'Giây mô phỏng theo mô hình chi phí của đề tài (kiểm box, tìm vật thiếu, vẽ lại). Chưa đo với người gán nhãn thật, không phải thời gian tiết kiệm thực tế.',
  },
  saving: {
    name: 'So với phương án cố định',
    help: 'Chênh lệch công sức mô phỏng giữa ALCE và cách làm một phương án cố định cho mọi ảnh (phương án tốt nhất đạt mục tiêu trên tập hiệu chỉnh cal-B).',
  },
  effortScore: {
    name: 'Effort Score',
    help: 'Mức hỏng của nhãn AI, từ 0 đến 1: chi phí kỳ vọng để sửa mọi lỗi chia cho chi phí vẽ lại toàn bộ vật kỳ vọng. Không phải thời gian của phương án được chọn.',
  },
  decision: { name: 'Quyết định', help: 'Cách xử lý ảnh: duyệt nhanh nhãn AI, chỉnh sửa nhãn AI, hoặc bỏ nhãn AI và gán từ đầu.' },
  target: {
    name: 'Mục tiêu chất lượng',
    help: 'Tỉ lệ lỗi còn lại cho phép, tính gộp cho cả lô. Hệ số của phương pháp được khóa để một tập dữ liệu lớn đạt mục tiêu ở mức trung bình; một lô nhỏ có thể cao hơn hoặc thấp hơn một chút. Không cam kết trên từng ảnh.',
  },
  objective: {
    name: 'W + μR',
    help: 'Với mỗi ảnh, hệ thống thử 513 phương án và chọn phương án có công sức W cộng μ lần lỗi còn lại R nhỏ nhất.',
  },
  multiplier: {
    name: 'Hệ số μ',
    help: 'Số giây mô phỏng mà hệ thống sẵn sàng bỏ ra để giảm một đơn vị lỗi có trọng số. Khóa trên tập hiệu chỉnh cal-B cho từng mục tiêu và dùng chung cho mọi ảnh.',
  },
  auprc: {
    name: 'AUPRC',
    help: 'Diện tích dưới đường precision–recall khi xếp hạng box theo xác suất lỗi. 1 là hoàn hảo; mức ngẫu nhiên bằng tỉ lệ box lỗi, nên giá trị tuyệt đối thấp là bình thường với lỗi hiếm.',
  },
  areaRecall: {
    name: 'Recall @10% diện tích',
    help: 'Tỉ lệ vật bị sót nằm trong các vùng gợi ý khi chỉ xem 10% diện tích ảnh. Vật được tính khi tâm của nó nằm trong vùng đã xem.',
  },
  mae: { name: 'MAE', help: 'Sai số tuyệt đối trung bình giữa dự đoán và giá trị tham chiếu tính từ nhãn chuẩn. Càng thấp càng tốt.' },
  spearman: { name: 'Spearman', help: 'Tương quan thứ hạng giữa dự đoán và tham chiếu: 1 là xếp hạng ảnh đúng hoàn toàn.' },
  auroc: { name: 'AUROC', help: 'Xác suất một ảnh cần sửa nhiều được chấm điểm cao hơn một ảnh tốt. 0,5 là đoán ngẫu nhiên.' },
  macroF1: { name: 'Macro F1', help: 'F1 trung bình của ba mức Effort Score (thấp, trung bình, cao), mỗi mức có trọng số như nhau.' },
  manualPrecision: { name: 'Precision gán từ đầu', help: 'Trong các ảnh ALCE chọn gán từ đầu, bao nhiêu phần trăm cũng là lựa chọn tốt nhất khi biết nhãn chuẩn.' },
  manualRecall: { name: 'Recall gán từ đầu', help: 'Trong các ảnh nên gán từ đầu (theo nhãn chuẩn), ALCE nhận ra bao nhiêu phần trăm.' },
  oracleCaptured: {
    name: 'Lợi ích Oracle thu được',
    help: 'Oracle biết trước nhãn chuẩn nên chọn đúng phương án rẻ nhất cho từng ảnh. Chỉ số này cho biết ALCE thu được bao nhiêu phần trăm số giây Oracle tiết kiệm so với phương án cố định.',
  },
  precision: { name: 'Precision', help: 'Tỉ lệ box nhãn AI khớp đúng lớp với một vật thật, theo luật ghép lỗi của đề tài (ghép Hungarian, IoU tối thiểu 0,2). Khác giao thức IoU 0,5 của mAP50.' },
  recall: { name: 'Recall', help: 'Tỉ lệ vật thật được nhãn AI tìm thấy và gán đúng lớp, cùng luật ghép với Precision (IoU tối thiểu 0,2).' },
  map50: { name: 'mAP50', help: 'Độ chính xác trung bình theo lớp ở IoU 0,5, lấy từ log huấn luyện YOLO26s trên tập detector_val (không phải final_test).' },
}

/** Evidence kinds shown as tags next to numbers. */
export type Evidence = 'estimate' | 'research' | 'live'
export const EVIDENCE: Record<Evidence, { label: string; help: string }> = {
  estimate: { label: 'Ước lượng', help: 'Dự đoán của ALCE, không dùng nhãn chuẩn. Giây là công sức mô phỏng.' },
  research: { label: 'Đánh giá nghiên cứu', help: 'Tính bằng nhãn chuẩn trên tập đánh giá đã khóa. Giây là công sức mô phỏng.' },
  live: { label: 'Thực tế CVAT', help: 'Trạng thái đọc trực tiếp từ CVAT.' },
}
