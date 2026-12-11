import type { ErrorKind, ImageResult, Level, Route } from '../types/domain'

export const routeLabel: Record<Route, string> = {
  AI_ASSISTED: 'AI hỗ trợ',
  ACCEPT: 'Giữ nguyên',
  CORRECTION: 'Sửa nhãn',
  MANUAL: 'Gán từ đầu',
}

// Full recommendation titles shown on the analysis card. Short forms stay in routeLabel.
export const routeTitle: Record<Route, string> = {
  AI_ASSISTED: 'Dùng nhãn AI và kiểm tra',
  ACCEPT: 'Giữ nguyên nhãn AI',
  CORRECTION: 'Sửa nhãn AI',
  MANUAL: 'Gán nhãn từ đầu',
}

export const levelLabel: Record<Level, string> = {
  EASY: 'Dễ',
  MEDIUM: 'Vừa',
  HARD: 'Khó',
}

export const operationLabel = {
  add: 'Thêm khung',
  delete: 'Xóa khung',
  resize: 'Chỉnh khung',
  relabel: 'Đổi nhãn',
}

export const errorLabel: Record<ErrorKind, string> = {
  correct: 'Khung đúng',
  'false positive': 'Khung thừa',
  localization: 'Sai vị trí hoặc kích thước',
  classification: 'Sai loại đối tượng',
  missing: 'Thiếu đối tượng',
}

export const traceStateLabel: Record<ImageResult['trace'][number]['state'], string> = {
  Completed: 'Hoàn tất',
  Skipped: 'Bỏ qua',
  Processing: 'Đang xử lý',
  Failed: 'Thất bại',
}

const metadataLabels: Record<string, string> = {
  clear: 'Trời quang', overcast: 'Âm u', 'partly cloudy': 'Có mây', rainy: 'Mưa',
  snowy: 'Tuyết', foggy: 'Sương mù', undefined: 'Chưa rõ', unknown: 'Chưa rõ',
  daytime: 'Ban ngày', nighttime: 'Ban đêm', night: 'Ban đêm', 'dawn/dusk': 'Bình minh / hoàng hôn',
  'city street': 'Đường đô thị', highway: 'Cao tốc', residential: 'Khu dân cư',
  'parking lot': 'Bãi đỗ xe', tunnel: 'Đường hầm', 'gas stations': 'Trạm xăng',
  'low density': 'Mật độ thấp', 'high density': 'Mật độ cao',
}

const classLabels: Record<string, string> = {
  car: 'Ô tô', truck: 'Xe tải', bus: 'Xe buýt', train: 'Tàu hỏa',
  person: 'Người đi bộ', pedestrian: 'Người đi bộ', rider: 'Người đi xe',
  bicycle: 'Xe đạp', bike: 'Xe đạp', motorcycle: 'Xe máy', motor: 'Xe máy',
  'traffic light': 'Đèn giao thông', 'traffic sign': 'Biển báo',
}

const traceSteps: Record<string, string> = {
  Image: 'Nhận ảnh',
  'Uncertainty Gate': 'Kiểm tra ngưỡng bất định',
  'Fusion Model': 'Hợp nhất kết quả',
  'Decision Engine': 'Ra quyết định',
}

const reasonLabels: Record<string, string> = {
  ASSISTED_LOWER_COST: 'AI hỗ trợ ít tốn công hơn',
  MANUAL_LOWER_COST: 'Gán từ đầu ít tốn công hơn',
  EQUAL_COST_MANUAL: 'Chi phí dự kiến bằng nhau',
  JEV_MANUAL_SELECTION: 'Đề xuất Jev đã được áp dụng',
  LOW_PREDICTED_RISK: 'Rủi ro lỗi dự đoán thấp',
  POSITIVE_EXPECTED_SAVING: 'Có lợi khi sửa nhãn',
  MANUAL_NOT_MORE_EXPENSIVE: 'Sửa nhãn không đủ lợi',
  HIGH_PREDICTED_EFFORT: 'Công sửa dự đoán cao',
  QUALITY_AND_RISK_PASS: 'Đạt ngưỡng chất lượng và rủi ro',
  CORRECTION_COST_LOWER: 'Sửa nhãn ít tốn công hơn',
  MANUAL_COST_LOWER: 'Gán lại ít tốn công hơn',
}

export const metadataLabel = (value: string) => metadataLabels[value.toLowerCase()] ?? value
export const classLabel = (value: string) => classLabels[value.toLowerCase()] ?? value
export const traceStepLabel = (value: string) => traceSteps[value] ?? value
export const reasonLabel = (value: string) => reasonLabels[value] ?? 'Mã lý do từ hệ thống'
export const profileLabel = (value: string) => ({ Fast: 'Nhanh', Standard: 'Tiêu chuẩn', Careful: 'Kỹ lưỡng' }[value] ?? value)
export const groupLabel = (value: string) => levelLabel[value as Level] ?? metadataLabel(value)
