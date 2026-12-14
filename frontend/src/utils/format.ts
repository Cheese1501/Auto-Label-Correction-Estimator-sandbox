import type { DemoPolicy, EffortBand, PredictResponse, RouteDecision } from '../types/alce'

export function isFiniteNumber(value: number | null | undefined): value is number {
  return typeof value === 'number' && Number.isFinite(value)
}

export function formatNumber(value: number | null | undefined, digits = 2): string {
  if (!isFiniteNumber(value)) return '—'
  return new Intl.NumberFormat('vi-VN', {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  }).format(value)
}

export function formatCompactNumber(value: number | null | undefined, maxDigits = 1): string {
  if (!isFiniteNumber(value)) return '—'
  return new Intl.NumberFormat('vi-VN', {
    maximumFractionDigits: maxDigits,
  }).format(value)
}

export function formatPercent(value: number | null | undefined, digits = 1): string {
  if (!isFiniteNumber(value)) return '—'
  return `${formatNumber(value * 100, digits)}%`
}

export function formatSeconds(value: number | null | undefined, digits = 1): string {
  if (!isFiniteNumber(value)) return '—'
  return `${formatNumber(value, digits)} giây`
}

export function formatSignedSeconds(value: number | null | undefined, digits = 1): string {
  if (!isFiniteNumber(value)) return '—'
  const rounded = Math.round(value * 10 ** digits) / 10 ** digits
  if (rounded === 0) return '0 giây'
  const sign = rounded > 0 ? '+' : '−'
  return `${sign}${formatNumber(Math.abs(rounded), digits)} giây`
}

export function formatMs(value: number | null | undefined): string {
  if (!isFiniteNumber(value)) return '—'
  if (value >= 1000) return `${formatNumber(value / 1000, 2)} s (${formatCompactNumber(value, 0)} ms)`
  return `${formatCompactNumber(value, 1)} ms`
}

export interface RouteMeta {
  title: string
  shortLabel: string
  tone: 'green' | 'amber' | 'red'
  summary: string
}

export const ROUTE_META: Record<RouteDecision, RouteMeta> = {
  ACCEPT: {
    title: 'Duyệt nhanh nhãn AI',
    shortLabel: 'Duyệt nhanh',
    tone: 'green',
    summary: 'Người gán nhãn liếc nhanh ảnh cùng khung YOLO rồi xác nhận, hoặc chuyển sang sửa nếu thấy lỗi.',
  },
  CORRECTION: {
    title: 'Sửa nhãn AI',
    shortLabel: 'Sửa nhãn AI',
    tone: 'amber',
    summary: 'Mở ảnh kèm sẵn khung của YOLO để người gán nhãn kiểm tra và chỉnh những chỗ sai.',
  },
  MANUAL: {
    title: 'Gán từ đầu',
    shortLabel: 'Gán từ đầu',
    tone: 'red',
    summary: 'Bỏ các khung YOLO và mở ảnh trống để người gán nhãn tự vẽ lại từ đầu.',
  },
}

export function explainReason(reason: string | null | undefined, route: RouteDecision): string {
  switch (reason) {
    case 'LOW_PREDICTED_RISK':
      return 'Nguy cơ sai sót và công chỉnh sửa đều ở mức rất thấp, đủ an toàn để chỉ cần duyệt nhanh.'
    case 'POSITIVE_EXPECTED_SAVING':
      return 'Kiểm tra và chỉnh sửa trên nhãn AI dự kiến tốn ít thời gian hơn so với vẽ lại từ đầu.'
    case 'MANUAL_NOT_MORE_EXPENSIVE':
      return 'Vẽ lại từ đầu không tốn thời gian hơn việc kiểm tra và sửa nhãn AI, nên hệ thống chọn gán từ đầu.'
    case 'HIGH_PREDICTED_EFFORT':
      return 'Khối lượng chỉnh sửa dự đoán quá cao (từ 0,70 trở lên), nên vẽ lại từ đầu gọn và an toàn hơn.'
    default:
      if (route === 'ACCEPT') return 'Nhãn AI đạt ngưỡng an toàn để chỉ cần duyệt nhanh theo chính sách đã khóa.'
      if (route === 'CORRECTION') return 'Dự kiến giữ lại khung AI rồi chỉnh sửa sẽ tiết kiệm công hơn.'
      return 'Hệ thống đề xuất vẽ lại nhãn từ đầu cho ảnh này.'
  }
}

export function getEffortBand(effort: number | null | undefined, policy: DemoPolicy): EffortBand | null {
  if (!isFiniteNumber(effort)) return null
  if (effort <= policy.effort_level_cuts.low_maximum) return 'LOW'
  if (effort <= policy.effort_level_cuts.medium_maximum) return 'MEDIUM'
  return 'HIGH'
}

export const EFFORT_BAND_META: Record<EffortBand, { label: string; tone: 'green' | 'amber' | 'red'; hint: string }> = {
  LOW: { label: 'Ít', tone: 'green', hint: 'Chỉ cần chỉnh sửa nhỏ' },
  MEDIUM: { label: 'Vừa', tone: 'amber', hint: 'Cần kiểm tra và sửa một phần khung' },
  HIGH: { label: 'Nhiều', tone: 'red', hint: 'Nhãn AI sai nhiều, tốn nhiều công sửa' },
}

export interface AcceptBlockReason {
  key: string
  title: string
  detail: string
}

export function getAcceptBlockReasons(
  prediction: PredictResponse,
  policy: DemoPolicy,
): AcceptBlockReason[] {
  const reasons: AcceptBlockReason[] = []

  if (!policy.accept_enabled) {
    reasons.push({
      key: 'calibration-disabled',
      title: 'Nhánh Duyệt nhanh đang tắt theo kiểm định hiệu chuẩn',
      detail:
        'Kiểm định trên calibration chưa chứng minh được giới hạn lỗi lọt qua của nhánh Duyệt nhanh (accept_enabled = false).',
    })
  }

  if (
    isFiniteNumber(prediction.p_critical_miss) &&
    prediction.p_critical_miss > policy.critical_miss_probability_maximum
  ) {
    reasons.push({
      key: 'critical-miss',
      title: 'Nguy cơ sót hoặc nhầm người vượt ngưỡng chặn',
      detail: `Dự đoán ${formatPercent(prediction.p_critical_miss)} vượt mức tối đa ${formatPercent(policy.critical_miss_probability_maximum, 0)} cho phép duyệt nhanh.`,
    })
  }

  if (isFiniteNumber(prediction.p_bad) && prediction.p_bad > policy.bad_probability_maximum) {
    reasons.push({
      key: 'p-bad',
      title: 'Khả năng nhãn có lỗi đáng kể vượt ngưỡng cho phép',
      detail: `Dự đoán ${formatPercent(prediction.p_bad)} vượt giới hạn ${formatPercent(policy.bad_probability_maximum, 0)} của nhánh Duyệt nhanh.`,
    })
  }

  if (
    isFiniteNumber(prediction.effort_index) &&
    prediction.effort_index > policy.effort_accept_maximum
  ) {
    reasons.push({
      key: 'effort',
      title: 'Khối lượng chỉnh sửa vượt ngưỡng mức Ít',
      detail: `Chỉ số công sửa E = ${formatNumber(prediction.effort_index, 2)} cao hơn mức tối đa ${formatNumber(policy.effort_accept_maximum, 2)} để duyệt nhanh.`,
    })
  }

  if (reasons.length === 0) {
    reasons.push({
      key: 'policy-guard',
      title: 'Chính sách phân luồng yêu cầu người kiểm tra lại',
      detail: 'Chưa đủ điều kiện chứng nhận an toàn để bỏ qua bước kiểm tra của con người.',
    })
  }

  return reasons
}

export interface ClassStyle {
  label: string
  color: string
  textColor: string
}

const CLASS_STYLES: Record<string, ClassStyle> = {
  pedestrian: { label: 'Người đi bộ', color: '#f43f5e', textColor: '#ffffff' },
  person: { label: 'Người đi bộ', color: '#f43f5e', textColor: '#ffffff' },
  rider: { label: 'Người đi xe', color: '#f97316', textColor: '#ffffff' },
  car: { label: 'Ô tô', color: '#0ea5e9', textColor: '#ffffff' },
  truck: { label: 'Xe tải', color: '#6366f1', textColor: '#ffffff' },
  bus: { label: 'Xe buýt', color: '#8b5cf6', textColor: '#ffffff' },
  train: { label: 'Tàu hỏa', color: '#a855f7', textColor: '#ffffff' },
  bicycle: { label: 'Xe đạp', color: '#10b981', textColor: '#ffffff' },
  bike: { label: 'Xe đạp', color: '#10b981', textColor: '#ffffff' },
  motorcycle: { label: 'Xe máy', color: '#14b8a6', textColor: '#ffffff' },
  motor: { label: 'Xe máy', color: '#14b8a6', textColor: '#ffffff' },
  'traffic light': { label: 'Đèn giao thông', color: '#f59e0b', textColor: '#111827' },
  'traffic sign': { label: 'Biển báo', color: '#84cc16', textColor: '#111827' },
}

export function getClassStyle(className: string): ClassStyle {
  const key = className.toLowerCase().trim()
  return (
    CLASS_STYLES[key] ?? {
      label: className,
      color: '#3b82f6',
      textColor: '#ffffff',
    }
  )
}

export function formatCostProfile(profile: string | null | undefined): string {
  if (!profile) return '—'
  const map: Record<string, string> = {
    base_v1: 'Mặc định (base_v1)',
    fast: 'Nhanh (fast)',
    careful: 'Cẩn thận (careful)',
  }
  return map[profile] ?? profile
}

export function formatTimingLabel(key: string): string {
  const map: Record<string, string> = {
    detector_ms: 'Phát hiện khung (YOLO26s)',
    features_ms: 'Trích xuất đặc trưng',
    estimator_and_policy_ms: 'Ước tính B5c & phân luồng',
  }
  return map[key] ?? key
}
