import type { Decision, Family, QcOption } from './types'

// Vietnamese number style. Every second shown is a simulated cost of the V5 workflow model.
const number = new Intl.NumberFormat('vi-VN', { maximumFractionDigits: 1 })
const integer = new Intl.NumberFormat('vi-VN', { maximumFractionDigits: 0 })
const valid = (value: number | null | undefined): value is number => value != null && Number.isFinite(value)

export const fixed = (value: number | null | undefined, digits = 1) =>
  valid(value) ? new Intl.NumberFormat('vi-VN', { minimumFractionDigits: digits, maximumFractionDigits: digits }).format(value) : '—'
export const percent = (value: number | null | undefined, digits = 1) => valid(value) ? `${fixed(value * 100, digits)}%` : '—'
export const targetPercent = (target: string | number) => `${number.format(Math.round(Number(target) * 1000) / 10)}%`

/** The number part of simulated seconds (integers from 100 s up). */
export const secondsValue = (value: number | null | undefined) => valid(value) ? (Math.abs(value) >= 100 ? integer.format(value) : number.format(value)) : '—'
/** Simulated seconds, always in seconds: the unit of the cost model and of the research tables. */
export const seconds = (value: number | null | undefined) => valid(value) ? `${secondsValue(value)} s` : '—'
/** A plain-language equivalent for large totals (tooltips only). */
export function roughDuration(value: number | null | undefined) {
  if (!valid(value) || value < 120) return ''
  const minutes = value / 60
  return minutes < 120 ? `≈ ${integer.format(minutes)} phút` : `≈ ${number.format(minutes / 60)} giờ`
}

export const decisionName: Record<Decision, string> = {
  quick_review: 'Duyệt nhanh',
  correction: 'Chỉnh sửa',
  manual_annotation: 'Gán từ đầu',
}
export const decisionHint: Record<Decision, string> = {
  quick_review: 'Nhãn AI gần đúng: lướt qua và xác nhận.',
  correction: 'Giữ nhãn AI, kiểm từng box và tìm vật còn thiếu.',
  manual_annotation: 'Bỏ nhãn AI, vẽ lại toàn bộ.',
}
export const familyName: Record<Family, string> = {
  uniform_review: 'Kiểm đều',
  region_guided_review: 'Kiểm theo vùng gợi ý',
  manual: 'Vẽ lại toàn bộ',
}

type OptionLike = Pick<QcOption, 'family' | 'search_seconds' | 'box_check_seconds' | 'regions_checked'>
/** The processing configuration of an option in a few plain words. */
export function optionSteps(option: OptionLike): string[] {
  if (option.family === 'manual') return [`Quét ảnh ${fixed(option.search_seconds, 0)} s`, 'Vẽ mọi vật']
  const steps = [`Kiểm ${fixed(option.box_check_seconds, option.box_check_seconds < 1 ? 1 : 0)} s mỗi box`, `Tìm vật thiếu ${fixed(option.search_seconds, 0)} s`]
  if (option.regions_checked) steps.push(`Xem ${option.regions_checked} vùng gợi ý`)
  return steps
}

export const SIMULATED_TIP = 'Giây mô phỏng theo mô hình chi phí của đề tài, chưa đo với người gán nhãn thật.'
export const DATASET_TIP = 'Mục tiêu được bảo đảm trung bình cho cả lô ảnh, không cho từng ảnh.'
export const ERROR_RATE_TIP = 'Lỗi còn lại có trọng số theo mức nghiêm trọng, chia cho tổng vật kỳ vọng.'
export const EFFORT_SCORE_TIP = 'Mức hỏng của nhãn AI: chi phí kỳ vọng để sửa mọi lỗi chia cho chi phí vẽ lại số vật kỳ vọng (mô hình P4). Không phải thời gian của phương án được chọn.'

// ---------- Differences in words (no ± signs) ----------
/** "Tiết kiệm 13 s", "Tốn thêm 25 s" or "Tương đương" for `reference − value` of a workload. */
export function savingText(value: number | null | undefined, reference: number | null | undefined, digits = 0, unit = 's'): string {
  if (!valid(value) || !valid(reference)) return '—'
  const saving = reference - value
  if (Math.abs(saving) < 0.5 * 10 ** -digits) return 'Tương đương'
  return `${saving > 0 ? 'Tiết kiệm' : 'Tốn thêm'} ${fixed(Math.abs(saving), digits)} ${unit}`.trim()
}
/** Relative saving of `value` against `reference` in whole percent, or '' when not meaningful. */
export function savingPercent(value: number | null | undefined, reference: number | null | undefined): string {
  if (!valid(value) || !valid(reference) || reference <= 0) return ''
  return `${fixed(Math.abs(reference - value) / reference * 100, 0)}%`
}
/** Kind of a workload difference, for colour: saving (good), extra (warn) or same. */
export function savingKind(value: number | null | undefined, reference: number | null | undefined, digits = 0): 'saving' | 'extra' | 'same' {
  if (!valid(value) || !valid(reference)) return 'same'
  const saving = reference - value
  return Math.abs(saving) < 0.5 * 10 ** -digits ? 'same' : saving > 0 ? 'saving' : 'extra'
}
/** A paired bootstrap interval of `value − reference` seconds in words: savings are positive. */
export function savingIntervalText(interval: [number, number] | null | undefined, digits = 1): string {
  if (!interval || !valid(interval[0]) || !valid(interval[1])) return ''
  const [low, high] = interval
  if (low < 0 && high > 0) return 'khoảng tin cậy 95% chứa 0: chưa chắc chắn có khác biệt'
  const from = fixed(Math.min(Math.abs(low), Math.abs(high)), digits), to = fixed(Math.max(Math.abs(low), Math.abs(high)), digits)
  return `khoảng tin cậy 95%: ${high <= 0 ? 'tiết kiệm' : 'tốn thêm'} ${from}–${to} s`
}
/** Change of an error rate in percentage points, in words. */
export function rateChangeText(from: number | null | undefined, to: number | null | undefined, digits = 1): string {
  if (!valid(from) || !valid(to)) return '—'
  const points = (to - from) * 100
  if (Math.abs(points) < 0.5 * 10 ** -digits) return 'không đổi'
  return `${points < 0 ? 'giảm' : 'tăng'} ${fixed(Math.abs(points), digits)} điểm %`
}
export const isValidNumber = valid
