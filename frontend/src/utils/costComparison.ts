import type { ImageResult, Route } from '../types/domain'

// Display helpers for the per-image cost comparison. They only describe the
// estimates returned by the API; the route itself always comes from the API.
//
// Two different quantities are shown on the analysis screen:
// - the two bars: point estimates cost_correction and cost_manual. The v3 rule routes
//   on these alone (AI_ASSISTED when correction < manual, otherwise MANUAL).
// - the 90% interval: separate quantile models for (manual - correction), widened by CQR.
//   It is not centred on the bar difference and does not decide the route.

export type CostOption = 'correction' | 'manual'

export type CostComparison =
  | { kind: 'missing' }
  | {
    kind: 'ai-cheaper' | 'manual-cheaper' | 'equal'
    correction: number
    manual: number
    difference: number
    share: number | null
  }

const isEstimate = (value: number | null | undefined): value is number => value != null && Number.isFinite(value)

const format = (value: number, digits = 1) =>
  new Intl.NumberFormat('vi-VN', { maximumFractionDigits: digits }).format(value)

export const simulatedSeconds = (value: number) => format(Math.round(value * 10) / 10)

// Signed with a real minus sign so negative values cannot be misread as a dash.
export const signedSeconds = (value: number) => {
  const rounded = Math.round(value * 10) / 10
  if (rounded === 0) return '0'
  return (rounded > 0 ? '+' : '−') + format(Math.abs(rounded))
}

// Compares the raw values, exactly as the routing rule does.
export function compareCosts(correction: number | null, manual: number | null): CostComparison {
  if (!isEstimate(correction) || !isEstimate(manual)) return { kind: 'missing' }
  const difference = Math.abs(manual - correction)
  const share = manual > 0 ? difference / manual : null
  const kind = correction === manual ? 'equal' : correction < manual ? 'ai-cheaper' : 'manual-cheaper'
  return { kind, correction, manual, difference, share }
}

const differenceText = (difference: number) => difference < 0.05 ? 'dưới 0,1' : simulatedSeconds(difference)
const shareText = (share: number | null) => {
  if (share == null) return ''
  return ' (' + (share < 0.005 ? 'dưới 1%' : format(share * 100, 0) + '%') + ')'
}

// One sentence under the bars. Null when a cost is missing: the bars already say so.
export function comparisonSentence(comparison: CostComparison): string | null {
  if (comparison.kind === 'missing') return null
  if (comparison.kind === 'equal') return 'Hai phương án có cùng chi phí ước tính.'
  const amount = differenceText(comparison.difference) + ' giây mô phỏng' + shareText(comparison.share)
  return comparison.kind === 'ai-cheaper'
    ? 'Dùng nhãn AI dự kiến tiết kiệm ' + amount + '.'
    : 'Dùng nhãn AI dự kiến tốn thêm ' + amount + '.'
}

// Which cost row the API route corresponds to. ACCEPT keeps labels as they are, so it maps to neither.
export function recommendedOption(route: Route): CostOption | null {
  if (route === 'AI_ASSISTED' || route === 'CORRECTION') return 'correction'
  if (route === 'MANUAL') return 'manual'
  return null
}

export function deltaInterval(image: ImageResult): [number, number] | null {
  if (image.intervalKind !== 'delta' || !image.interval) return null
  const [low, high] = image.interval
  return isEstimate(low) && isEstimate(high) ? [Math.min(low, high), Math.max(low, high)] : null
}

// When the 90% interval of (manual - correction) contains zero, either option may be cheaper.
export function costDifferenceIsUncertain(image: ImageResult) {
  const interval = deltaInterval(image)
  return interval != null && interval[0] <= 0 && interval[1] >= 0
}

export type ImageSource = 'demo' | 'bdd100k' | 'upload'

export function imageSource(image: ImageResult, mode: 'live' | 'demo'): ImageSource {
  if (mode === 'demo') return 'demo'
  if (image.source === 'upload' || image.id.startsWith('upload-')) return 'upload'
  return 'bdd100k'
}

export const imageSourceLabel: Record<ImageSource, string> = {
  demo: 'Dữ liệu minh họa',
  bdd100k: 'Ảnh BDD100K',
  upload: 'Ảnh tải lên',
}
