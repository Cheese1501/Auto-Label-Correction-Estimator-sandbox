import labels from '../../../tests/fixtures/bdd/labels.json'
import { type Box, type ErrorKind, type Estimate, type ImageResult, type Operations, type Route, operations } from '../types/domain'

const images = import.meta.glob('../../../tests/fixtures/bdd/images/*.jpg', { eager: true, import: 'default', query: '?url' }) as Record<string, string>
const weights = { scan: 5, verify: 2, add: 10, delete: 1.5, resize: 4, relabel: 2.5 }
const route = (quality: number, correction: number, manual: number, risk: number): Route =>
  quality >= .94 && risk <= .10 ? 'ACCEPT' : correction < manual ? 'CORRECTION' : 'MANUAL'
const round = (value: number) => Math.round(value * 100) / 100
export const demoModel = 'alce-demo · v0.4.0'

const showcase = [3, 12, 1]
export const demoImages: ImageResult[] = [...showcase.map(index => labels[index]), ...labels.filter((_, index) => !showcase.includes(index))].map((item, index) => {
  const id = item.name.replace('.jpg', '')
  const gt: Box[] = item.labels.flatMap(label => {
    if (!('box2d' in label) || !label.box2d) return []
    const { x1, y1, x2, y2 } = label.box2d
    return [{ label: label.category, xyxy: [x1, y1, x2, y2] as Box['xyxy'] }]
  })
  const scenario = index === 0 ? 1 : index === 1 ? 0 : index === 2 ? 2 : index % 6
  const requested = [
    [0, 0, 0, 0], [2, 1, 3, 1], [0, 44, 7, 2], [1, 2, 2, 0], [0, 0, 1, 0], [1, 0, 0, 1],
  ][scenario]
  const [adds, deletes, resizes, relabels] = requested
  const errors: NonNullable<ImageResult['errors']> = gt.map((box, i) => {
    let kind: ErrorKind = 'correct'
    const prediction: Box = { ...box, confidence: round(.67 + ((index * 3 + i * 7) % 30) / 100) }
    if (i < adds) { kind = 'missing'; return { box, kind } }
    if (i < adds + resizes) {
      kind = 'localization'
      const [x1, y1, x2, y2] = box.xyxy
      prediction.xyxy = [x1, y1, x1 + (x2 - x1) * .64, y1 + (y2 - y1) * .82]
    } else if (i < adds + resizes + relabels) {
      kind = 'classification'
      prediction.label = box.label === 'car' ? 'truck' : 'car'
    }
    return { box: prediction, kind }
  })
  for (let i = 0; i < deletes; i++) {
    const x = 46 + (i * 69) % 1150, y = 300 + (i * 23) % 230
    errors.push({ kind: 'false positive', box: { label: 'car', xyxy: [x, y, x + 36, y + 24], confidence: .42 + (i % 22) / 100 } })
  }
  const predictions = errors.filter(e => e.kind !== 'missing').map(e => e.box)
  const gtOps = Object.fromEntries(operations.map((op, i) => [op, errors.filter(e => e.kind === ['missing', 'false positive', 'localization', 'classification'][i]).length])) as Operations
  const estimatedOps = { ...gtOps, add: Math.max(0, (gtOps.add ?? 0) + (index % 4 === 3 ? 1 : 0)), resize: Math.max(0, (gtOps.resize ?? 0) - (index % 4 === 0 && index > 0 ? 1 : 0)) }
  const correction = (counts: Operations) => weights.scan + weights.verify * predictions.length + operations.reduce((sum, op) => sum + (counts[op] ?? 0) * weights[op], 0)
  const manual = weights.scan + gt.length * weights.add
  const estimatedManual = manual + (index % 3 - 1) * 10
  const estimatedCorrection = correction(estimatedOps) + (index % 3 - 1) * 3
  const quality = [.98, .84, .38, .72, index === 4 ? .96 : .93, .81][scenario]
  const risk = [.04, .12, .74, .28, index === 4 ? .08 : .16, .22][scenario]
  const estimatedObjectCount = Math.max(0, predictions.length + (estimatedOps.add ?? 0) - (estimatedOps.delete ?? 0))
  const difficulty = Math.min(1, estimatedObjectCount / 30)
  const level = difficulty < .33 ? 'EASY' : difficulty < .67 ? 'MEDIUM' : 'HARD'
  const decision = route(quality, estimatedCorrection, estimatedManual, risk)
  const estimate = { quality, correction: estimatedCorrection, manual: estimatedManual, risk, route: decision }
  const triggered = index === 0 || scenario === 2 || scenario === 3
  const before: Estimate = { quality: quality - .13, correction: index === 0 ? estimatedManual + 8 : estimatedCorrection + (index % 2 ? -5 : 11), manual: estimatedManual, risk: Math.min(.99, risk + .16), route: 'MANUAL' }
  before.route = route(before.quality!, before.correction!, before.manual!, before.risk!)
  const reasonCodes = [decision === 'ACCEPT' ? 'QUALITY_AND_RISK_PASS' : decision === 'CORRECTION' ? 'CORRECTION_COST_LOWER' : 'MANUAL_COST_LOWER']
  const explanation = decision === 'ACCEPT' ? 'Nhãn AI đạt ngưỡng chất lượng và rủi ro đã cấu hình. Hệ thống đề xuất giữ nguyên các khung hiện có.' :
    decision === 'CORRECTION' ? 'Chi phí sửa nhãn ước tính thấp hơn chi phí gán lại từ đầu. Nên giữ nhãn AI và kiểm tra các lỗi dự kiến.' :
      'Chi phí sửa nhãn ước tính bằng hoặc cao hơn chi phí gán lại từ đầu. Nên gán lại ảnh từ đầu.'
  const jev = { triggered, reason: triggered ? 'Ước tính ban đầu gần ngưỡng phân luồng hoặc vượt ngưỡng bất định.' : 'Ước tính ban đầu đủ chắc chắn để ra quyết định.', before: triggered ? before : undefined }
  return {
    id, url: images['../../../tests/fixtures/bdd/images/' + item.name], width: 1280, height: 720,
    weather: item.attributes.weather, scene: item.attributes.scene, time: item.attributes.timeofday,
    latency: 84 + index * 4 + (triggered ? 240 : 0), model: demoModel,
    predictedBoxCount: predictions.length, estimatedObjectCount,
    difficulty, level, effort: Math.min(1, round(estimatedCorrection / estimatedManual)),
    estimate, operations: estimatedOps, interval: [Math.max(0, estimatedCorrection - 9), estimatedCorrection + 14],
    predictions, groundTruth: gt, errors,
    proxy: { operations: gtOps, correction: correction(gtOps), manual, route: errors.every(error => error.kind === 'correct') ? 'ACCEPT' : correction(gtOps) < manual ? 'CORRECTION' : 'MANUAL' },
    reasonCodes, explanation, uncertainty: triggered ? 'Cao · đã đánh giá thêm' : 'Thấp', jev,
    trace: ['Image', 'YOLO26s + DINOv3', 'LightGBM', 'Uncertainty Gate', 'Jev', 'Fusion Model', 'Decision Engine'].map(step => ({
      step, state: !triggered && ['Jev', 'Fusion Model'].includes(step) ? 'Skipped' : 'Completed',
      detail: step === 'Jev' ? jev.reason : undefined,
    })),
    cvat: { status: 'NOT_SYNCED' },
  }
})
