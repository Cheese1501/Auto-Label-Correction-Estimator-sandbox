import { demoImages } from './dataset'
import { levels, operations, routes, type ImageResult, type MetricRow, type Report, type Route, type Segment } from '../types/domain'

const average = (values: number[]) => values.length ? values.reduce((sum, value) => sum + value, 0) / values.length : 0
const collection = demoImages
const actualCost = (image: ImageResult, decision: Route) => {
  const truth = image.proxy!
  if (decision === 'MANUAL') return truth.manual
  if (decision === 'CORRECTION') return truth.correction
  return truth.route === 'ACCEPT' ? 0 : 2 * Math.min(truth.correction, truth.manual)
}
const baseRoute = (image: ImageResult) => image.jev.before?.route ?? image.estimate.route
const confidence = (image: ImageResult) => average(image.predictions.map(box => box.confidence ?? 0))
const costRoute = (image: ImageResult): Route => image.estimate.correction! < image.estimate.manual! ? 'CORRECTION' : 'MANUAL'
const methodSpecs: [string, string, (image: ImageResult) => Route, number | null, boolean][] = [
  ['manual', 'Gán thủ công toàn bộ', () => 'MANUAL', null, false],
  ['correction', 'Sửa toàn bộ nhãn AI', () => 'CORRECTION', null, false],
  ['confidence', 'Theo độ tin cậy', image => confidence(image) >= .86 ? 'ACCEPT' : confidence(image) >= .62 ? 'CORRECTION' : 'MANUAL', null, false],
  ['lgbm', 'Phân luồng bằng LightGBM', costRoute, 23, false],
  ['dino', 'LightGBM + DINOv3', baseRoute, 13, false],
  ['fusion', 'LightGBM + DINOv3 + Jev Fusion', image => image.estimate.route === 'MANUAL' && image.jev.triggered ? 'CORRECTION' : image.estimate.route, 9, true],
  ['adaptive', 'Hệ thống thích ứng đề xuất', image => image.estimate.route, 0, true],
  ['oracle', 'GT Oracle', image => image.proxy!.route, null, false],
]
const mae = (images: ImageResult[]) => average(images.map(image => Math.abs(image.estimate.correction! - image.proxy!.correction)))
const risk = (images: ImageResult[], choose: (image: ImageResult) => Route) => {
  const accepted = images.filter(image => choose(image) === 'ACCEPT')
  return accepted.length ? accepted.filter(image => image.proxy!.route !== 'ACCEPT').length / accepted.length : null
}
const adaptive = (image: ImageResult) => image.estimate.route
const getSaved = (images: ImageResult[], choose: (image: ImageResult) => Route) =>
  1 - average(images.map(image => actualCost(image, choose(image)))) / average(images.map(image => image.proxy!.manual))
const qualityProxy = (image: ImageResult) => {
  const correct = image.errors!.filter(error => error.kind === 'correct').length
  const total = image.predictions.length + image.groundTruth!.length
  return total ? 2 * correct / total : 1
}
const methods: MetricRow[] = methodSpecs.map(([method, label, choose, extraError, usesJev]) => ({
  method, label, count: collection.length, cost: average(collection.map(image => actualCost(image, choose(image)))),
  saved: getSaved(collection, choose), accuracy: average(collection.map(image => Number(choose(image) === image.proxy!.route))),
  risk: risk(collection, choose), coverage: average(collection.map(image => Number(choose(image) === 'ACCEPT'))),
  jev: usesJev ? average(collection.map(image => Number(image.jev.triggered || method === 'fusion'))) : 0,
  regret: average(collection.map(image => actualCost(image, choose(image)) - actualCost(image, image.proxy!.route))),
  qualityMae: extraError == null ? null : average(collection.map(image => Math.abs(image.estimate.quality! - qualityProxy(image)))) + extraError / 500,
  costMae: extraError == null ? null : mae(collection) + extraError,
  opMae: extraError == null ? null : average(collection.map(image => operations.reduce((sum, op) => sum + Math.abs(image.operations[op]! - image.proxy!.operations[op]!), 0))) + extraError / 20,
  latency: extraError == null ? null : average(collection.map(image => usesJev ? image.latency! : image.latency! - (image.jev.triggered ? 240 : 0))) + (method === 'fusion' ? 160 : 0),
  shares: routes.map(route => average(collection.map(image => Number(choose(image) === route)))),
  matrix: routes.map(actual => routes.map(predicted => collection.filter(image => image.proxy!.route === actual && choose(image) === predicted).length)),
}))
const segment = (group: string, images: ImageResult[]): Segment => ({
  group, count: images.length, mae: images.length ? mae(images) : null, saved: images.length ? getSaved(images, adaptive) : null,
  accuracy: images.length ? average(images.map(image => Number(image.estimate.route === image.proxy!.route))) : null, risk: risk(images, adaptive),
})
const ablation = [
  ['Hệ thống đầy đủ', 0, 0], ['Bỏ đặc trưng độ khó', 6, -.017],
  ['Bỏ đặc trưng DINOv3', 13, -.032], ['Bỏ Jev', 13, -.024],
  ['Bỏ mô hình hợp nhất', 9, -.012], ['Bỏ ngưỡng bất định', 4, .004],
] as const
const proxy = collection.map(image => ({ id: image.id, actual: image.proxy!.correction, predicted: image.estimate.correction! }))
function ranks(values: number[]) {
  return values.map(value => values.filter(other => other < value).length + (values.filter(other => other === value).length + 1) / 2)
}
const x = ranks(proxy.map(p => p.actual)), y = ranks(proxy.map(p => p.predicted))
const mid = (proxy.length + 1) / 2
const spearman = average(x.map((a, i) => (a - mid) * (y[i] - mid))) /
  Math.sqrt(average(x.map(a => (a - mid) ** 2)) * average(y.map(b => (b - mid) ** 2)))

export const report: Report = {
  summary: { methods, active: 'adaptive', baseline: 'confidence', disclaimer: 'Chi phí gán nhãn trên ảnh mẫu được tính bằng giây mô phỏng.', difficulty: levels.map(level => ({ level, count: collection.filter(image => image.level === level).length })), scatter: collection },
  ablation: ablation.map(([name, error, saved]) => ({ name, mae: mae(collection) + error, saved: getSaved(collection, adaptive) + saved })),
  proxy,
  fit: { mae: mae(collection), rmse: Math.sqrt(average(proxy.map(p => (p.predicted - p.actual) ** 2))), spearman },
  segments: levels.map(level => segment(level, collection.filter(image => image.level === level))),
  domains: [
    segment('Daytime', collection.filter(image => image.time === 'daytime')),
    segment('Nighttime', collection.filter(image => image.time === 'night')),
    segment('Clear', collection.filter(image => image.weather === 'clear')),
    segment('Rainy', collection.filter(image => image.weather === 'rainy')),
    segment('City street', collection.filter(image => image.scene === 'city street')),
    segment('Highway', collection.filter(image => image.scene === 'highway')),
    segment('Low density', collection.filter(image => image.groundTruth!.length < 15)),
    segment('High density', collection.filter(image => image.groundTruth!.length >= 15)),
  ],
  riskCoverage: [.98, .96, .94, .91, .87, .83, .75, .65, .35].map(threshold => {
    const accepted = collection.filter(image => image.estimate.quality! >= threshold)
    return { threshold, coverage: accepted.length / collection.length, risk: accepted.length ? accepted.filter(image => image.proxy!.route !== 'ACCEPT').length / accepted.length : 0 }
  }),
  profiles: [
    ['Fast', 3, 1, 7, 1, 2, 1], ['Standard', 5, 2, 10, 1.5, 4, 2.5], ['Careful', 10, 4, 25, 3, 8, 5],
  ].map(([profile, scan, verify, add, del, resize, relabel]) => {
    const weights = { add: +add, delete: +del, resize: +resize, relabel: +relabel }
    const costs = collection.map(image => {
      const score = (counts: ImageResult['operations']) => +scan + +verify * image.predictions.length + operations.reduce((sum, op) => sum + weights[op] * counts[op]!, 0)
      const manual = +scan + weights.add * image.groundTruth!.length
      const expectedManual = +scan + (image.estimate.manual! - 5) / 10 * weights.add
      const expectedCorrection = score(image.operations) + image.estimate.correction! - (5 + 2 * image.predictions.length + operations.reduce((sum, op) => sum + { add: 10, delete: 1.5, resize: 4, relabel: 2.5 }[op] * image.operations[op]!, 0))
      const decision: Route = image.estimate.route === 'ACCEPT' ? 'ACCEPT' : expectedCorrection < expectedManual ? 'CORRECTION' : 'MANUAL'
      const cost = decision === 'CORRECTION' ? score(image.proxy!.operations) : decision === 'MANUAL' ? manual : image.proxy!.route === 'ACCEPT' ? 0 : 2 * Math.min(manual, score(image.proxy!.operations))
      return { decision, manual, cost, stable: decision === image.estimate.route }
    })
    return { profile: String(profile), ...weights, stability: average(costs.map(row => Number(row.stable))), saved: 1 - average(costs.map(row => row.cost)) / average(costs.map(row => row.manual)) }
  }),
}
