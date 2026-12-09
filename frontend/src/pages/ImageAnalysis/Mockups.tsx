import { useRef, useState } from 'react'
import { useQueryClient } from '@tanstack/react-query'
import { Database, FlaskConical, ImageUp } from 'lucide-react'
import { Badge, Button, PageHeader } from '../../components/ui'
import { demoImages } from '../../mocks/dataset'
import type { ImageResult } from '../../types/domain'
import type { JevAccess } from '../../components/decision-card/ManualJevPanel'
import type { JevReview } from '../../services/jev'
import { AnalysisLayout } from './AnalysisLayout'

// Development-only gallery of the image analysis screen with fixed v3 examples.
// Numbers are illustrative fixtures, not model output.

const v3Trace: ImageResult['trace'] = [
  { step: 'Image', state: 'Completed' }, { step: 'YOLO26s', state: 'Completed' },
  { step: 'LightGBM', state: 'Completed' }, { step: 'Uncertainty Gate', state: 'Completed' },
  { step: 'Jev', state: 'Skipped', detail: 'Có thể dùng Jev để tham khảo trong nghiên cứu.' },
  { step: 'Fusion Model', state: 'Skipped' }, { step: 'Decision Engine', state: 'Completed' },
]

function fixture(index: number, changes: Partial<ImageResult> & { estimate: ImageResult['estimate'] }): ImageResult {
  const base = demoImages[index % demoImages.length]
  return {
    ...base, source: 'bdd100k', experimentVersion: 'v3', model: 'B5_operation@v3', costProfile: 'base_v1',
    intervalKind: 'delta', routingSource: 'base', jev: { triggered: false, reason: 'Có thể dùng Jev để tham khảo trong nghiên cứu.' },
    trace: v3Trace, cvat: { status: 'NOT_SYNCED' }, ...changes,
  }
}

const cases: { key: string; label: string; image: ImageResult }[] = [
  {
    key: 'ai', label: 'Nhãn AI có lợi', image: fixture(1, {
      id: 'mockup-ai-co-loi', estimate: { quality: 0.82, correction: 28, manual: 40, risk: null, route: 'AI_ASSISTED' },
      operations: { add: 1.4, delete: 0.6, resize: 2.8, relabel: 0.3 }, interval: [5.6, 18.2], effortRatio: 0.7,
      difficulty: 0.31, level: 'EASY', reasonCodes: ['ASSISTED_LOWER_COST'],
      explanation: 'Kiểm tra toàn ảnh với nhãn AI có chi phí dự kiến thấp hơn.',
    }),
  },
  {
    key: 'manual', label: 'Gán từ đầu có lợi', image: fixture(2, {
      id: 'mockup-gan-tu-dau-co-loi', estimate: { quality: 0.38, correction: 64.2, manual: 41.5, risk: null, route: 'MANUAL' },
      operations: { add: 9.2, delete: 31.6, resize: 6.4, relabel: 1.8 }, interval: [-34.8, -9.1], effortRatio: 1.55,
      difficulty: 0.72, level: 'HARD', reasonCodes: ['MANUAL_LOWER_COST'],
      explanation: 'Gán từ đầu có chi phí dự kiến thấp hơn.',
    }),
  },
  {
    key: 'equal', label: 'Chi phí bằng nhau', image: fixture(5, {
      id: 'mockup-chi-phi-bang-nhau', estimate: { quality: 0.66, correction: 64.6, manual: 64.6, risk: null, route: 'MANUAL' },
      operations: { add: 4.2, delete: 2.1, resize: 5.3, relabel: 0.7 }, interval: [-2.6, 22.1], effortRatio: 1,
      difficulty: 0.55, level: 'MEDIUM', reasonCodes: ['EQUAL_COST_MANUAL'],
      explanation: 'Hai cách có chi phí dự kiến như nhau. Hệ thống chọn gán từ đầu.',
    }),
  },
  {
    key: 'uncertain', label: 'Chênh lệch chưa rõ', image: fixture(3, {
      id: 'mockup-chenh-lech-chua-ro', estimate: { quality: 0.61, correction: 52.3, manual: 55, risk: null, route: 'AI_ASSISTED' },
      operations: { add: 3.1, delete: 1.2, resize: 4.6, relabel: 0.9 }, interval: [-8.4, 13.9], effortRatio: 0.95,
      difficulty: 0.48, level: 'MEDIUM', reasonCodes: ['ASSISTED_LOWER_COST'],
      explanation: 'Kiểm tra toàn ảnh với nhãn AI có chi phí dự kiến thấp hơn.',
    }),
  },
  {
    key: 'missing', label: 'Thiếu dữ liệu', image: fixture(4, {
      id: 'upload-mockup-thieu-du-lieu', source: 'upload', groundTruth: [], errors: [], proxy: undefined,
      estimate: { quality: null, correction: null, manual: null, risk: null, route: 'MANUAL' },
      operations: { add: null, delete: null, resize: null, relabel: null }, interval: undefined,
      effortRatio: null, effort: null, difficulty: null, level: null, estimatedObjectCount: null, reasonCodes: [],
      weather: 'Unknown', time: 'Unknown', scene: 'Unknown',
      explanation: 'Hệ thống chọn «Gán từ đầu» theo chính sách phân luồng.',
    }),
  },
]

const pause = (milliseconds: number) => new Promise(resolve => setTimeout(resolve, milliseconds))

function demoReview(imageId: string): JevReview {
  const seed = imageId.length % 5
  return {
    scores: { p_bad: 0.72, p_missing: 0.64, p_many_missing: 0.18 + seed / 50, p_delete: 0.22, p_resize: 0.47, p_relabel: 0.09 },
    routeScores: { AI_ASSISTED: null, ACCEPT: null, CORRECTION: null, MANUAL: null },
    proposedRoute: null, reviewId: 'demo-' + imageId, model: 'jev-1.14.0', latencyMs: 1500,
    fromCache: false, sentImage: false, manyMissingThreshold: 3,
  }
}

const jevModes = [
  { key: 'success', label: 'Jev trả kết quả' },
  { key: 'error', label: 'Jev lỗi, rồi thử lại' },
  { key: 'unavailable', label: 'Jev chưa khả dụng' },
  { key: 'off', label: 'Không có dữ liệu Jev' },
] as const
type JevMode = typeof jevModes[number]['key']

function useDemoJev(mode: JevMode): JevAccess & { resetCalls: () => void } {
  const calls = useRef(new Map<string, number>())
  return {
    resetCalls: () => calls.current.clear(),
    status: mode === 'unavailable' ? 'unavailable' : mode === 'off' ? 'off' : 'available',
    scope: 'demo', sendsImage: false,
    unavailableReason: mode === 'unavailable' ? 'Máy chủ chưa có khóa API TypeSafe.' : undefined,
    review: async imageId => {
      const key = mode + ':' + imageId
      const count = (calls.current.get(key) ?? 0) + 1
      calls.current.set(key, count)
      await pause(1500)
      if (mode === 'error' && count === 1) throw new Error('Jev phản hồi quá chậm. Hãy thử lại sau.')
      return demoReview(imageId)
    },
  }
}

export default function AnalysisMockups() {
  const [active, setActive] = useState(0)
  const [jevMode, setJevMode] = useState<JevMode>('success')
  const cache = useQueryClient()
  const jev = useDemoJev(jevMode)
  const { image } = cases[active]
  const upload = image.source === 'upload'
  return <>
    <PageHeader title="Phân tích ảnh · mockup" subtitle="Các trường hợp minh họa dựng từ component thật. Số liệu và kết quả Jev là dữ liệu mẫu." />
    <div className="analysis-toolbar">
      <div>
        <Badge tone="purple"><FlaskConical size={13} aria-hidden="true" /> Dữ liệu minh họa</Badge>
        <Badge tone={upload ? 'amber' : 'blue'}>{upload ? <ImageUp size={13} aria-hidden="true" /> : <Database size={13} aria-hidden="true" />} {upload ? 'Ảnh tải lên · chưa có nhãn chuẩn' : 'Ảnh BDD100K'}</Badge>
      </div>
      <label className="mockup-jev">Jev <select value={jevMode} onChange={e => { cache.removeQueries({ queryKey: ['demo', 'manual-jev'] }); jev.resetCalls(); setJevMode(e.target.value as JevMode) }}>
        {jevModes.map(item => <option key={item.key} value={item.key}>{item.label}</option>)}
      </select></label>
      <div role="group" aria-label="Trường hợp minh họa">{cases.map((item, index) => <Button key={item.key} size="sm" variant={active === index ? 'default' : 'outline'} aria-pressed={active === index} onClick={() => setActive(index)}>{item.label}</Button>)}</div>
    </div>
    <AnalysisLayout image={image} jev={jev} key={image.id + jevMode} />
  </>
}
