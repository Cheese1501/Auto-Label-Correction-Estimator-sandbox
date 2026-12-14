// Three-route web demo (FastAPI /demo, served with `alce serve --demo`).
import { request } from './api'

export type DemoRoute = 'ACCEPT' | 'CORRECTION' | 'MANUAL'
export type CandidateSource = 'low_confidence' | 'second' | 'flip'
export type DemoBox = { class_name: string; confidence: number; box_xyxy: [number, number, number, number] }
export type Candidate = DemoBox & { source: CandidateSource }

export type DemoAnswer = {
  image_id: string; route: DemoRoute; reason: string
  p_bad: number | null; p_critical_miss: number | null; effort_index: number | null
  quality_score: number | null; n_predictions: number; ood_score: number | null
  expected_errors: Record<'add' | 'delete' | 'resize' | 'relabel', number | null>
  proxy_accept_seconds: number | null; proxy_correction_seconds: number; proxy_manual_seconds: number
  predicted_route_seconds: number; missed_person_warning: boolean
  prelabels: DemoBox[]; candidate_boxes?: Candidate[]
  timings_ms: Record<string, number>; model_version: string; detector_version: string
  disclaimer: string
}
export type DemoImage = {
  batch_id: string; image_id: string; source_name: string | null; stored_name: string
  width: number; height: number; uploaded_at: string; answer?: DemoAnswer; error?: string | null
}
export type QueueRow = {
  rank: number; image_id: string; source_name: string | null; width: number; height: number
  route: DemoRoute; reason: string; p_bad: number | null; p_critical_miss: number | null
  effort_index: number | null; missed_person_warning: boolean; n_predictions: number
  candidate_count: number; predicted_route_seconds: number
  proxy_accept_seconds: number | null; proxy_correction_seconds: number; proxy_manual_seconds: number
}
export type Batch = {
  id: string; name: string; created_at: string | null; image_count: number
  failed: { image_id: string; error: string }[]; queue: QueueRow[]; warnings: number
  by_route: Record<DemoRoute, { images: number; predicted_seconds: number }>
  workload: null | {
    images: number; predicted_seconds: number | null; lower: number | null; upper: number | null
    confidence: number; always_correct_seconds: number; residuals_available: boolean
  }
  cvat: null | { url: string; project: string; tasks: { id: number; name: string; route: string }[]; images: { image_id: string; task_id: number; job_id: number }[] }
}
export type BatchListItem = { id: string; name: string; created_at: string | null; image_count: number; sent_to_cvat: boolean }

export type PolicyRow = {
  method: string; image_count: number; cost_per_image: number; route_shares?: Record<string, number>
  acceptance_coverage?: number | null; false_acceptance_rate?: number | null
  severe_error_escape_rate_objects?: number | null; meets_quality_constraint?: boolean | null
}
export type PriorityRow = {
  queue: string; problem: string; budget: number; recall: number; precision: number
  random_recall: number; reference?: string | null; recall_difference?: number | null
  recall_difference_lower?: number | null; recall_difference_upper?: number | null
}
export type SliceRow = Record<string, string | number | boolean | null> & { slice: string; image_count: number; rate_ratio: number }
export type AcceptCheck = {
  guarantee?: string; accepted_count?: number; accepted_bad_count?: number; image_count?: number
  escaped_share?: number; upper_bound?: number; limit?: number; catch_rate?: number
  accept_kept: boolean; reason?: string
}
export type RegressionScore = { mae: number; rmse: number; mean_bias: number; spearman: number | null }
export type Bundle = {
  exported_at: string; split: string; image_count: number
  locked_policy: {
    variant: string; locked_at: string; tuned_on: string
    policy: Record<string, number | boolean | null>
    accept_checks: Record<string, AcceptCheck>
  }
  quick_review: { image_seconds: number; box_seconds: number; catch_rate: number; false_acceptance_penalty_factor: number }
  policy_results: PolicyRow[]; review_priority: PriorityRow[]
  slices: Record<string, SliceRow[]>
  estimator_metrics?: Record<string, { proxy_corr?: RegressionScore; quality?: RegressionScore }> | null
  correction_time_baselines?: Record<string, RegressionScore> | null
  workload: null | { held_out_batch_check?: { batch_size: number; coverage: number; confidence: number; median_relative_error: number } | null }
  disclaimer: string
}
export type DemoSummary = {
  model_version: string; detector_version: string; opinion_runs: string[]
  missed_person_warning_threshold: number; cvat: string; bundle: Bundle | null; residual_count: number
}
export type TimingRow = {
  recorded_at: string; batch_id: string; image_id: string; source_name: string | null; annotator: string
  task: 'quick_review' | 'correction' | 'manual'; seconds: number; flagged: number | null | ''
  route: DemoRoute; predicted_seconds: number | null
}
export type TimingSummary = { task: string; count: number; measured_mean_seconds: number; predicted_mean_seconds: number | null; flagged_share: number | null }

const json = (body: unknown): RequestInit => ({ method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })
const demoErrors: Record<string, string> = {
  'Batch not found.': 'Không tìm thấy lô ảnh.',
  'This batch was sent to CVAT; start a new batch.': 'Lô này đã gửi sang CVAT. Hãy tạo lô mới để tải thêm ảnh.',
  'CVAT is not configured on this server.': 'Máy chủ chưa cấu hình CVAT.',
  'A quick review needs flagged = true or false.': 'Duyệt nhanh cần chọn "Đạt" hoặc "Chuyển sang sửa".',
}
async function call<T>(path: string, init?: RequestInit): Promise<T> {
  try {
    return await request<T>(path, init)
  } catch (error) {
    const detail = error instanceof Error ? (error.cause as string | undefined) : undefined
    if (typeof detail === 'string' && demoErrors[detail]) throw new Error(demoErrors[detail], { cause: detail })
    if (typeof detail === 'string' && detail.startsWith('A batch holds at most')) throw new Error('Mỗi lô tối đa 300 ảnh.', { cause: detail })
    throw error
  }
}

export const demoApi = {
  summary: () => call<DemoSummary>('/demo/summary'),
  batches: () => call<BatchListItem[]>('/demo/batches'),
  createBatch: (name: string) => call<Batch>('/demo/batches', json({ name })),
  batch: (id: string) => call<Batch>('/demo/batches/' + id),
  image: (batch: string, image: string) => call<DemoImage>(`/demo/batches/${batch}/images/${encodeURIComponent(image)}`),
  fileUrl: (batch: string, image: string) => `${(import.meta.env.VITE_API_BASE_URL || '/api').replace(/\/$/, '')}/demo/batches/${batch}/files/${encodeURIComponent(image)}`,
  upload: (batch: string, file: File) => {
    const form = new FormData()
    form.append('image', file)
    return call<DemoImage>(`/demo/batches/${batch}/images`, { method: 'POST', body: form, signal: AbortSignal.timeout(300_000) })
  },
  sendToCvat: (batch: string) => call<Batch['cvat']>(`/demo/batches/${batch}/cvat`, { method: 'POST' }),
  timingCsvUrl: () => `${(import.meta.env.VITE_API_BASE_URL || '/api').replace(/\/$/, '')}/demo/timing.csv`,
  timing: () => call<{ rows: TimingRow[]; summary: TimingSummary[] }>('/demo/timing'),
  recordTiming: (body: { batch_id: string; image_id: string; annotator: string; task: TimingRow['task']; seconds: number; flagged?: boolean }) =>
    call<TimingRow>('/demo/timing', json(body)),
}
