// Studio API client: every number on screen comes from these calls (no fixture data).
import { request } from './request'
import { PUBLIC_DEMO, ownBatchIds } from './deployment'
import type { Analysis, BatchView, Batch, Cases, CvatCreated, CvatExported, CvatGroupTasks, CvatPlan, CvatStatus, Health, Research } from './types'

const id = (value: string) => encodeURIComponent(value)
const base = (import.meta.env.VITE_API_BASE_URL || '/api').replace(/\/$/, '')
const slow = () => AbortSignal.timeout(600_000)
const json = (body: unknown): RequestInit => ({ method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body), signal: slow() })

// The first upload establishes the server's browser cookie. Serialize uploads across tabs so
// simultaneous first uploads cannot create records under different visitor identities.
async function upload<T>(path: string, body: FormData): Promise<T> {
  const send = () => request<T>(path, { method: 'POST', body, signal: slow() })
  return PUBLIC_DEMO && navigator.locks ? await navigator.locks.request('alce-upload', send) : send()
}

export const api = {
  health: () => request<Health>('/v5/health', { signal: AbortSignal.timeout(10_000) }),
  image: (imageId: string, evaluation: boolean) => request<Analysis>(`/v5/images/${id(imageId)}${evaluation ? '?evaluation=true' : ''}`),
  imageUrl: (imageId: string) => `${base}/v5/images/${id(imageId)}/file`,
  predict: (file: File) => {
    const body = new FormData()
    body.append('image', file)
    return upload<Analysis>('/v5/predict', body)
  },
  batches: async (): Promise<{ items: Batch[] }> => {
    if (!PUBLIC_DEMO) return request<{ items: Batch[] }>('/v5/batches')
    // Public demo: only this browser's batches; a batch removed by the server's cleanup is skipped.
    const views = await Promise.allSettled(ownBatchIds().map(batchId => request<BatchView>(`/v5/batches/${id(batchId)}`)))
    return { items: views.flatMap(view => view.status === 'fulfilled' ? [view.value.batch] : []) }
  },
  batch: (batchId: string, target: string) => request<BatchView>(`/v5/batches/${id(batchId)}?target=${target}`, { signal: slow() }),
  uploadBatch: (files: File[], name: string) => {
    const body = new FormData()
    files.forEach(file => body.append('images', file))
    return upload<BatchView>(`/v5/batches?name=${id(name)}`, body)
  },
  sampleBatch: (imageIds?: string[], name?: string) => request<BatchView>('/v5/batches/sample', json({ image_ids: imageIds ?? [], name: name ?? '' })),
  cvatGroupTasks: async (): Promise<CvatGroupTasks> => {
    const result = await request<CvatGroupTasks>('/v5/cvat/group-tasks', { signal: AbortSignal.timeout(60_000) })
    if (!PUBLIC_DEMO) return result
    // Public demo: show only the tasks of batches this browser created.
    const own = new Set(ownBatchIds())
    return { ...result, items: result.items.filter(task => task.batch_id !== null && own.has(task.batch_id)) }
  },
  cvatStatus: () => request<CvatStatus>('/v5/cvat/status', { signal: AbortSignal.timeout(30_000) }),
  cvatPlan: (batchId: string, target: string) => request<CvatPlan>(`/v5/batches/${id(batchId)}/cvat?target=${target}`, { signal: slow() }),
  cvatCreate: (batchId: string, target: string) => request<CvatCreated>(`/v5/batches/${id(batchId)}/cvat?target=${target}`, { method: 'POST', signal: slow() }),
  cvatExport: (batchId: string, target: string) => request<CvatExported>(`/v5/batches/${id(batchId)}/cvat/export?target=${target}`, { method: 'POST', signal: slow() }),
  cases: (evaluation: boolean) => request<Cases>(`/v5/cases${evaluation ? '?evaluation=true' : ''}`),
  research: () => request<Research>('/v5/research'),
}
