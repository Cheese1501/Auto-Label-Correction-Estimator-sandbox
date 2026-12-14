import type {
  AnalyzedImage,
  CvatTaskInfo,
  DemoPolicy,
  DemoSample,
  DemoSamplesResponse,
  HealthResponse,
  PredictResponse,
} from '../types/alce'

export const API_BASE = (import.meta.env.VITE_API_BASE_URL || '/api').replace(/\/$/, '')

export const SOURCE_CODE_URL =
  'https://github.com/Cheese1501/Auto-Label-Correction-Estimator-sandbox'

export const DEFAULT_POLICY: DemoPolicy = {
  variant: 'B5c_context',
  locked_at: '2026-12-13T07:47:06+00:00',
  accept_enabled: false,
  critical_miss_probability_maximum: 0.1,
  bad_probability_maximum: 0.01,
  effort_accept_maximum: 0.26,
  effort_manual_minimum: 0.7,
  effort_level_cuts: {
    low_maximum: 0.26,
    medium_maximum: 0.41,
  },
}

const MAX_FILE_BYTES = 25 * 1024 * 1024

const API_ERROR_MAP: Record<string, string> = {
  'image larger than 25 MB': 'Ảnh vượt quá giới hạn 25 MB. Hãy chọn ảnh nhẹ hơn.',
  'not a readable image': 'Không đọc được tệp ảnh. Hãy chọn ảnh JPEG hoặc PNG hợp lệ.',
  'invalid image_id': 'Mã ảnh không hợp lệ.',
  'Image not found.': 'Không tìm thấy ảnh trên máy chủ.',
  'CVAT handoff is disabled or missing SDK credentials.': 'CVAT chưa được bật hoặc thiếu thông tin xác thực trên máy chủ.',
  'CVAT did not confirm handoff. Check connectivity and retry the same selection.': 'CVAT chưa xác nhận đã nhận ảnh. Hãy kiểm tra kết nối và thử lại.',
}

export function toApiUrl(path: string): string {
  if (/^https?:\/\//i.test(path)) return path
  const normalized = path.startsWith('/') ? path : `/${path}`
  if (normalized.startsWith(`${API_BASE}/`) || normalized === API_BASE) return normalized
  return `${API_BASE}${normalized}`
}

function buildApiError(status: number, detail?: unknown): Error {
  const raw = typeof detail === 'string' ? detail : ''
  if (raw && API_ERROR_MAP[raw]) return new Error(API_ERROR_MAP[raw], { cause: detail })
  if (status === 413) return new Error('Ảnh vượt quá giới hạn 25 MB.', { cause: detail })
  if (status === 415) return new Error('Chỉ hỗ trợ ảnh định dạng JPEG hoặc PNG.', { cause: detail })
  if (status === 400) return new Error(raw ? `Yêu cầu chưa hợp lệ: ${raw}` : 'Tệp ảnh hoặc yêu cầu chưa hợp lệ.', { cause: detail })
  if (status >= 500) return new Error('Máy chủ gặp lỗi khi xử lý yêu cầu. Hãy thử lại sau.', { cause: detail })
  return new Error(raw || `Yêu cầu thất bại (HTTP ${status}).`, { cause: detail })
}

async function requestJson<T>(path: string, init?: RequestInit, timeoutMs = 120_000): Promise<T> {
  let response: Response
  try {
    response = await fetch(toApiUrl(path), {
      ...init,
      signal: init?.signal ?? AbortSignal.timeout(timeoutMs),
    })
  } catch (cause) {
    const timedOut = cause instanceof DOMException && cause.name === 'TimeoutError'
    throw new Error(
      timedOut
        ? 'Máy chủ phản hồi quá chậm. Hãy thử lại.'
        : 'Không kết nối được máy chủ. Hãy kiểm tra xem dịch vụ ALCE đã chạy chưa.',
      { cause },
    )
  }

  const contentType = response.headers.get('content-type') ?? ''
  if (!contentType.includes('application/json')) {
    if (!response.ok) {
      throw new Error(`Không kết nối được máy chủ (HTTP ${response.status}).`)
    }
    throw new Error('Phản hồi từ máy chủ không đúng định dạng JSON.')
  }

  const payload = (await response.json()) as { detail?: unknown }
  if (!response.ok) {
    throw buildApiError(response.status, payload.detail)
  }
  return payload as T
}

export async function decodeImageDimensions(blob: Blob): Promise<{ width: number; height: number }> {
  if (blob.size > MAX_FILE_BYTES) {
    throw new Error('Ảnh vượt quá giới hạn 25 MB. Hãy chọn ảnh có dung lượng nhỏ hơn.')
  }
  if (blob.type && !['image/jpeg', 'image/png', 'image/jpg'].includes(blob.type.toLowerCase())) {
    throw new Error('Chỉ hỗ trợ ảnh định dạng JPEG hoặc PNG.')
  }
  try {
    const bitmap = await createImageBitmap(blob)
    const dims = { width: bitmap.width, height: bitmap.height }
    bitmap.close()
    return dims
  } catch (cause) {
    throw new Error('Không đọc được tệp ảnh. Hãy chọn ảnh JPEG hoặc PNG hợp lệ.', { cause })
  }
}

function normalizePolicy(raw: Partial<DemoPolicy> | null | undefined): DemoPolicy {
  if (!raw) return DEFAULT_POLICY
  return {
    variant: typeof raw.variant === 'string' && raw.variant ? raw.variant : DEFAULT_POLICY.variant,
    locked_at: typeof raw.locked_at === 'string' && raw.locked_at ? raw.locked_at : DEFAULT_POLICY.locked_at,
    accept_enabled: typeof raw.accept_enabled === 'boolean' ? raw.accept_enabled : DEFAULT_POLICY.accept_enabled,
    critical_miss_probability_maximum:
      typeof raw.critical_miss_probability_maximum === 'number'
        ? raw.critical_miss_probability_maximum
        : DEFAULT_POLICY.critical_miss_probability_maximum,
    bad_probability_maximum:
      typeof raw.bad_probability_maximum === 'number'
        ? raw.bad_probability_maximum
        : DEFAULT_POLICY.bad_probability_maximum,
    effort_accept_maximum:
      typeof raw.effort_accept_maximum === 'number'
        ? raw.effort_accept_maximum
        : DEFAULT_POLICY.effort_accept_maximum,
    effort_manual_minimum:
      typeof raw.effort_manual_minimum === 'number'
        ? raw.effort_manual_minimum
        : DEFAULT_POLICY.effort_manual_minimum,
    effort_level_cuts: {
      low_maximum:
        typeof raw.effort_level_cuts?.low_maximum === 'number'
          ? raw.effort_level_cuts.low_maximum
          : DEFAULT_POLICY.effort_level_cuts.low_maximum,
      medium_maximum:
        typeof raw.effort_level_cuts?.medium_maximum === 'number'
          ? raw.effort_level_cuts.medium_maximum
          : DEFAULT_POLICY.effort_level_cuts.medium_maximum,
    },
  }
}

function normalizeCvatResponse(webId: string, raw: Record<string, unknown>): CvatTaskInfo {
  const nested =
    raw[webId] && typeof raw[webId] === 'object'
      ? (raw[webId] as Record<string, unknown>)
      : raw
  const str = (v: unknown) => (typeof v === 'string' ? v : null)
  const idVal = (v: unknown) => (typeof v === 'number' || typeof v === 'string' ? v : null)
  return {
    status: str(nested.status) ?? 'SYNCED',
    taskId: idVal(nested.taskId ?? nested.task_id),
    jobId: idVal(nested.jobId ?? nested.job_id),
    url: str(nested.url ?? nested.task_url),
    jobState: str(nested.jobState ?? nested.job_state),
    workflowStatus: str(nested.workflowStatus ?? nested.workflow_status),
  }
}

function parseContentDispositionFileName(header: string | null, fallback = 'alce-cvat.zip'): string {
  if (!header) return fallback
  const starMatch = header.match(/filename\*\s*=\s*(?:UTF-8''|utf-8'')?([^;\r\n]+)/i)
  if (starMatch?.[1]) {
    try {
      const decoded = decodeURIComponent(starMatch[1].trim().replace(/^["']|["']$/g, ''))
      const base = decoded.split(/[\\/]/).pop()?.trim()
      if (base) return base
    } catch {
      // Fall through to plain filename parsing.
    }
  }
  const plainMatch = header.match(/filename\s*=\s*(?:"([^"]+)"|'([^']+)'|([^;\r\n]+))/i)
  const raw = (plainMatch?.[1] ?? plainMatch?.[2] ?? plainMatch?.[3] ?? '').trim()
  const base = raw.split(/[\\/]/).pop()?.trim()
  return base || fallback
}

export function triggerBlobDownload(blob: Blob, fileName: string): void {
  const url = URL.createObjectURL(blob)
  const link = document.createElement('a')
  link.href = url
  link.download = fileName
  link.rel = 'noopener'
  link.style.display = 'none'
  document.body.appendChild(link)
  link.click()
  link.remove()
  window.setTimeout(() => {
    URL.revokeObjectURL(url)
  }, 1_000)
}

export const alceApi = {
  health: () => requestJson<HealthResponse>('/health', undefined, 5_000),

  policy: async (): Promise<{ policy: DemoPolicy; fromFallback: boolean }> => {
    try {
      const data = await requestJson<Partial<DemoPolicy>>('/web/demo/policy', undefined, 5_000)
      return { policy: normalizePolicy(data), fromFallback: false }
    } catch {
      return { policy: DEFAULT_POLICY, fromFallback: true }
    }
  },

  samples: async (): Promise<DemoSample[]> => {
    try {
      const data = await requestJson<DemoSamplesResponse>('/web/demo/samples', undefined, 5_000)
      return Array.isArray(data?.samples) ? data.samples : []
    } catch {
      return []
    }
  },

  predictFile: async (file: File, sourceKind: 'upload' | 'sample' = 'upload', label?: string): Promise<AnalyzedImage> => {
    const { width, height } = await decodeImageDimensions(file)
    const form = new FormData()
    form.append('image', file)
    const prediction = await requestJson<PredictResponse>('/web/predict', {
      method: 'POST',
      body: form,
    })
    const imageUrl = URL.createObjectURL(file)
    const assetUrl = prediction.web_id ? toApiUrl(`/web/assets/${encodeURIComponent(prediction.web_id)}`) : null
    return {
      prediction,
      imageUrl,
      assetUrl,
      width,
      height,
      fileName: label || file.name,
      sourceKind,
      file,
    }
  },

  predictSample: async (sample: DemoSample): Promise<AnalyzedImage> => {
    let response: Response
    try {
      response = await fetch(toApiUrl(sample.url), { signal: AbortSignal.timeout(30_000) })
    } catch (cause) {
      throw new Error('Không tải được ảnh mẫu từ máy chủ.', { cause })
    }
    if (!response.ok) {
      throw new Error(`Không tải được ảnh mẫu (HTTP ${response.status}).`)
    }
    const blob = await response.blob()
    const mime = blob.type && blob.type.startsWith('image/') ? blob.type : 'image/jpeg'
    const ext = mime === 'image/png' ? 'png' : 'jpg'
    const file = new File([blob], `${sample.image_id}.${ext}`, { type: mime })
    return alceApi.predictFile(file, 'sample', sample.caption || sample.image_id)
  },

  sendToCvat: async (webId: string): Promise<CvatTaskInfo> => {
    const raw = await requestJson<Record<string, unknown>>(
      '/web/cvat/send',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ ids: [webId] }),
      },
      30_000,
    )
    return normalizeCvatResponse(webId, raw)
  },

  downloadCvatPackage: async (file: File): Promise<{ blob: Blob; fileName: string }> => {
    const form = new FormData()
    form.append('image', file)
    let response: Response
    try {
      response = await fetch(toApiUrl('/web/cvat/package'), {
        method: 'POST',
        body: form,
        signal: AbortSignal.timeout(120_000),
      })
    } catch (cause) {
      const timedOut = cause instanceof DOMException && cause.name === 'TimeoutError'
      throw new Error(
        timedOut
          ? 'Máy chủ phản hồi quá chậm. Hãy thử lại.'
          : 'Không kết nối được máy chủ. Hãy kiểm tra xem dịch vụ ALCE đã chạy chưa.',
        { cause },
      )
    }

    if (!response.ok) {
      const contentType = response.headers.get('content-type') ?? ''
      let detail: unknown
      if (contentType.includes('application/json')) {
        try {
          const payload = (await response.json()) as { detail?: unknown }
          detail = payload?.detail
        } catch {
          // Ignore malformed JSON error body.
        }
      }
      throw buildApiError(response.status, detail)
    }

    const fileName = parseContentDispositionFileName(
      response.headers.get('content-disposition'),
      'alce-cvat.zip',
    )
    const blob = await response.blob()
    return { blob, fileName }
  },
}
