// JSON request helper of the studio: Vietnamese error messages for the V5 API (/v5/*).
const base = (import.meta.env.VITE_API_BASE_URL || '/api').replace(/\/$/, '')

const KNOWN_ERRORS: Record<string, string> = {
  'image larger than 25 MB': 'Ảnh vượt quá giới hạn 25 MB.',
  'not a readable image': 'Không đọc được tệp ảnh.',
  'invalid image_id': 'Mã ảnh không hợp lệ.',
  'image not found': 'Không tìm thấy ảnh. Ảnh tải lên có thể đã được dọn sau 7 ngày.',
  'batch not found': 'Không tìm thấy lô trên trình duyệt này hoặc lô đã hết thời hạn lưu.',
  'administrator access required': 'Chức năng này chỉ dành cho quản trị viên.',
  'image file is not available locally': 'Máy chủ không có tệp ảnh này.',
  'uploads have no ground truth': 'Ảnh tải lên không có nhãn chuẩn để so sánh.',
  'invalid target': 'Mục tiêu chất lượng không hợp lệ.',
  'CVAT writes are disabled (start with --cvat-write)': 'Máy chủ ALCE đang ở chế độ chỉ đọc với CVAT (chạy alce v5-serve --cvat-write để tạo task).',
}

function apiError(status: number, detail: unknown) {
  const message = typeof detail === 'string' ? detail : ''
  const range = /^a batch takes 1 to (\d+) images$/.exec(message)
  const text = KNOWN_ERRORS[message]
    ?? (range ? `Mỗi lô có từ 1 đến ${range[1]} ảnh.`
      : message.startsWith('only JPEG or PNG') || status === 415 ? 'Chỉ hỗ trợ ảnh JPEG hoặc PNG.'
      : message.startsWith('not found:') ? 'Không tìm thấy lô ảnh. Lô tải lên có thể đã được dọn sau 7 ngày.'
      : status === 403 ? (message || 'Chức năng này chỉ dành cho quản trị viên.')
      : message ? `${message} (HTTP ${status})`
      : `Yêu cầu thất bại (HTTP ${status}).`)
  return new Error(text, { cause: detail })
}

export async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response
  try {
    response = await fetch(base + path, { ...init, signal: init?.signal ?? AbortSignal.timeout(120_000) })
  } catch (cause) {
    const timedOut = cause instanceof DOMException && cause.name === 'TimeoutError'
    throw new Error(timedOut ? 'Máy chủ phản hồi quá chậm. Hãy thử lại.' : 'Không kết nối được máy chủ ALCE.', { cause })
  }
  const isJson = response.headers.get('content-type')?.includes('application/json')
  if (!isJson) {
    const text = response.ok ? '' : (await response.text().catch(() => '')).trim()
    if (!response.ok) throw apiError(response.status, text.length < 200 ? text : '')
    throw new Error('Phản hồi của máy chủ không đúng định dạng.')
  }
  const body = await response.json()
  if (!response.ok) throw apiError(response.status, body.detail)
  return body as T
}
