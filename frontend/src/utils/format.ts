export const number = (value: number | null | undefined, digits = 0) =>
  value == null || !Number.isFinite(value) ? '—' : new Intl.NumberFormat('vi-VN', { maximumFractionDigits: digits, minimumFractionDigits: digits }).format(value)
export const percent = (value: number | null | undefined, digits = 1) => value == null ? '—' : number(value * 100, digits) + '%'
export const savings = (correction: number | null, manual: number | null) => correction == null || manual == null || manual <= 0 ? null : (manual - correction) / manual
export function csvDownload(filename: string, rows: (string | number | null | undefined)[][]) {
  const safe = (value: string | number | null | undefined) => {
    const raw = String(value ?? '')
    return '"' + (typeof value === 'string' && /^[=+\-@\t\r\n]/.test(raw) ? "'" + raw : raw).replaceAll('"', '""') + '"'
  }
  const url = URL.createObjectURL(new Blob(['\uFEFF', rows.map(row => row.map(safe).join(',')).join('\r\n')], { type: 'text/csv;charset=utf-8' }))
  const link = document.createElement('a')
  link.href = url
  link.download = filename
  link.click()
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}
