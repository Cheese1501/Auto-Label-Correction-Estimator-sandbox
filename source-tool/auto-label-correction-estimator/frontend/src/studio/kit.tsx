// Shared studio components: controls, metric labels, evidence tags, sheet, feedback states.
import { useEffect, useId, useLayoutEffect, useRef, useState, type ReactNode } from 'react'
import { createPortal } from 'react-dom'
import { fixed } from './format'
import { EVIDENCE, METRIC, type Evidence, type MetricKey } from './metrics'
import { TARGETS, type Decision, type Target } from './types'

export const DECISION_COLOR: Record<Decision, string> = { quick_review: 'var(--quick)', correction: 'var(--correction)', manual_annotation: 'var(--manual)' }
export const DECISION_ORDER: Decision[] = ['quick_review', 'correction', 'manual_annotation']
export const targetLabel = (target: string | number) => `≤ ${fixed(Number(target) * 100, 0)}%`
export const sameTarget = (value: number, target: string) => Math.abs(value - Number(target)) < 1e-9
export const imageFiles = (list: FileList | null | undefined) => [...(list ?? [])].filter(file => file.type === 'image/jpeg' || file.type === 'image/png')

/** Position of the selected child of `container`, for sliding indicators. */
function useThumb(container: React.RefObject<HTMLElement | null>, selector: string, key: unknown) {
  const [box, setBox] = useState<{ left: number; width: number } | null>(null)
  useLayoutEffect(() => {
    const element = container.current
    if (!element) return
    const measure = () => {
      const selected = element.querySelector<HTMLElement>(selector)
      setBox(selected ? { left: selected.offsetLeft, width: selected.offsetWidth } : null)
    }
    measure()
    const observer = new ResizeObserver(measure)
    observer.observe(element)
    return () => observer.disconnect()
  }, [container, selector, key])
  return box
}

/** Segmented control with a sliding thumb. */
export function Segmented<T extends string>({ options, value, onChange, label }: {
  options: { value: T; label: ReactNode }[]; value: T; onChange: (value: T) => void; label: string
}) {
  const reference = useRef<HTMLDivElement>(null)
  const thumb = useThumb(reference, 'button[aria-pressed="true"]', value)
  return <div ref={reference} className="segmented" role="group" aria-label={label}>
    {thumb && <span className="segmented-thumb" style={{ left: thumb.left, width: thumb.width }} aria-hidden="true" />}
    {options.map(option => <button key={option.value} type="button" aria-pressed={value === option.value} onClick={() => onChange(option.value)}>{option.label}</button>)}
  </div>
}

export function TargetSeg({ value, onChange, label = 'Mục tiêu chất lượng' }: { value: Target; onChange: (value: Target) => void; label?: string }) {
  return <Segmented label={label} value={value} onChange={onChange} options={TARGETS.map(target => ({ value: target, label: targetLabel(target) }))} />
}

/** Target control with its label and the shared explanation. */
export function TargetControl({ value, onChange, compact }: { value: Target; onChange: (value: Target) => void; compact?: boolean }) {
  return <div className="target-control">
    {!compact && <MetricLabel metric="target" text="Mục tiêu" />}
    <TargetSeg value={value} onChange={onChange} />
  </div>
}

/** Tabs with a sliding underline. */
export function Tabs<T extends string>({ items, value, onChange, label }: {
  items: { value: T; label: ReactNode; count?: number }[]; value: T; onChange: (value: T) => void; label: string
}) {
  const reference = useRef<HTMLDivElement>(null)
  const thumb = useThumb(reference, '[aria-selected="true"]', value)
  return <div ref={reference} className="tabs" role="tablist" aria-label={label}>
    {items.map(item => <button key={item.value} type="button" role="tab" className="tab" aria-selected={value === item.value} onClick={() => onChange(item.value)}>
      {item.label}{item.count !== undefined && <span className="count">{item.count}</span>}
    </button>)}
    {thumb && <span className="tab-thumb" style={{ left: thumb.left, width: thumb.width }} aria-hidden="true" />}
  </div>
}

/** A "?" button that opens a short explanation; works with mouse, touch and keyboard. */
export function Info({ text, label = 'Giải thích' }: { text: ReactNode; label?: string }) {
  const [open, setOpen] = useState(false)
  const id = useId()
  const reference = useRef<HTMLSpanElement>(null)
  const [shift, setShift] = useState(0)
  useEffect(() => {
    if (!open) return
    const close = (event: Event) => { if (!reference.current?.contains(event.target as Node)) setOpen(false) }
    const escape = (event: KeyboardEvent) => { if (event.key === 'Escape') setOpen(false) }
    document.addEventListener('pointerdown', close)
    document.addEventListener('keydown', escape)
    return () => { document.removeEventListener('pointerdown', close); document.removeEventListener('keydown', escape) }
  }, [open])
  useLayoutEffect(() => {
    // Keep the popover inside the viewport.
    const popover = reference.current?.querySelector<HTMLElement>('.popover')
    if (!open || !popover) { setShift(0); return }
    const rect = popover.getBoundingClientRect(), margin = 12
    setShift(rect.left < margin ? margin - rect.left : rect.right > innerWidth - margin ? innerWidth - margin - rect.right : 0)
  }, [open])
  return <span className="info" ref={reference}>
    <button type="button" className="info-button" aria-label={label} aria-expanded={open} aria-controls={id}
      onClick={event => { event.stopPropagation(); setOpen(value => !value) }}
      onMouseEnter={event => { if (matchMedia('(hover: hover)').matches) { event.currentTarget.dataset.hover = '1'; setOpen(true) } }}
      onMouseLeave={event => { if (event.currentTarget.dataset.hover) { delete event.currentTarget.dataset.hover; setOpen(false) } }}>?</button>
    {open && <span id={id} role="tooltip" className="popover" style={shift ? { marginLeft: shift } : undefined}>{text}</span>}
  </span>
}

/** A metric name with its shared explanation from metrics.ts. */
export function MetricLabel({ metric, text, className = 'stat-label' }: { metric: MetricKey; text?: string; className?: string }) {
  const entry = METRIC[metric]
  return <span className={className}>{text ?? entry.name}<Info text={entry.help} label={`Giải thích: ${text ?? entry.name}`} /></span>
}

export function EvidenceTag({ kind, detail }: { kind: Evidence; detail?: string }) {
  const entry = EVIDENCE[kind]
  return <span className={`tag tag-${kind}`} title={entry.help}>{entry.label}{detail ? `, ${detail}` : ''}</span>
}

/** One figure of a stat strip. `changeKey` replays a short highlight when the shown value changes. */
export function Stat({ metric, label, value, unit, detail, tone, changeKey }: {
  metric?: MetricKey; label?: string; value: ReactNode; unit?: string; detail?: ReactNode; tone?: 'good' | 'warn' | 'bad'; changeKey?: unknown
}) {
  return <div className="stat">
    {metric ? <MetricLabel metric={metric} text={label} /> : <span className="stat-label">{label}</span>}
    <span key={String(changeKey ?? '')} className={'figure figure-m changed' + (tone ? ` ${tone}` : '')}>{value}{unit && <span className="unit">{unit}</span>}</span>
    {detail && <span className="stat-detail">{detail}</span>}
  </div>
}

/** Dialog on wide screens, bottom sheet on phones. Escape and the backdrop close it. */
export function Sheet({ title, subtitle, onClose, children, footer }: { title: string; subtitle?: ReactNode; onClose: () => void; children: ReactNode; footer?: ReactNode }) {
  const id = useId()
  const panel = useRef<HTMLDivElement>(null)
  useEffect(() => {
    const previous = document.activeElement as HTMLElement | null
    panel.current?.focus()
    const escape = (event: KeyboardEvent) => { if (event.key === 'Escape') onClose() }
    document.addEventListener('keydown', escape)
    const overflow = document.body.style.overflow
    document.body.style.overflow = 'hidden'
    return () => { document.removeEventListener('keydown', escape); document.body.style.overflow = overflow; previous?.focus() }
  }, [onClose])
  return createPortal(<div className="sheet-backdrop" onPointerDown={event => { if (event.target === event.currentTarget) onClose() }}>
    <div ref={panel} className="sheet" role="dialog" aria-modal="true" aria-labelledby={id} tabIndex={-1}>
      <div className="sheet-head">
        <div style={{ flex: 1, minWidth: 0, display: 'flex', flexDirection: 'column', gap: 4 }}>
          <h2 id={id} className="section-title">{title}</h2>{subtitle && <span className="caption">{subtitle}</span>}
        </div>
        <button type="button" className="icon-button" onClick={onClose} aria-label="Đóng"><Icon name="close" /></button>
      </div>
      <div className="sheet-body">{children}</div>
      {footer && <div className="sheet-foot">{footer}</div>}
    </div>
  </div>, document.querySelector('.app') ?? document.body)
}

export function Spinner({ size = 16 }: { size?: number }) {
  return <svg className="spin" width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true"><path d="M21 12a9 9 0 1 1-6.2-8.56" /></svg>
}

export function Skeleton({ height = 160, width = '100%' }: { height?: number | string; width?: number | string }) {
  return <div className="skeleton" style={{ height, width }} aria-busy="true" aria-label="Đang tải" />
}

export function Problem({ title, message, retry }: { title: string; message?: string; retry?: () => void }) {
  return <div className="problem" role="alert">
    <div className="problem-text"><strong style={{ fontWeight: 500 }}>{title}</strong>{message && <span className="caption">{message}</span>}</div>
    {retry && <button type="button" className="button button-secondary" onClick={retry}>Thử lại</button>}
  </div>
}

export const Mark = ({ color, size = 9, round }: { color: string; size?: number; round?: boolean }) =>
  <span className="mark" aria-hidden="true" style={{ width: size, height: size, background: color, borderRadius: round ? '50%' : undefined }} />

/** Viewfinder corners (the ALCE motif) around a positioned parent. */
export const Corners = () => <span className="corners" aria-hidden="true" />

const ICONS: Record<string, string> = {
  close: 'M18 6 6 18M6 6l12 12',
  back: 'm15 18-6-6 6-6',
  next: 'm9 18 6-6-6-6',
  external: 'M14 4h6v6M20 4l-9 9M18 14v5a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V7a1 1 0 0 1 1-1h5',
  sync: 'M20 11a8 8 0 0 0-14.9-3M4 4v4h4M4 13a8 8 0 0 0 14.9 3M20 20v-4h-4',
  upload: 'M12 16V4M7 9l5-5 5 5M4 16v2a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-2',
  search: 'M11 18a7 7 0 1 0 0-14 7 7 0 0 0 0 14ZM20 20l-3.5-3.5',
  chevron: 'm9 18 6-6-6-6',
  sort: 'm7 15 5 5 5-5M7 9l5-5 5 5',
  plus: 'M12 5v14M5 12h14',
  minus: 'M5 12h14',
  fit: 'M4 9V4h5M15 4h5v5M20 15v5h-5M9 20H4v-5',
  expand: 'M4 9V4h5M15 4h5v5M20 15v5h-5M9 20H4v-5',
  collapse: 'M9 4v5H4M15 4v5h5M15 20v-5h5M9 20v-5H4',
  sun: 'M12 16a4 4 0 1 0 0-8 4 4 0 0 0 0 8ZM12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4',
  moon: 'M20 14.5A8 8 0 1 1 9.5 4a6.5 6.5 0 0 0 10.5 10.5Z',
  analysis: 'M3 8V5a2 2 0 0 1 2-2h3M16 3h3a2 2 0 0 1 2 2v3M21 16v3a2 2 0 0 1-2 2h-3M8 21H5a2 2 0 0 1-2-2v-3M8 8h8v8H8z',
  work: 'M9 6h11M9 12h11M9 18h11M3.5 6l1 1 2-2M3.5 12l1 1 2-2M3.5 18l1 1 2-2',
  research: 'M4 20V10M10 20V4M16 20v-7M22 20H2',
  layers: 'm12 3 9 5-9 5-9-5 9-5ZM3 13l9 5 9-5',
  check: 'M5 12.5 10 17 19 7',
}
export function Icon({ name, size = 18, stroke = 1.9 }: { name: keyof typeof ICONS | string; size?: number; stroke?: number }) {
  return <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={stroke} strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d={ICONS[name]} /></svg>
}

/** Track an element's content size (charts and layouts that adapt to their container). */
export function useElementSize<T extends HTMLElement>() {
  const reference = useRef<T>(null)
  const [size, setSize] = useState({ width: 0, height: 0 })
  useLayoutEffect(() => {
    const element = reference.current
    if (!element) return
    const observer = new ResizeObserver(([entry]) => setSize({ width: entry.contentRect.width, height: entry.contentRect.height }))
    observer.observe(element)
    return () => observer.disconnect()
  }, [])
  return [reference, size] as const
}

/** True once the element has scrolled into view (charts grow in once, on first sight). */
export function useInView<T extends HTMLElement>() {
  const reference = useRef<T>(null)
  const [seen, setSeen] = useState(false)
  useEffect(() => {
    const element = reference.current
    if (!element || seen) return
    if (typeof IntersectionObserver === 'undefined') { setSeen(true); return }
    const observer = new IntersectionObserver(([entry]) => { if (entry.isIntersecting) { setSeen(true); observer.disconnect() } }, { threshold: 0.15 })
    observer.observe(element)
    return () => observer.disconnect()
  }, [seen])
  return [reference, seen] as const
}

/** Drop zone for images; files dropped anywhere on it are accepted (JPG / PNG only). */
export function DropZone({ children, onFiles, disabled, label }: { children: ReactNode; onFiles: (files: File[]) => void; disabled?: boolean; label: string }) {
  const [over, setOver] = useState(false)
  return <section className={'drop' + (over ? ' is-over' : '')} aria-label={label}
    onDragOver={event => { event.preventDefault(); if (!disabled) setOver(true) }} onDragLeave={() => setOver(false)}
    onDrop={event => { event.preventDefault(); setOver(false); if (!disabled) onFiles(imageFiles(event.dataTransfer.files)) }}>
    <span className="drop-corner top-left" /><span className="drop-corner top-right" /><span className="drop-corner bottom-left" /><span className="drop-corner bottom-right" />
    {children}
  </section>
}
