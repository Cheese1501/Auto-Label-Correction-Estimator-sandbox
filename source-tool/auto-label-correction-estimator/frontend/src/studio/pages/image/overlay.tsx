// Overlays drawn in image pixels inside the viewer stage: boxes, missing-object regions, heatmap and
// the ground-truth comparison. Everything shares the stage transform, so it stays aligned at any zoom
// and size; animations only change opacity or stroke, never coordinates.
import { useMemo } from 'react'
import type { Analysis, BoxEstimate } from '../../types'

export type Kind = 'add' | 'resize' | 'delete' | 'relabel'
export type BoxKind = Exclude<Kind, 'add'>
export type Item = `b${number}` | `r${number}`
export const KINDS: Kind[] = ['add', 'resize', 'delete', 'relabel']
export const KIND_COLOR: Record<Kind, string> = { add: '#49d3f2', delete: '#ff6b7a', resize: '#f4d35e', relabel: '#ff8ad8' }
export const KIND_NAME: Record<Kind, string> = { add: 'Thiếu vật', resize: 'Lệch khung', delete: 'Box thừa', relabel: 'Sai lớp' }
// Ground-truth comparison (evaluation mode only): colour and name of the true error of each AI box.
export const TRUTH_COLOR: Record<string, string> = { correct: '#5fdcab', delete: '#ff6b7a', duplicate: '#ff6b7a', resize: '#f4d35e', relabel: '#ff8ad8', resize_and_relabel: '#ff8ad8' }
export const TRUTH_NAME: Record<string, string> = { correct: 'đúng', delete: 'box thừa', duplicate: 'box trùng', resize: 'lệch khung', relabel: 'sai lớp', resize_and_relabel: 'lệch khung, sai lớp' }

export const events = (box: BoxEstimate): Record<BoxKind, number> =>
  ({ delete: box.expected_events.delete ?? 0, resize: box.expected_events.resize ?? 0, relabel: box.expected_events.relabel ?? 0 })
/** The most likely error of a box (first of delete, resize, relabel on ties). */
export const dominant = (box: BoxEstimate): BoxKind => {
  const value = events(box)
  return (['delete', 'resize', 'relabel'] as BoxKind[]).reduce((best, kind) => value[kind] > value[best] ? kind : best, 'delete')
}
export const percentOf = (value: number) => Math.round(value * 100)

export type Layers = { boxes: boolean; errors: boolean; regions: boolean; heatmap: boolean }

/** Heatmap colour ramp (fixed on photos in both themes): transparent → cyan → amber → magenta. */
const RAMP: [number, [number, number, number]][] = [[0, [73, 211, 242]], [0.5, [244, 211, 94]], [1, [255, 107, 154]]]
function rampColour(value: number): [number, number, number] {
  for (let index = 1; index < RAMP.length; index++) {
    const [stop, colour] = RAMP[index], [previousStop, previous] = RAMP[index - 1]
    if (value <= stop) {
      const share = (value - previousStop) / (stop - previousStop)
      return previous.map((channel, position) => Math.round(channel + (colour[position] - channel) * share)) as [number, number, number]
    }
  }
  return RAMP[RAMP.length - 1][1]
}
export const HEATMAP_GRADIENT = `linear-gradient(to right, rgba(73,211,242,0), ${RAMP.map(([stop, [r, g, b]]) => `rgb(${r},${g},${b}) ${stop * 100}%`).join(', ')})`

/** The B2 heatmap (calibrated expected missing objects per cell) as a small data-URL image. The grid
    covers the whole image (cell = width / columns, height / rows), so it is drawn at W × H. */
export function useHeatmap(analysis: Analysis) {
  return useMemo(() => {
    const heatmap = analysis.missing.heatmap
    if (!heatmap?.rows || !heatmap.columns) return null
    const values = heatmap.values.flat()
    const maximum = Math.max(...values, 0)
    if (!(maximum > 0)) return { url: null, maximum: 0 }
    const canvas = document.createElement('canvas')
    canvas.width = heatmap.columns
    canvas.height = heatmap.rows
    const context = canvas.getContext('2d')
    if (!context) return null
    const pixels = context.createImageData(heatmap.columns, heatmap.rows)
    heatmap.values.forEach((row, rowIndex) => row.forEach((value, columnIndex) => {
      const share = Math.sqrt(Math.max(0, value) / maximum)
      const [r, g, b] = rampColour(share), offset = (rowIndex * heatmap.columns + columnIndex) * 4
      pixels.data.set([r, g, b, Math.round(255 * Math.min(0.78, share * 0.9))], offset)
    }))
    context.putImageData(pixels, 0, 0)
    return { url: canvas.toDataURL(), maximum }
  }, [analysis])
}

type OverlayProps = {
  analysis: Analysis; unit: number; layers: Layers; kind: Kind | null; plan: number[]; active: Item | null; selected: Item | null
  truthKind: (box: BoxEstimate) => string | undefined; truthOn: boolean; heatmapUrl: string | null
  pick: (item: Item) => void; hover: (item: Item | null) => void
}

export function Overlay({ analysis, unit, layers, kind, plan, active, selected, truthKind, truthOn, heatmapUrl, pick, hover }: OverlayProps) {
  const { width: W, height: H } = analysis.image
  const maxSeverity = Math.max(1e-9, ...analysis.boxes.map(box => box.expected_severity ?? 0))
  const boxes = [...analysis.boxes].sort((a, b) => (a.expected_severity ?? 0) - (b.expected_severity ?? 0))
  const regions = !layers.regions || (kind !== null && kind !== 'add') ? []
    : analysis.missing.regions.filter(region => plan.includes(region.region_key) || kind === 'add')
  const missedTruth = truthOn ? analysis.evaluation?.ground_truth_boxes.filter(box => box.missed_by_prelabels) ?? [] : []
  const stagger = (index: number, count: number) => ({ animationDelay: `${Math.round(index * Math.min(24, 380 / Math.max(1, count)))}ms` })

  const style = (box: BoxEstimate) => {
    if (!layers.errors && !truthOn && !kind) return { color: '#ffffff', alpha: 0.75, weight: 1.25 }
    let color = KIND_COLOR[dominant(box)], alpha = 0.45 + 0.55 * Math.sqrt((box.expected_severity ?? 0) / maxSeverity), weight = alpha > 0.7 ? 2 : 1.5
    if (truthOn) { const trueKind = truthKind(box) ?? 'correct'; color = TRUTH_COLOR[trueKind] ?? '#ffffff'; alpha = trueKind === 'correct' ? 0.55 : 1; weight = 2 }
    if (kind === 'add') alpha = 0.12
    else if (kind) { alpha = 0.1 + 0.9 * Math.min(1, percentOf(events(box)[kind]) / 50); color = KIND_COLOR[kind] }
    return { color, alpha, weight }
  }
  const focusBox = selected?.startsWith('b') ? analysis.boxes.find(box => box.pred_id === Number(selected.slice(1))) : undefined
  const focusRegion = selected?.startsWith('r') ? analysis.missing.regions.find(region => region.region_key === Number(selected.slice(1))) : undefined
  const focus = focusBox?.xyxy ?? focusRegion?.xyxy

  return <>
    <image href={heatmapUrl ?? undefined} x={0} y={0} width={W} height={H} preserveAspectRatio="none" className={'heatmap' + (layers.heatmap && heatmapUrl ? ' is-on' : '')} style={{ pointerEvents: 'none' }} />
    {/* Spotlight: dim everything but the selected box or region. */}
    {focus && <path className="spotlight" fillRule="evenodd" d={`M0 0H${W}V${H}H0Z M${focus[0]} ${focus[1]}V${focus[3]}H${focus[2]}V${focus[1]}Z`} style={{ pointerEvents: 'none' }} />}
    {regions.map((region, index) => {
      const [x1, y1, x2, y2] = region.xyxy, order = plan.indexOf(region.region_key), lit = active === `r${region.region_key}`
      return <g key={'r' + region.region_key} className="shape appear" style={stagger(index, regions.length)} role="button" tabIndex={-1}
        aria-label={`Vùng nghi thiếu, khoảng ${region.expected_objects?.toFixed(1) ?? '?'} vật`}
        onClick={() => pick(`r${region.region_key}`)} onPointerEnter={() => hover(`r${region.region_key}`)} onPointerLeave={() => hover(null)}>
        <rect x={x1} y={y1} width={x2 - x1} height={y2 - y1} rx={4 / unit} className={'region' + (lit ? ' is-lit' : '')} strokeWidth={(lit ? 2 : 1.5) / unit} strokeDasharray={`${5 / unit} ${4 / unit}`} />
        <g transform={`translate(${x1} ${y1}) scale(${1 / unit})`} style={{ pointerEvents: 'none' }}>
          <circle r="10" fill="#49d3f2" /><text y="4.3" textAnchor="middle" fontSize="12" fontWeight="600" fill="#062027" fontFamily="inherit">{order >= 0 ? order + 1 : '·'}</text>
        </g>
      </g>
    })}
    {missedTruth.map(box => { const [x1, y1, x2, y2] = box.xyxy
      return <rect key={'t' + box.box_index} x={x1} y={y1} width={x2 - x1} height={y2 - y1} rx={2 / unit} fill="none" stroke="#ffffff" strokeWidth={2 / unit} strokeDasharray={`${3 / unit} ${3 / unit}`} style={{ pointerEvents: 'none' }} /> })}
    {layers.boxes && boxes.map((box, index) => {
      const [x1, y1, x2, y2] = box.xyxy, { color, alpha, weight } = style(box), lit = active === `b${box.pred_id}`
      return <g key={'b' + box.pred_id} className="shape appear" style={stagger(index, boxes.length)} role="button" tabIndex={-1} aria-label={`${box.class_name}, tin cậy ${percentOf(box.confidence ?? 0)}%`}
        onClick={() => pick(`b${box.pred_id}`)} onPointerEnter={() => hover(`b${box.pred_id}`)} onPointerLeave={() => hover(null)}>
        {lit && <rect x={x1} y={y1} width={x2 - x1} height={y2 - y1} rx={2 / unit} fill="none" stroke="rgba(0,0,0,0.7)" strokeWidth={6 / unit} />}
        <rect className="box" x={x1} y={y1} width={x2 - x1} height={y2 - y1} rx={2 / unit} stroke={color} strokeWidth={(lit ? 2.5 : weight) / unit} strokeOpacity={lit ? 1 : alpha} />
      </g>
    })}
    {focus && <Viewfinder xyxy={focus} unit={unit} />}
  </>
}

/** Viewfinder corners (the ALCE motif) around the selected box or region; constant on-screen size. */
function Viewfinder({ xyxy, unit }: { xyxy: [number, number, number, number]; unit: number }) {
  const [x1, y1, x2, y2] = xyxy, gap = 5 / unit, arm = Math.min(14 / unit, (x2 - x1) / 2 + gap, (y2 - y1) / 2 + gap)
  const a = x1 - gap, b = y1 - gap, c = x2 + gap, d = y2 + gap
  return <path className="viewfinder" d={`M${a} ${b + arm}V${b}H${a + arm} M${c - arm} ${b}H${c}V${b + arm} M${c} ${d - arm}V${d}H${c - arm} M${a + arm} ${d}H${a}V${d - arm}`}
    fill="none" stroke="#ffffff" strokeWidth={2 / unit} strokeLinecap="round" style={{ pointerEvents: 'none' }} />
}
