import { useState } from 'react'
import { Badge } from '../../components/ui'
import { classLabel } from '../../utils/labels'
import type { Candidate, CandidateSource, DemoBox, DemoRoute } from '../../services/demo'

export const routeName: Record<DemoRoute, string> = { ACCEPT: 'Duyệt nhanh', CORRECTION: 'Sửa nhãn', MANUAL: 'Vẽ lại từ đầu' }
export const routeTone: Record<DemoRoute, string> = { ACCEPT: 'green', CORRECTION: 'amber', MANUAL: 'red' }
export const routeAction: Record<DemoRoute, string> = {
  ACCEPT: 'Người duyệt liếc ảnh vài giây: đạt thì xác nhận, thấy lỗi thì chuyển sang sửa.',
  CORRECTION: 'Mở ảnh cùng khung AI, sửa chỗ sai và vẽ thêm vật bị sót.',
  MANUAL: 'Bỏ khung AI, gán nhãn lại từ đầu.',
}
export const reasonText: Record<string, string> = {
  LOW_PREDICTED_RISK: 'Rủi ro dự đoán thấp, qua mọi luật duyệt nhanh của policy đã khóa.',
  POSITIVE_EXPECTED_SAVING: 'Sửa khung AI rẻ hơn vẽ lại từ đầu.',
  MANUAL_NOT_MORE_EXPENSIVE: 'Sửa không rẻ hơn vẽ lại đủ nhiều: vẽ lại từ đầu.',
  HIGH_PREDICTED_EFFORT: 'Công sửa dự đoán rất cao (pre-label sai nhiều): vẽ lại từ đầu.',
}
export const sourceName: Record<CandidateSource, string> = { low_confidence: 'YOLO độ tin thấp', second: 'YOLO 1280 px', flip: 'YOLO ảnh lật' }
const sourceColor: Record<CandidateSource, string> = { low_confidence: '#f3bd67', second: '#ff8798', flip: '#c4a0ff' }

export const percent = (value: number | null | undefined, digits = 0) =>
  value == null || !Number.isFinite(value) ? '—' : (value * 100).toFixed(digits) + '%'
export const seconds = (value: number | null | undefined) =>
  value == null || !Number.isFinite(value) ? '—' : value >= 90 ? (value / 60).toFixed(1) + ' phút' : value.toFixed(0) + ' giây'
export const hours = (value: number | null | undefined) =>
  value == null || !Number.isFinite(value) ? '—' : value >= 3600 ? (value / 3600).toFixed(1) + ' giờ' : (value / 60).toFixed(0) + ' phút'
export const number = (value: number | null | undefined, digits = 1) =>
  value == null || !Number.isFinite(value) ? '—' : value.toFixed(digits)

export function RouteBadge({ route }: { route: DemoRoute }) {
  return <Badge tone={routeTone[route]}>{routeName[route]}</Badge>
}

export function WarningBadge() {
  return <Badge tone="red">Nghi sót người</Badge>
}

export function effortLevel(effort: number | null | undefined) {
  if (effort == null) return '—'
  return effort <= 0.2 ? 'Thấp' : effort <= 0.5 ? 'Trung bình' : 'Cao'
}

/** The image with the pre-label boxes (solid) and possible missed objects (dashed). */
export function BoxedImage({ url, width, height, prelabels, candidates }: {
  url: string; width: number; height: number; prelabels: DemoBox[]; candidates: Candidate[]
}) {
  const [showPrelabels, setShowPrelabels] = useState(true)
  const [showCandidates, setShowCandidates] = useState(true)
  const [hover, setHover] = useState<string>()
  const stroke = Math.max(2, width / 500)
  return <div className="demo-viewer">
    <div className="demo-viewer-tools">
      <label className="check-label"><input type="checkbox" checked={showPrelabels} onChange={e => setShowPrelabels(e.target.checked)} /> Khung AI ({prelabels.length})</label>
      <label className="check-label"><input type="checkbox" checked={showCandidates} onChange={e => setShowCandidates(e.target.checked)} /> Nghi bị sót ({candidates.length})</label>
      <span className="muted demo-hover">{hover ?? 'Rê chuột lên khung để xem lớp và độ tin'}</span>
    </div>
    <div className="demo-stage">
      <img src={url} alt="Ảnh đã tải lên" width={width} height={height} />
      <svg viewBox={`0 0 ${width} ${height}`} preserveAspectRatio="none" aria-hidden="true">
        {showPrelabels && prelabels.map((box, index) => {
          const [x1, y1, x2, y2] = box.box_xyxy
          const isPerson = box.class_name === 'pedestrian' || box.class_name === 'rider'
          return <rect key={'p' + index} x={x1} y={y1} width={x2 - x1} height={y2 - y1} fill="transparent"
            stroke={isPerson ? '#49d7a0' : '#8794ff'} strokeWidth={stroke}
            onMouseEnter={() => setHover(`Khung AI: ${classLabel(box.class_name)} · độ tin ${percent(box.confidence)}`)}
            onMouseLeave={() => setHover(undefined)} />
        })}
        {showCandidates && candidates.map((box, index) => {
          const [x1, y1, x2, y2] = box.box_xyxy
          return <rect key={'c' + index} x={x1} y={y1} width={x2 - x1} height={y2 - y1} fill="transparent"
            stroke={sourceColor[box.source]} strokeWidth={stroke} strokeDasharray={`${stroke * 4} ${stroke * 3}`}
            onMouseEnter={() => setHover(`Nghi bị sót (${sourceName[box.source]}): ${classLabel(box.class_name)} · độ tin ${percent(box.confidence)}`)}
            onMouseLeave={() => setHover(undefined)} />
        })}
      </svg>
    </div>
    <div className="demo-legend">
      <span><i style={{ background: '#8794ff' }} /> Khung AI</span>
      <span><i style={{ background: '#49d7a0' }} /> Khung AI (người)</span>
      {(Object.keys(sourceName) as CandidateSource[]).map(source => <span key={source}><i className="dashed" style={{ borderColor: sourceColor[source] }} /> {sourceName[source]}</span>)}
    </div>
  </div>
}
