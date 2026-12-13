import { useState } from 'react'
import { operations, type ImageResult } from '../../types/domain'
import { number, percent } from '../../utils/format'
import { levelLabel, metadataLabel, operationLabel } from '../../utils/labels'
import { Badge, Info, Panel } from '../ui'

const missing = 'Chưa có ước tính'
const isEstimate = (value: number | null | undefined): value is number => value != null && Number.isFinite(value)

// The model has no quality thresholds, so the score is shown on its raw 0–1 scale without a level.
export function QualityPanel({ image }: { image: ImageResult }) {
  const { quality } = image.estimate
  return <Panel title="Chất lượng nhãn AI" className="quality-panel">
    <div className="quality-body">
      {isEstimate(quality) ? <>
        <p className="quality-score" aria-label={'Điểm chất lượng ' + number(quality, 2) + ' trên 1'}><strong>{number(quality, 2)}</strong><span>/ 1</span></p>
        <div className="score-track" aria-hidden="true"><i style={{ width: Math.min(1, Math.max(0, quality)) * 100 + '%' }} /></div>
      </> : <p className="quality-score is-missing"><strong>{missing}</strong></p>}
      <p className="metric-note">Điểm do mô hình ước tính, điểm cao hơn thể hiện nhãn dự kiến tốt hơn.</p>
    </div>
  </Panel>
}

const approximate = (value: number | null) => !isEstimate(value) ? '—' : (Number.isInteger(value) ? '' : '≈') + number(Math.round(value))
const exact = (value: number | null) => !isEstimate(value) ? missing : 'Ước tính gốc ' + value.toLocaleString('vi-VN', { maximumFractionDigits: 20 })

export function OperationsPanel({ image }: { image: ImageResult }) {
  const [compare, setCompare] = useState(false)
  const available = operations.some(op => isEstimate(image.operations[op]))
  const total = operations.every(op => isEstimate(image.operations[op])) ? operations.reduce((sum, op) => sum + image.operations[op]!, 0) : null
  return <Panel title="Thao tác sửa dự kiến" className="operations-panel"
    aside={image.proxy && available && <label className="check-label"><input type="checkbox" checked={compare} onChange={e => setCompare(e.target.checked)} /> Đối chiếu nhãn chuẩn</label>}>
    {available ? <div className="operations-grid">{operations.map(op => {
      const value = image.operations[op]
      return <div key={op} className="operation"><span className="operation-name">{operationLabel[op]}</span><b title={exact(value)} aria-label={operationLabel[op] + ': ' + exact(value)}>{approximate(value)}</b>{compare && <span>Theo nhãn chuẩn <strong>{image.proxy?.operations[op] ?? '—'}</strong></span>}</div>
    })}</div> : <p className="quality-score is-missing operations-missing"><strong>{missing}</strong></p>}
    <p className="metric-note operations-note">{total != null && <><strong title={exact(total)}>{approximate(total)} thao tác</strong> cho cả ảnh. </>}Số dự kiến chỉ mô tả khối lượng công việc, không chỉ ra khung nào sai.</p>
  </Panel>
}

// Reference values kept out of the first screen: effort ratio and density difficulty.
export function EffortDetails({ image }: { image: ImageResult }) {
  const { correction, manual } = image.estimate
  const ratio = image.effortRatio ?? (isEstimate(correction) && isEstimate(manual) && manual > 0 ? correction / manual : null)
  const count = image.estimatedObjectCount
  return <section className="technical-section"><h3>Công sửa và độ khó</h3><dl className="metadata">
    <div><dt className="label-with-hint">Tỷ lệ công sửa<Info text="Chi phí kiểm tra và sửa với nhãn AI chia cho chi phí gán từ đầu. Nhỏ hơn 1 nghĩa là dùng nhãn AI ít tốn công hơn." /></dt>
      <dd>{isEstimate(ratio) ? number(ratio, 2) + ' × chi phí gán từ đầu' : missing}</dd></div>
    <div><dt className="label-with-hint">Độ khó theo mật độ<Info text="Điểm 0–1 dựa trên số vật thể ước tính, có tính cả khung thiếu và thừa. Chưa xét ánh sáng hay che khuất." /></dt>
      <dd>{isEstimate(image.difficulty) ? number(image.difficulty, 2) + ' / 1 ' : missing}{image.level && <Badge tone={image.level}>{levelLabel[image.level]}</Badge>}</dd></div>
    <div><dt>Số khung nhãn AI</dt><dd>{number(image.predictedBoxCount)}</dd></div>
    <div><dt>Số vật thể ước tính</dt><dd>{isEstimate(count) ? (Number.isInteger(count) ? '' : '≈') + number(count, Number.isInteger(count) ? 0 : 1) : missing}</dd></div>
  </dl></section>
}

export function Metadata({ image }: { image: ImageResult }) {
  const confs = image.predictions.flatMap(box => box.confidence == null ? [] : [box.confidence])
  return <section className="technical-section"><h3>Thông tin ảnh</h3><dl className="metadata">
    {Object.entries({ 'Mã ảnh': image.id, 'Độ phân giải': image.width + ' × ' + image.height, 'Thời tiết': metadataLabel(image.weather), 'Thời điểm': metadataLabel(image.time), 'Bối cảnh': metadataLabel(image.scene), 'Số đối tượng phát hiện': image.predictedBoxCount, 'Độ tin cậy trung bình': percent(confs.length ? confs.reduce((a, b) => a + b, 0) / confs.length : null), 'Phiên bản mô hình': image.model, 'Thời gian xử lý': image.latency == null ? '—' : number(image.latency) + ' ms' }).map(([label, value]) => <div key={label}><dt>{label}</dt><dd>{value ?? '—'}</dd></div>)}
  </dl></section>
}
