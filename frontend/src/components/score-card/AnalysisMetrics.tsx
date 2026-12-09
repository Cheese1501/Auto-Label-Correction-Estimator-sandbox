import { Box, Crosshair, Gauge, PlusSquare, Scan, Tags, Trash2 } from 'lucide-react'
import { useState } from 'react'
import type { ImageResult } from '../../types/domain'
import { operations } from '../../types/domain'
import { number, percent, savings } from '../../utils/format'
import { levelLabel, metadataLabel, operationLabel } from '../../utils/labels'
import { Badge, Info, Panel } from '../ui'

export function Scores({ image }: { image: ImageResult }) {
  const { correction, manual, quality } = image.estimate
  const ratio = correction != null && manual ? correction / manual : null
  const objectCount = image.estimatedObjectCount
  const rows = [
    {
      title: 'Độ khó theo mật độ', value: image.difficulty, tone: image.level?.toLowerCase() ?? 'neutral',
      badge: image.level, icon: Gauge,
      help: 'Số vật thể ước tính bằng số khung YOLO cộng số khung dự kiến thiếu, trừ số khung dự kiến thừa. Điểm chuẩn hóa số này về thang 0–1.',
      density: number(image.predictedBoxCount) + ' khung YOLO · '
        + (objectCount == null ? 'Chưa có ước tính số vật thể' : number(objectCount, Number.isInteger(objectCount) ? 0 : 1) + ' vật thể ước tính'),
    },
    { title: 'Chất lượng nhãn AI', value: quality, tone: 'blue', detail: 'Càng cao càng tốt', icon: Crosshair, help: 'Độ chính xác ước tính của nhãn AI trên thang 0–1.' },
    { title: 'Công sửa nhãn', value: image.effort, tone: 'purple', detail: ratio != null && ratio > 1 ? 'Tỷ lệ chưa giới hạn ' + number(ratio, 2) + '×' : 'So với gán thủ công', icon: Scan, help: 'Tỷ lệ chi phí sửa nhãn so với gán thủ công, giới hạn ở 1. Tỷ lệ gốc được hiển thị khi vượt 1.' },
  ]
  return <Panel title="Điểm đánh giá" subtitle="Ba chỉ số độc lập trên thang 0–1"><div className="scores">{rows.map(row => <div className={'score tone-' + row.tone} key={row.title}>
    <div className="score-label"><row.icon size={16} /><strong>{row.title}</strong><Info text={row.help} /></div>
    <div className="score-value"><strong>{number(row.value, 2)}</strong>{row.badge ? <Badge tone={row.badge}>{levelLabel[row.badge]}</Badge> : <small>{row.value == null ? 'Chưa có dữ liệu' : row.detail}</small>}</div>
    <div className="score-track"><i style={{ width: (row.value ?? 0) * 100 + '%' }} /></div>
    {row.density && <p className="score-counts">{row.density}</p>}
  </div>)}</div></Panel>
}
export function OperationsPanel({ image }: { image: ImageResult }) {
  const [compare, setCompare] = useState(false)
  const icons = [PlusSquare, Trash2, Scan, Tags]
  const tones = ['blue', 'red', 'amber', 'purple']
  const descriptions = ['Khung bị thiếu', 'Khung bị thừa', 'Vị trí hoặc kích thước', 'Sai loại đối tượng']
  const total = operations.every(op => image.operations[op] != null) ? operations.reduce((sum, op) => sum + image.operations[op]!, 0) : null
  return <Panel title="Thao tác sửa nhãn dự kiến" subtitle={number(total, total != null && total % 1 ? 1 : 0) + ' thao tác ước tính'}
    aside={image.proxy && <label className="check-label"><input type="checkbox" checked={compare} onChange={e => setCompare(e.target.checked)} /> Đối chiếu GT</label>}>
    <div className="operations-grid">{operations.map((op, index) => {
      const Icon = icons[index], value = image.operations[op]
      return <div key={op} className={'operation tone-' + tones[index]}><div><Icon size={16} /><strong title={op.toUpperCase()}>{operationLabel[op]}</strong></div><b>{number(value, value != null && value % 1 ? 1 : 0)}</b><small>{descriptions[index]}</small>{compare && <span>Theo GT <strong>{image.proxy?.operations[op] ?? '—'}</strong></span>}</div>
    })}</div>
  </Panel>
}
export function CostPanel({ image }: { image: ImageResult }) {
  const { correction, manual } = image.estimate
  const max = Math.max(correction ?? 0, manual ?? 0, 1)
  const delta = correction == null || manual == null ? null : manual - correction
  const relative = savings(correction, manual)
  return <Panel title="So sánh chi phí sửa và gán lại" subtitle="Đơn vị ước tính: giây mô phỏng" aside={<Info text="Chi phí do bộ mô phỏng ước tính. API cung cấp khoảng chênh lệch chi phí nếu có." />}>
    <div className="image-costs">{[['Sửa nhãn', correction], ['Gán lại', manual]].map(([label, value], i) => <div key={label}><span>{label}</span><div className="bar-track"><i style={{ background: i ? 'var(--subtle-bar)' : 'var(--blue)', width: (Number(value ?? 0) / max) * 100 + '%' }} /></div><strong>{number(value as number | null, 1)} s</strong></div>)}</div>
    <div className="cost-notes"><span>{image.interval ? (image.intervalKind === 'delta' ? 'Khoảng chênh lệch chi phí (90%)' : 'Khoảng chi phí sửa nhãn mô phỏng') + ' · ' + image.interval.map(n => number(n, 1)).join(' đến ') + ' s' : 'Chưa có khoảng dự đoán'}</span>
      {delta != null && <Badge tone={delta >= 0 ? 'green' : 'red'}>{number(Math.abs(delta), 1)} s {delta >= 0 ? 'tiết kiệm' : 'tăng thêm'}{relative != null && ' · ' + percent(Math.abs(relative))}</Badge>}</div>
  </Panel>
}
export function Metadata({ image }: { image: ImageResult }) {
  const count = image.predictedBoxCount
  const confs = image.predictions.flatMap(box => box.confidence == null ? [] : [box.confidence])
  return <Panel title="Thông tin ảnh" aside={<Box size={17} />}><dl className="metadata">
    {Object.entries({ 'Mã ảnh': image.id, 'Độ phân giải': image.width + ' × ' + image.height, 'Thời tiết': metadataLabel(image.weather), 'Thời điểm': metadataLabel(image.time), 'Bối cảnh': metadataLabel(image.scene), 'Số đối tượng phát hiện': count, 'Độ tin cậy trung bình': percent(confs.length ? confs.reduce((a, b) => a + b, 0) / confs.length : null), 'Phiên bản mô hình': image.model, 'Thời gian xử lý': image.latency == null ? '—' : number(image.latency) + ' ms' }).map(([label, value]) => <div key={label}><dt>{label}</dt><dd>{value ?? '—'}</dd></div>)}
  </dl></Panel>
}
