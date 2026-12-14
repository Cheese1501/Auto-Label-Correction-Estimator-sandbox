import { useState, type ReactNode } from 'react'
import { decisionName, fixed, isValidNumber, percent } from '../../format'
import { Icon } from '../../kit'
import type { Analysis, QcTarget } from '../../types'
import { KINDS, KIND_COLOR, KIND_NAME, dominant, events, percentOf, type Item, type Kind } from './overlay'

const INITIAL_LOCATIONS = 3
const estimate = (value: number | null | undefined) => {
  if (!isValidNumber(value)) return '—'
  if (value === 0) return '0'
  return value > 0 && value < 0.05 ? '< 0,1' : `≈ ${fixed(value)}`
}

type CheckLocationsProps = {
  analysis: Analysis; kind: Kind; plan: number[]; selected: Item | null; pick: (item: Item) => void
}

/** The error filter doubles as a short list of places to inspect on the image. */
function CheckLocations({ analysis, kind, plan, selected, pick }: CheckLocationsProps) {
  const [showAll, setShowAll] = useState(false)
  const locations = kind === 'add'
    ? [...analysis.missing.regions]
      .map(region => ({ region, order: plan.indexOf(region.region_key) }))
      .sort((a, b) => (a.order < 0 ? plan.length : a.order) - (b.order < 0 ? plan.length : b.order)
        || (b.region.expected_objects ?? 0) - (a.region.expected_objects ?? 0))
      .map(({ region, order }) => ({
        item: `r${region.region_key}` as const,
        label: order >= 0 ? `Vùng ${order + 1}` : 'Vùng ngoài kế hoạch',
        value: isValidNumber(region.expected_objects) ? `${estimate(region.expected_objects)} vật` : '—',
      }))
    : analysis.boxes.filter(box => dominant(box) === kind)
      .sort((a, b) => (b.expected_severity ?? 0) - (a.expected_severity ?? 0))
      .map(box => ({ item: `b${box.pred_id}` as const, label: box.class_name, value: percent(events(box)[kind], 0) }))

  if (locations.length === 0) return <p className="small image-location-empty">Chưa có vị trí cụ thể cho loại lỗi này.</p>
  return <div className="image-locations" role="group" aria-label={`Vị trí cần kiểm: ${KIND_NAME[kind]}`}>
    {(showAll ? locations : locations.slice(0, INITIAL_LOCATIONS)).map(({ item, label, value }) =>
      <button key={item} type="button" className="image-location" aria-pressed={selected === item}
        onClick={() => pick(item)}>
        <span>{label}</span><span className="small">{value}</span>
      </button>
    )}
    {locations.length > INITIAL_LOCATIONS && <button type="button" className="image-location-more"
      aria-expanded={showAll} onClick={() => setShowAll(value => !value)}>
      {showAll ? 'Thu gọn vị trí' : `Xem thêm ${locations.length - INITIAL_LOCATIONS} vị trí`}
    </button>}
  </div>
}

export function AnnotationChecks({ analysis, kind, setKind, plan, selected, pick, manual, truth }: {
  analysis: Analysis; kind: Kind | null; setKind: (kind: Kind | null) => void; plan: number[];
  selected: Item | null; pick: (item: Item) => void; manual: boolean; truth?: Record<string, number | null>
}) {
  return <section className="image-inspector-section" aria-labelledby="image-checks">
    <div className="image-inspector-heading">
      <h2 id="image-checks">{manual ? 'Lỗi nhãn AI' : 'Cần kiểm trên ảnh'}</h2>
      {!truth && <span className="small">Thao tác dự kiến</span>}
    </div>
    {truth && <div className="kind-head small"><span>AI ước lượng</span><span>Nhãn chuẩn</span></div>}
    <div className="kind-list">
      {KINDS.map(key => <div key={key}>
        <button type="button" className="kind-row" aria-pressed={kind === key} onClick={() => setKind(kind === key ? null : key)}>
          <span className={`kind-swatch${key === 'add' ? ' kind-ring' : ''}`} aria-hidden="true"
            style={key === 'add' ? { borderColor: KIND_COLOR[key] } : { background: KIND_COLOR[key] }} />
          <span>{KIND_NAME[key]}</span>
          <span className="kind-value">{estimate(analysis.expected_operations[key])}</span>
          {truth && <span className="kind-truth">{fixed(truth[key], 0)}</span>}
        </button>
        {kind === key && <CheckLocations analysis={analysis} kind={key} plan={plan} selected={selected} pick={pick} />}
      </div>)}
    </div>
  </section>
}

export function ImageEstimate({ choice, before }: { choice: QcTarget; before: number }) {
  return <section className="image-inspector-section" aria-label="Kết quả dự kiến">
    <dl className="image-estimates">
      <div>
        <dt>Công sức mô phỏng</dt>
        <dd>{fixed(choice.predicted_workload, 0)} <span>giây</span></dd>
      </div>
      <div>
        <dt>Lỗi ước lượng</dt>
        <dd>{Number.isFinite(before) && <>{percent(before, 0)} → </>}{percent(choice.predicted_weighted_error_rate)}</dd>
      </div>
    </dl>
    <p className="small">Ước lượng cho ảnh này · mục tiêu tính trên cả lô.</p>
  </section>
}

export function DecisionExplanation({ analysis, choice }: { analysis: Analysis; choice: QcTarget }) {
  const manual = choice.decision === 'manual_annotation'
  const objects = analysis.quality_constrained?.predicted_weighted_objects ?? 0
  const alternative = manual ? choice.alternatives?.assisted : choice.alternatives?.manual ?? {
    predicted_workload: choice.manual_option_predicted_workload,
    predicted_weighted_error_rate: objects > 0 ? choice.manual_option_predicted_weighted_residual_errors / objects : 0,
  }
  return <details className="image-why image-inspector-section">
    <summary>Vì sao chọn?<Icon name="chevron" size={16} /></summary>
    <div className="image-why-content">
      <p className="caption">ALCE cân đối công sức và lỗi còn lại theo mục tiêu đã chọn cho lô.</p>
      {alternative ? <table className="image-comparison">
        <thead><tr><th scope="col">Phương án</th><th scope="col">Giây mô phỏng</th><th scope="col">Lỗi còn lại ước lượng</th></tr></thead>
        <tbody>
          <tr className="is-recommended"><th scope="row">{decisionName[choice.decision]} <span className="small">Đề xuất</span></th>
            <td>{fixed(choice.predicted_workload, 0)}</td><td>{percent(choice.predicted_weighted_error_rate)}</td></tr>
          <tr><th scope="row">{manual ? 'Dùng nhãn AI' : 'Gán từ đầu'}</th>
            <td>{fixed(alternative.predicted_workload, 0)}</td><td>{percent(alternative.predicted_weighted_error_rate)}</td></tr>
        </tbody>
      </table> : <p className="small">Chưa có số liệu cho phương án dùng nhãn AI.</p>}
    </div>
  </details>
}

export function TruthSummary({ result, choice }: {
  result: NonNullable<NonNullable<Analysis['evaluation']>['quality_constrained']>['targets'][number]; choice: QcTarget
}) {
  return <section className="image-inspector-section truth-note" aria-label="Đối chiếu nhãn chuẩn">
    <h2>Đối chiếu nhãn chuẩn</h2>
    <p className="caption">{fixed(result.realized_workload, 0)} giây mô phỏng · lỗi còn lại {percent(result.realized_weighted_error_rate)}</p>
    <p className="small">Tốt nhất theo nhãn chuẩn: {decisionName[result.oracle_decision]}{result.oracle_decision === choice.decision ? ' · trùng đề xuất' : ''}</p>
  </section>
}

/** Card for the box or region under the pointer or selected (inside the viewer). */
export function SelectionCard({ analysis, item, plan, truthLabel, closable, close }: {
  analysis: Analysis; item: Item; plan: number[]; truthLabel?: string; closable: boolean; close: () => void
}) {
  if (item.startsWith('b')) {
    const box = analysis.boxes.find(entry => entry.pred_id === Number(item.slice(1)))
    if (!box) return null
    const value = events(box)
    return <CardFrame swatch={`2px solid ${KIND_COLOR[dominant(box)]}`} title={box.class_name} meta={`tin cậy ${percentOf(box.confidence ?? 0)}%`} closable={closable} close={close}>
      {(['delete', 'resize', 'relabel'] as const).map(key => <CardRow key={key} name={KIND_NAME[key]} color={KIND_COLOR[key]} value={`${percentOf(value[key])}%`} width={`${percentOf(value[key])}%`} />)}
      {truthLabel && <span className="caption" style={{ color: 'var(--ink)' }}>Theo nhãn chuẩn: {truthLabel}</span>}
    </CardFrame>
  }
  const key = Number(item.slice(1)), region = analysis.missing.regions.find(entry => entry.region_key === key), order = plan.indexOf(key)
  if (!region) return null
  return <CardFrame swatch="1.5px dashed #49d3f2" title="Vùng nghi thiếu vật" meta={order >= 0 ? `xem thứ ${order + 1}` : 'ngoài kế hoạch'} closable={closable} close={close}>
    <CardRow name="Số vật" color="#49d3f2" value={`≈ ${fixed(region.expected_objects)}`} width={`${Math.min(100, (region.expected_objects ?? 0) / 3 * 100)}%`} />
  </CardFrame>
}

function CardFrame({ swatch, title, meta, closable, close, children }: { swatch: string; title: string; meta: string; closable: boolean; close: () => void; children: ReactNode }) {
  return <div className="selection-card" onPointerDown={event => event.stopPropagation()}>
    <div className="selection-head">
      <span className="kind-swatch" style={{ border: swatch, background: 'none' }} />
      <strong>{title}</strong><span className="small">{meta}</span>
      {closable && <button type="button" className="icon-button" onClick={close} aria-label="Bỏ chọn"><Icon name="close" size={14} /></button>}
    </div>
    {children}
  </div>
}

function CardRow({ name, color, value, width }: { name: string; color: string; value: string; width: string }) {
  return <div className="card-row">
    <span className="muted">{name}</span>
    <span className="bar-track thin"><span className="bar-fill" style={{ background: color, width }} /></span>
    <span className="card-value">{value}</span>
  </div>
}
