import { Ban, ChevronDown, CircleCheck, Clock, Minus, PenLine, Plug, ScanSearch, TriangleAlert, X } from 'lucide-react'
import { useMutation } from '@tanstack/react-query'
import { cvatApi } from '../../services/cvat'
import { useWorkspace } from '../../hooks/workspace'
import type { ImageResult, Route } from '../../types/domain'
import { number, percent } from '../../utils/format'
import {
  compareCosts, comparisonSentence, costDifferenceIsUncertain, deltaInterval,
  recommendedOption, signedSeconds, simulatedSeconds, type CostOption,
} from '../../utils/costComparison'
import { profileLabel, reasonLabel, routeLabel, routeTitle, traceStateLabel, traceStepLabel } from '../../utils/labels'
import { Badge, Button, Panel } from '../ui'
import { JevReviewPanel, type JevAccess } from './ManualJevPanel'

const actionText: Record<Route, string> = {
  AI_ASSISTED: 'Mở ảnh cùng khung AI, kiểm tra toàn ảnh rồi sửa chỗ sai.',
  ACCEPT: 'Giữ các khung AI hiện có.',
  CORRECTION: 'Dùng khung AI làm điểm xuất phát rồi sửa.',
  MANUAL: 'Mở ảnh trống và vẽ khung từ đầu.',
}
const costOptions: { option: CostOption; label: string }[] = [
  { option: 'correction', label: 'Kiểm tra và sửa nhãn AI' },
  { option: 'manual', label: 'Gán nhãn từ đầu' },
]
const isEstimate = (value: number | null): value is number => value != null && Number.isFinite(value)

export function Recommendation({ image, jev }: { image: ImageResult; jev: JevAccess }) {
  const { route, correction, manual } = image.estimate
  const comparison = compareCosts(correction, manual)
  const sentence = comparisonSentence(comparison)
  const recommended = recommendedOption(route)
  const uncertain = costDifferenceIsUncertain(image)
  const values = { correction, manual }
  const scale = Math.max(isEstimate(correction) ? correction : 0, isEstimate(manual) ? manual : 0)
  const RouteIcon = route === 'MANUAL' ? PenLine : ScanSearch
  // Exactly one place per image calls Jev: beside the warning when the comparison is unclear,
  // otherwise below the cost comparison.
  const jevBesideWarning = uncertain && jev.status === 'available'
  const jevInCard = !uncertain && jev.status === 'available'
  return <section className={'panel recommendation tone-' + route.toLowerCase()} aria-labelledby="recommendation-title">
    <div className="recommendation-heading"><span>Đề xuất xử lý</span>{image.routingSource === 'jev' && <Badge tone="purple">Theo Jev</Badge>}</div>
    <h2 id="recommendation-title" className="recommendation-title"><RouteIcon size={24} aria-hidden="true" />{routeTitle[route]}</h2>
    <p className="recommendation-action">{actionText[route]}</p>
    <div className="cost-compare" role="group" aria-labelledby="cost-compare-title">
      <div className="cost-compare-head"><strong id="cost-compare-title">Chi phí ước tính</strong><small>đơn vị: giây mô phỏng</small></div>
      {costOptions.map(({ option, label }) => {
        const value = values[option]
        const chosen = recommended === option
        return <div key={option} className={'cost-option' + (chosen ? ' is-recommended' : '')}>
          <span className="cost-option-label">{label}{chosen && <span className="recommended-tag"><CircleCheck size={13} aria-hidden="true" /> Đề xuất</span>}</span>
          <div className="cost-option-bar">
            <div className="bar-track" aria-hidden="true"><i style={{ width: !isEstimate(value) || scale <= 0 ? 0 : (value / scale) * 100 + '%' }} /></div>
            {isEstimate(value) ? <b>{simulatedSeconds(value)} giây</b> : <b className="is-missing">Chưa có ước tính</b>}
          </div>
        </div>
      })}
      {sentence && <p className="cost-sentence">{sentence}</p>}
    </div>
    {uncertain && <div className="cost-uncertain-block">
      <div className="cost-uncertain-row">
        <p className="cost-uncertain"><TriangleAlert size={16} aria-hidden="true" /> Chưa rõ phương án nào ít tốn công hơn</p>
        {jev.status === 'unavailable' && <span className="jev-unavailable" title={jev.unavailableReason}><Ban size={14} aria-hidden="true" /> Jev chưa khả dụng</span>}
      </div>
      {jev.status === 'unavailable' && jev.unavailableReason && <p className="jev-unavailable-reason">{jev.unavailableReason}</p>}
      {jevBesideWarning && <JevReviewPanel image={image} access={jev} />}
    </div>}
    {jevInCard && <div className="recommendation-jev"><JevReviewPanel image={image} access={jev} /></div>}
  </section>
}

// Codes, versions and configuration for readers who want to trace a decision.
export function DecisionTechnical({ image }: { image: ImageResult }) {
  return <section className="technical-section"><h3>Phân luồng</h3><dl className="metadata">
    <div><dt>Nguồn quyết định</dt><dd>{image.routingSource === 'jev' ? 'Đề xuất Jev do người dùng áp dụng' : 'Mô hình ước tính đã khóa'}</dd></div>
    <div><dt>Phiên bản mô hình</dt><dd>{image.model || '—'}</dd></div>
    <div><dt>Phiên bản thí nghiệm</dt><dd>{image.experimentVersion ?? '—'}</dd></div>
    <div><dt>Cấu hình chi phí</dt><dd>{image.costProfile ? profileLabel(image.costProfile) : '—'}</dd></div>
    <div><dt>Mã quyết định</dt><dd>{image.estimate.route}</dd></div>
    {deltaInterval(image) && <div><dt>Khoảng 90% của chênh lệch (gán từ đầu − dùng nhãn AI)</dt><dd>{deltaInterval(image)!.map(signedSeconds).join(' đến ')} giây mô phỏng<small>Số dương nghiêng về dùng nhãn AI, số âm nghiêng về gán từ đầu. Do mô hình riêng dự đoán, không quyết định đề xuất.</small></dd></div>}
    {image.intervalKind !== 'delta' && image.interval && <div><dt>Khoảng chi phí sửa nhãn (90%)</dt><dd>{image.interval.map(value => number(value, 1)).join(' đến ')} giây mô phỏng</dd></div>}
    {image.experimentVersion !== 'v3' && <div><dt>Xác suất có lỗi đáng kể</dt><dd>{percent(image.estimate.risk)}</dd></div>}
    <div><dt>Jev</dt><dd>{image.experimentVersion === 'v3' ? 'Chỉ để tham khảo' : image.jev.triggered ? 'Đã gọi' : 'Chưa gọi'}</dd></div>
  </dl>
    {image.reasonCodes.length > 0 && <div className="reason-codes">{image.reasonCodes.map(reason => <span key={reason} title={reason}>{reasonLabel(reason)} <code>{reason}</code></span>)}</div>}
  </section>
}
export function Trace({ image }: { image: ImageResult }) {
  const states = { Completed: CircleCheck, Skipped: Minus, Processing: Clock, Failed: X }
  return <section className="technical-section"><h3>Nhật ký xử lý</h3>
    <ol className="trace">{image.trace.map(({ step, state, detail }) => {
      const Icon = states[state]
      return <li key={step}><Icon size={16} className={'trace-' + state.toLowerCase()} /><div>{traceStepLabel(step)}{detail && <small>{detail}</small>}</div><span>{traceStateLabel[state]}</span></li>
    })}</ol>
  </section>
}
export function JevPanel({ image }: { image: ImageResult }) {
  if (!image.jev.triggered) return null
  const before = image.jev.before, after = image.estimate
  const changed = before && before.route !== after.route
  const relativeToProxy = image.proxy && before?.correction != null && after.correction != null ? {
    left: Math.abs(before.correction - image.proxy.correction),
    right: Math.abs(after.correction - image.proxy.correction),
  } : null
  return <details className="result-disclosure jev-panel"><summary><span><strong>Trước và sau Jev</strong><small>{changed ? routeLabel[before.route] + ' → ' + routeLabel[after.route] : 'So sánh ước tính ban đầu và kết quả cuối'}</small></span><ChevronDown size={16} /></summary>
    <div className="jev-body"><p>{image.jev.reason}</p>
      {before && <table className="data-table"><thead><tr><th>Chỉ số</th><th>Trước Jev</th><th>Sau hợp nhất</th><th>Chênh lệch</th></tr></thead>
        <tbody>{([
          ['Chất lượng', before.quality, after.quality, false],
          ['Sửa nhãn (giây mô phỏng)', before.correction, after.correction, false],
          ['Gán lại (giây mô phỏng)', before.manual, after.manual, false],
          ['Rủi ro lỗi', before.risk, after.risk, true],
        ] as const).map(([label, a, b, relative]) => <tr key={label}><th>{label}</th><td>{relative ? percent(a) : number(a, 2)}</td><td>{relative ? percent(b) : number(b, 2)}</td><td>{a == null || b == null ? '—' : relative ? number((b - a) * 100, 1) + ' điểm %' : number(b - a, 2)}</td></tr>)}
        <tr><th>Quyết định</th><td><Badge tone={before.route}>{routeLabel[before.route]}</Badge></td><td><Badge tone={after.route}>{routeLabel[after.route]}</Badge></td><td>{changed ? 'Thay đổi' : 'Giữ nguyên'}</td></tr>
        {relativeToProxy && <tr><th>Sai số so với GT (giây mô phỏng)</th><td>{number(relativeToProxy.left, 1)}</td><td>{number(relativeToProxy.right, 1)}</td><td>{number(relativeToProxy.right - relativeToProxy.left, 1)}</td></tr>}</tbody>
      </table>}
      {changed && <p>{image.explanation}</p>}
    </div>
  </details>
}
export function CvatPanel({ image }: { image: ImageResult }) {
  const { mode, health, setSync, sync } = useWorkspace()
  const current = sync[image.id] ?? image.cvat
  const allowed = mode === 'live' && health?.cvat === 'Configured'
  const mutation = useMutation({ mutationFn: () => cvatApi.send([image.id]), onSuccess: setSync })
  const route = image.estimate.route
  return <Panel title="Chuyển sang CVAT" aside={<Plug size={17} />}>
    <div className="cvat-panel"><p>{route === 'MANUAL' ? 'Gửi ảnh trống để gán nhãn từ đầu và chuyển qua kiểm tra.' : 'Gửi ảnh cùng khung AI để kiểm tra toàn ảnh, chỉnh sửa và chuyển qua kiểm tra chất lượng.'}</p>
      {current.status === 'SYNCED' ? <div className="cvat-result"><Badge tone="blue">{current.workflowStatus === 'pending_assisted_review' ? 'Chờ kiểm tra và sửa' : current.workflowStatus === 'pending_manual' ? 'Chờ gán nhãn' : current.jobState ?? 'Đã chuyển'}</Badge><span>Task {current.taskId} · Job {current.jobId ?? 'đang chờ'}</span></div> : <div className="cvat-result"><Badge>Chưa chuyển</Badge>{!allowed && <span>Chưa có kết nối CVAT.</span>}</div>}
      {current.url ? <Button asChild variant="default"><a href={current.url} target="_blank" rel="noreferrer">Mở trong CVAT</a></Button> : <Button variant="default" disabled={!allowed || mutation.isPending || current.status === 'SYNCED'} onClick={() => mutation.mutate()}><Plug size={15} /> {mutation.isPending ? 'Đang gửi…' : 'Gửi sang CVAT'}</Button>}
      {mutation.isError && <p className="field-error" role="alert">{mutation.error.message}</p>}
    </div>
  </Panel>
}
