// Tổng quan lô: result first (error before → after, simulated effort, saving), then the option
// comparison, the decision split, the image list and the plan review before sending to CVAT.
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { useEffect, useMemo, useState } from 'react'
import { Link, useNavigate, useParams } from 'react-router-dom'
import { api } from '../api'
import { useTarget } from '../context'
import { PUBLIC_DEMO } from '../deployment'
import { decisionName, fixed, savingKind, savingPercent, savingText, secondsValue } from '../format'
import { Corners, DECISION_COLOR, DECISION_ORDER, EvidenceTag, Icon, Mark, MetricLabel, Problem, Sheet, Skeleton, Spinner, Stat, Tabs, TargetControl, targetLabel } from '../kit'
import { METRIC } from '../metrics'
import { DecisionBadge, DecisionMix, Thumb } from '../parts'
import type { BatchImage, BatchView, Decision, Target } from '../types'
import '../styles/analysis.css'

const percentText = (value: number | null | undefined, digits = 1) => value == null || !Number.isFinite(value) ? '—' : `${fixed(value * 100, digits)}%`

export default function BatchOverview() {
  const { batchId = '' } = useParams()
  const [target, setTarget] = useTarget()
  const view = useQuery({ queryKey: ['batch', batchId, target], queryFn: () => api.batch(batchId, target), placeholderData: previous => previous })
  const [reviewing, setReviewing] = useState(false)
  const stuck = useStuck()
  const data = view.data

  return <main className="page">
    <div className={'action-bar' + (stuck ? ' is-stuck' : '')}>
      <header className="page-header">
        <div className="heading">
          <Link to={`/analysis?target=${target}`} className="crumb" viewTransition><Icon name="back" size={14} />Phân tích</Link>
          <h1 className="page-title">{data?.batch.name ?? ' '}</h1>
        </div>
        <div className="actions">
          <TargetControl value={target} onChange={setTarget} />
          <button type="button" className="button button-primary" disabled={!data} onClick={() => setReviewing(true)}>Duyệt kế hoạch</button>
        </div>
      </header>
    </div>

    {view.isPending ? <><Skeleton height={150} /><Skeleton height={220} /><Skeleton height={360} /></>
      : view.error ? <Problem title="Không tải được lô ảnh" message={view.error.message} retry={() => void view.refetch()} />
      : data && <div className="section" style={{ gap: 'var(--s6)', opacity: view.isPlaceholderData ? 0.55 : 1, transition: 'opacity var(--d2)' }}>
        <Verdict view={data} target={target} />
        <div className="overview-grid">
          <Comparison view={data} />
          <section className="section" aria-labelledby="mix">
            <div className="section-head"><h2 id="mix" className="section-title">Phân bổ quyết định</h2><span className="caption">{data.plan.images} ảnh</span></div>
            <DecisionMix counts={data.plan.decision_counts} />
          </section>
        </div>
        <ImageList view={data} target={target} />
      </div>}
    {reviewing && data && <PlanReview view={data} target={target} onClose={() => setReviewing(false)} />}
  </main>
}

/** True once the page has scrolled, to draw the sticky bar's bottom rule. */
function useStuck() {
  const [stuck, setStuck] = useState(false)
  useEffect(() => {
    const update = () => setStuck(scrollY > 8)
    update()
    addEventListener('scroll', update, { passive: true })
    return () => removeEventListener('scroll', update)
  }, [])
  return stuck
}

function Verdict({ view, target }: { view: BatchView; target: Target }) {
  const { plan } = view
  const rate = plan.proposed?.weighted_error_rate ?? NaN
  const met = rate <= plan.target_weighted_error_rate + 1e-9
  const total = plan.proposed?.total_workload, fixedTotal = plan.fixed_option.predicted?.total_workload
  const kind = savingKind(total, fixedTotal)
  return <section aria-label="Kết quả của lô" className="section">
    <div className="verdict">
      <Corners />
      <div className="verdict-main">
        <span className="stat-label"><MetricLabel metric="residualError" text="Lỗi nhãn của lô, trước và sau kế hoạch" className="stat-label" /><EvidenceTag kind="estimate" /></span>
        <div className="verdict-rates" key={target}>
          <span className="verdict-from changed" title={METRIC.initialError.name}>{percentText(plan.unreviewed_weighted_error_rate)}</span>
          <svg className="verdict-arrow" width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" role="img" aria-label="sau kế hoạch còn"><path d="M5 12h14M13 6l6 6-6 6" /></svg>
          <span className="figure figure-l changed">{percentText(rate)}</span>
        </div>
        <span className={'verdict-status ' + (met ? 'good' : 'warn')}><Mark color="currentColor" round />
          {met ? `Đạt mục tiêu ${targetLabel(target)} cho cả lô` : `Cao hơn mục tiêu ${targetLabel(target)} ${fixed((rate - plan.target_weighted_error_rate) * 100)} điểm %`}</span>
      </div>
      <p className="caption verdict-note">Tỉ lệ lỗi tính gộp: tổng lỗi còn lại chia tổng số vật của cả lô. Hệ số được khóa để tập lớn đạt mục tiêu ở mức trung bình; lô nhỏ có thể lệch một chút.</p>
    </div>
    <div className="container"><div className="stat-strip">
      <Stat label="Số ảnh" value={plan.images} />
      <Stat metric="workload" label="Công sức dự kiến" value={secondsValue(total)} unit="s" changeKey={target}
        detail={`${fixed(plan.proposed?.mean_workload, 0)} s mỗi ảnh, giây mô phỏng`} />
      <Stat metric="saving" label={kind === 'extra' ? 'Tốn thêm so với phương án cố định' : 'Tiết kiệm so với phương án cố định'}
        value={fixedTotal == null ? '—' : kind === 'same' ? 'Tương đương' : secondsValue(Math.abs((fixedTotal ?? 0) - (total ?? 0)))} unit={fixedTotal == null || kind === 'same' ? undefined : 's'}
        tone={kind === 'saving' ? 'good' : kind === 'extra' ? 'warn' : undefined} changeKey={target}
        detail={fixedTotal == null ? 'Chưa có phương án cố định' : kind === 'same' ? `Phương án cố định cũng cần ${secondsValue(fixedTotal)} s` : `${savingPercent(total, fixedTotal)} của ${secondsValue(fixedTotal)} s nếu dùng phương án cố định`} />
    </div></div>
  </section>
}

function Comparison({ view }: { view: BatchView }) {
  const { plan } = view
  const target = plan.target_weighted_error_rate
  const alce = plan.proposed
  const rows = [
    { key: 'alce', name: 'ALCE', note: 'mỗi ảnh một phương án', color: 'var(--accent)', summary: alce },
    { key: 'fixed', name: 'Phương án cố định', note: 'một cách làm cho mọi ảnh', color: 'var(--neutral)', summary: plan.fixed_option.predicted },
    { key: 'manual', name: 'Gán từ đầu toàn bộ', note: 'bỏ mọi nhãn AI', color: 'var(--manual)', summary: plan.manual_only.predicted },
  ]
  const top = Math.max(1, ...rows.map(row => row.summary?.total_workload ?? 0))
  const digits = target <= 0.02 ? 2 : 1
  return <section className="section container" aria-labelledby="compare">
    <div className="section-head"><h2 id="compare" className="section-title">So sánh phương án</h2><span className="caption">giây mô phỏng cho cả lô</span></div>
    <div className="compare reveal-bars">
      <div className="compare-head"><span /><span /><span>Công sức</span><span>Lỗi còn lại</span></div>
      {rows.map((row, index) => {
        const summary = row.summary
        const over = summary && summary.weighted_error_rate > target + 1e-9
        return <div key={row.key} className={'compare-row' + (row.key === 'alce' ? ' is-alce' : '')}>
          <span className="compare-name"><Mark color={row.color} /><span><span className="nowrap">{row.name}</span><span className="small" style={{ display: 'block' }}>{row.note}</span></span></span>
          <div className="bar-track" role="img" aria-label={`${row.name}: ${secondsValue(summary?.total_workload)} giây`}>
            <div className="bar-fill" style={{ width: `${(summary?.total_workload ?? 0) / top * 100}%`, background: row.color, '--index': index } as React.CSSProperties} />
          </div>
          {summary ? <>
            <span className="compare-value"><strong>{secondsValue(summary.total_workload)}</strong> s
              {row.key !== 'alce' && <span className={'compare-delta ' + (savingKind(alce?.total_workload, summary.total_workload) === 'saving' ? 'good' : 'muted')}>
                ALCE {savingText(alce?.total_workload, summary.total_workload).toLowerCase()}</span>}</span>
            <span className={'compare-value' + (over ? ' over-target' : '')} title={over ? `Cao hơn mục tiêu ${targetLabel(target)}` : undefined}>
              <strong>{fixed(summary.weighted_error_rate * 100, digits)}%</strong>{over && <span className="compare-delta">trên mục tiêu</span>}</span>
          </> : <span className="caption" style={{ gridColumn: 'span 2', textAlign: 'right' }}>chưa có</span>}
        </div>
      })}
    </div>
    <p className="small">Phương án cố định và gán từ đầu toàn bộ là hai cách làm tốt nhất đạt mục tiêu trên tập hiệu chỉnh cal-B, áp cho mọi ảnh trong lô.</p>
  </section>
}

type SortKey = 'order' | 'prelabels' | 'effort' | 'initial' | 'residual' | 'workload'
const COLUMNS: { key: SortKey; label: string; metric?: keyof typeof METRIC; value: (image: BatchImage, order: number) => number }[] = [
  { key: 'prelabels', label: 'Số box', metric: 'boxes', value: image => image.prelabels },
  { key: 'effort', label: 'Effort Score', metric: 'effortScore', value: image => image.effort_score ?? -1 },
  { key: 'initial', label: 'Lỗi ban đầu', metric: 'initialError', value: image => image.unreviewed_weighted_error_rate ?? -1 },
  { key: 'residual', label: 'Lỗi còn lại', metric: 'imageResidualError', value: image => image.predicted_weighted_error_rate },
  { key: 'workload', label: 'Công sức', metric: 'workload', value: image => image.predicted_workload },
]

function ImageList({ view, target }: { view: BatchView; target: Target }) {
  const navigate = useNavigate()
  const [filter, setFilter] = useState<Decision | 'all'>('all')
  const [sort, setSort] = useState<{ key: SortKey; descending: boolean }>({ key: 'order', descending: false })
  const counts = view.plan.decision_counts
  const active = filter !== 'all' && !counts[filter] ? 'all' : filter
  const order = useMemo(() => new Map(view.images.map((image, index) => [image.image_id, index + 1])), [view.images])
  const shown = useMemo(() => {
    const column = COLUMNS.find(item => item.key === sort.key)
    const rows = view.images.filter(image => active === 'all' || image.decision === active)
    if (!column) return rows
    return [...rows].sort((a, b) => (column.value(a, 0) - column.value(b, 0)) * (sort.descending ? -1 : 1))
  }, [view.images, active, sort])
  const link = (image: BatchImage) => `/analysis/${view.batch.batch_id}/image/${encodeURIComponent(image.image_id)}?target=${target}`
  const toggle = (key: SortKey) => setSort(old => old.key === key ? (old.descending ? { key, descending: false } : { key: 'order', descending: false }) : { key, descending: true })
  const items = [{ value: 'all' as const, label: 'Tất cả', count: view.images.length }, ...DECISION_ORDER.filter(decision => counts[decision]).map(decision => ({ value: decision, label: decisionName[decision], count: counts[decision] }))]
  return <section className="section" aria-labelledby="images">
    <div className="section-head"><h2 id="images" className="section-title">Danh sách ảnh</h2><span className="caption">Bấm một ảnh để xem chi tiết. Lỗi từng ảnh chỉ để tham khảo; mục tiêu áp cho cả lô.</span></div>
    <Tabs label="Lọc theo quyết định" items={items} value={active} onChange={value => setFilter(value)} />
    <div className="table-wrap"><table className="table stacking image-list">
      <thead><tr>
        <th aria-sort={sort.key === 'order' ? 'ascending' : undefined}><button type="button" onClick={() => setSort({ key: 'order', descending: false })}>Ảnh</button></th>
        {COLUMNS.map(column => <th key={column.key} aria-sort={sort.key === column.key ? (sort.descending ? 'descending' : 'ascending') : undefined}>
          <button type="button" onClick={() => toggle(column.key)} title={column.metric ? METRIC[column.metric].help : undefined}>{column.label}
            {sort.key === column.key && <span aria-hidden="true">{sort.descending ? '↓' : '↑'}</span>}</button></th>)}
        <th className="left">Quyết định</th>
      </tr></thead>
      <tbody>{shown.map((image, index) => {
        const over = image.predicted_weighted_error_rate > view.plan.target_weighted_error_rate + 1e-9
        return <tr key={image.image_id} className="is-link fade-in" style={{ animationDelay: `${Math.min(index, 10) * 25}ms` }} onClick={() => navigate(link(image), { viewTransition: true })}>
          <td className="lead"><Link to={link(image)} viewTransition className="image-cell" onClick={event => event.stopPropagation()} aria-label={`Ảnh ${order.get(image.image_id)}: ${decisionName[image.decision]}`}>
            <Thumb imageId={image.image_id} width={88} /><span className="image-order">Ảnh {order.get(image.image_id)}</span>
            <span className="mobile-only"><DecisionBadge decision={image.decision} /></span></Link></td>
          <td data-label="Số box">{image.prelabels}</td>
          <td data-label="Effort Score">{image.effort_score == null ? '—' : fixed(image.effort_score, 2)}</td>
          <td data-label="Lỗi ban đầu">{percentText(image.unreviewed_weighted_error_rate, 0)}</td>
          <td data-label="Lỗi còn lại" className={over ? 'over-target' : undefined}>{percentText(image.predicted_weighted_error_rate)}</td>
          <td data-label="Công sức"><strong>{fixed(image.predicted_workload, 0)}</strong> s</td>
          <td data-label="Quyết định" className="left desktop-only"><DecisionBadge decision={image.decision} /></td>
        </tr>
      })}</tbody>
    </table></div>
  </section>
}

/** Plan review: the CVAT tasks that will be created, one per decision group, then a confirmed send. */
function PlanReview({ view, target, onClose }: { view: BatchView; target: Target; onClose: () => void }) {
  const cache = useQueryClient()
  const batchId = view.batch.batch_id
  const status = useQuery({ queryKey: ['cvat-status'], queryFn: api.cvatStatus, staleTime: 60_000, retry: false })
  const connected = status.data?.connected === true
  const plan = useQuery({ queryKey: ['cvat-plan', batchId, target], queryFn: () => api.cvatPlan(batchId, target), enabled: connected })
  const refresh = () => { void cache.invalidateQueries({ queryKey: ['cvat-plan', batchId, target] }); void cache.invalidateQueries({ queryKey: ['cvat-group-tasks'] }) }
  const create = useMutation({ mutationFn: () => api.cvatCreate(batchId, target), onSuccess: refresh })
  const exported = useMutation({ mutationFn: () => api.cvatExport(batchId, target) })
  const tasks = plan.data?.tasks ?? []
  const created = tasks.filter(task => task.status.exists)
  const pending = tasks.length - created.length
  const writable = connected && plan.data?.writes_enabled === true
  const workload = (decision: Decision) => view.images.filter(image => image.decision === decision).reduce((sum, image) => sum + image.predicted_workload, 0)
  const groups = DECISION_ORDER.filter(decision => view.plan.decision_counts[decision])

  return <Sheet title="Duyệt kế hoạch gán nhãn" subtitle={`${view.batch.name}, mục tiêu ${targetLabel(target)}`} onClose={onClose}
    footer={<>
      {created.length > 0 && (!PUBLIC_DEMO || writable) && <button type="button" className="button button-secondary" disabled={exported.isPending} onClick={() => exported.mutate()}>{exported.isPending && <Spinner />}Xuất nhãn cuối</button>}
      <button type="button" className="button button-primary" disabled={!writable || pending === 0 || create.isPending || plan.isPending} onClick={() => create.mutate()}>
        {create.isPending && <Spinner />}{tasks.length && pending === 0 ? 'Đã gửi sang CVAT' : pending ? `Gửi ${pending} task sang CVAT` : 'Gửi sang CVAT'}</button>
    </>}>
    <div className="plan-groups">
      {groups.map(decision => <div key={decision} className="plan-group">
        <Mark color={DECISION_COLOR[decision]} /><strong>{decisionName[decision]}</strong>
        <span className="nowrap">{view.plan.decision_counts[decision]} ảnh, {secondsValue(workload(decision))} s</span>
        <span className="caption">{decision === 'manual_annotation' ? 'Task không kèm nhãn AI; người gán vẽ lại mọi vật.' : decision === 'quick_review' ? 'Task kèm nhãn AI; người gán lướt qua và xác nhận.' : 'Task kèm nhãn AI, các box cần kiểm và vùng nghi thiếu được đánh dấu.'}
          {created.find(task => task.decision === decision) && <> Đã có task #{created.find(task => task.decision === decision)?.status.task_id}.</>}</span>
      </div>)}
    </div>
    <div className="notice"><Icon name="layers" size={16} /><span>Giây là công sức mô phỏng, chưa đo với người gán nhãn thật. Mục tiêu {targetLabel(target)} tính gộp cho cả lô, không cam kết trên từng ảnh.</span></div>
    {status.isPending ? <Skeleton height={20} />
      : !connected ? <Problem title="CVAT chưa kết nối" message={status.data?.error ?? 'Kiểm tra cấu hình CVAT của máy chủ ALCE.'} />
      : plan.error ? <Problem title="Không đọc được trạng thái task CVAT" message={plan.error.message} retry={refresh} />
      : !writable && !plan.isPending ? <p className="caption">{PUBLIC_DEMO ? 'Bản demo công khai: chỉ quản trị viên được tạo task CVAT.' : 'Máy chủ ALCE đang ở chế độ chỉ đọc với CVAT, chưa tạo được task.'}</p> : null}
    {create.error && <Problem title="Không tạo được task CVAT" message={create.error.message} />}
    {exported.error && <Problem title="Không xuất được nhãn" message={exported.error.message} />}
    {exported.data && <p className="caption">Đã xuất {exported.data.tasks.map(task => `${task.boxes} box (${decisionName[task.decision].toLowerCase()})`).join(', ')}.</p>}
    {created.length > 0 && <div className="created-list">
      <span className="caption">Task trong CVAT</span>
      {created.map(task => <a key={task.task_name} href={task.status.url} target="_blank" rel="noreferrer"><Mark color={DECISION_COLOR[task.decision]} />#{task.status.task_id} {decisionName[task.decision]}, {task.images.length} ảnh<Icon name="external" size={14} /></a>)}
      <Link to="/work" className="caption" viewTransition style={{ color: 'var(--accent-text)' }}>Theo dõi tiến độ ở Công việc</Link>
    </div>}
  </Sheet>
}
