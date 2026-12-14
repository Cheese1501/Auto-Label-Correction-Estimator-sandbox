// Phân tích: one entry point for one or many images. Every upload becomes a batch; a one-image
// batch opens the image directly, a larger batch opens its overview.
import { useMutation, useQueries, useQuery, useQueryClient } from '@tanstack/react-query'
import { useRef, useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { api } from '../api'
import { useTarget } from '../context'
import { PUBLIC_DEMO, rememberOwnBatch } from '../deployment'
import { decisionName, fixed, secondsValue } from '../format'
import { DECISION_COLOR, DropZone, Icon, Mark, MetricLabel, Problem, Skeleton, Spinner, TargetControl, imageFiles } from '../kit'
import { DecisionMix, Thumb } from '../parts'
import type { Batch, BatchView } from '../types'
import '../styles/analysis.css'

// Demo scope; the server enforces the configured limit (configs/v5/product.yaml) and returns a readable error.
const BATCH_LIMIT = 10
const dateFormat = new Intl.DateTimeFormat('vi-VN', { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' })
const batchName = (files: File[]) => files.length === 1 ? files[0].name.replace(/\.[^.]+$/, '') : `Lô ${files.length} ảnh`

export default function AnalysisStart() {
  const [target, setTarget] = useTarget()
  const navigate = useNavigate()
  const cache = useQueryClient()
  const fileInput = useRef<HTMLInputElement>(null)
  const folderInput = useRef<HTMLInputElement>(null)
  const [tooMany, setTooMany] = useState(0)
  const [pending, setPending] = useState(0)

  const open = (view: BatchView) => {
    rememberOwnBatch(view.batch.batch_id)
    cache.setQueryData(['batch', view.batch.batch_id, target], view)
    void cache.invalidateQueries({ queryKey: ['batches'] })
    const query = `?target=${target}`
    navigate(view.batch.image_ids.length === 1
      ? `/analysis/${view.batch.batch_id}/image/${encodeURIComponent(view.batch.image_ids[0])}${query}`
      : `/analysis/${view.batch.batch_id}${query}`, { viewTransition: true })
  }
  const upload = useMutation({ mutationFn: (files: File[]) => api.uploadBatch(files, batchName(files)), onSuccess: open })
  const sample = useMutation({ mutationFn: () => api.sampleBatch(undefined, 'Lô mẫu BDD100K'), onSuccess: open })
  const busy = upload.isPending || sample.isPending
  const error = upload.error ?? sample.error
  const send = (files: File[]) => {
    setTooMany(0)
    if (!files.length) return
    if (files.length > BATCH_LIMIT) { setTooMany(files.length); return }
    setPending(files.length)
    upload.mutate(files)
  }

  return <main className="page">
    <header className="page-header">
      <div className="heading">
        <h1 className="page-title">Phân tích</h1>
        <p className="muted">Ước lượng lỗi của nhãn AI và lập kế hoạch gán nhãn cho một hoặc nhiều ảnh.</p>
      </div>
    </header>

    <div className="section">
      <DropZone label="Tải ảnh lên để phân tích" onFiles={send} disabled={busy}>
        <div className={'drop-body' + (busy ? ' is-busy' : '')}>
          <span className="drop-icon">{busy ? <Spinner size={22} /> : <Icon name="upload" size={24} />}</span>
          <div className="drop-text">
            <h2 className="section-title">{busy ? `Đang phân tích ${pending || BATCH_LIMIT} ảnh…` : 'Kéo ảnh hoặc thư mục vào đây'}</h2>
            <span className="caption">{busy ? 'Mỗi ảnh mất khoảng 1–3 giây trên máy chủ.' : `JPG hoặc PNG, tối đa ${BATCH_LIMIT} ảnh. Một ảnh sẽ mở thẳng trang chi tiết.`}</span>
          </div>
          <div className="drop-actions">
            <button type="button" className="button button-primary" disabled={busy} onClick={() => fileInput.current?.click()}>Chọn ảnh</button>
            <button type="button" className="button button-secondary" disabled={busy} onClick={() => folderInput.current?.click()}>Chọn thư mục</button>
            {!PUBLIC_DEMO && <button type="button" className="button button-quiet" disabled={busy} onClick={() => { setPending(BATCH_LIMIT); sample.mutate() }}>Dùng {BATCH_LIMIT} ảnh mẫu</button>}
          </div>
        </div>
        <div className="drop-side"><TargetControl value={target} onChange={setTarget} /></div>
        <input ref={fileInput} type="file" accept="image/jpeg,image/png" multiple hidden onChange={event => { send(imageFiles(event.target.files)); event.target.value = '' }} />
        <input ref={folderInput} type="file" hidden multiple onChange={event => { send(imageFiles(event.target.files)); event.target.value = '' }} {...{ webkitdirectory: '' }} />
      </DropZone>
      {tooMany > 0 && <Problem title={`Đã chọn ${tooMany} ảnh`} message={`Mỗi lô tối đa ${BATCH_LIMIT} ảnh. Hãy chọn ít ảnh hơn.`} />}
      {error && <Problem title="Không phân tích được ảnh" message={error.message} />}
    </div>

    <RecentBatches target={target} />
    {!PUBLIC_DEMO && <SampleImages target={target} />}
  </main>
}

function RecentBatches({ target }: { target: string }) {
  const navigate = useNavigate()
  const batches = useQuery({ queryKey: ['batches'], queryFn: api.batches })
  const recent: Batch[] = [...(batches.data?.items ?? [])].sort((a, b) => b.created_at - a.created_at)
  const plans = useQueries({ queries: recent.map(batch => ({ queryKey: ['batch', batch.batch_id, target], queryFn: () => api.batch(batch.batch_id, target) })) })
  const link = (batch: Batch) => batch.image_ids.length === 1
    ? `/analysis/${batch.batch_id}/image/${encodeURIComponent(batch.image_ids[0])}?target=${target}` : `/analysis/${batch.batch_id}?target=${target}`
  return <section className="section" aria-labelledby="recent">
    <div className="section-head"><h2 id="recent" className="section-title">Lô gần đây</h2>
      {recent.length > 0 && <span className="caption">{recent.length} lô{PUBLIC_DEMO ? ' tạo trên trình duyệt này' : ''}</span>}</div>
    {batches.isPending ? <Skeleton height={180} />
      : batches.error ? <Problem title="Không tải được danh sách lô" message={batches.error.message} retry={() => void batches.refetch()} />
      : recent.length === 0 ? <p className="caption">Chưa có lô nào. Kéo ảnh vào ô phía trên để bắt đầu.</p>
      : <div className="table-wrap"><table className="table stacking recent-table">
        <thead><tr><th>Lô</th><th>Ảnh</th><th className="left">Quyết định</th><th>Công sức</th><th>Lỗi ban đầu → còn lại</th><th>Tạo lúc</th></tr></thead>
        <tbody>{recent.map((batch, index) => {
          const plan = plans[index]?.data?.plan, to = link(batch)
          return <tr key={batch.batch_id} className="is-link fade-in" style={{ animationDelay: `${Math.min(index, 8) * 30}ms` }} onClick={() => navigate(to, { viewTransition: true })}>
            <td className="lead"><Link to={to} viewTransition className="batch-cell" onClick={event => event.stopPropagation()}>
              <Thumb imageId={batch.image_ids[0]} width={72} /><span className="batch-name" title={batch.name}>{batch.name}</span></Link></td>
            <td data-label="Ảnh">{batch.image_ids.length}</td>
            <td data-label="Quyết định" className="left">{plan ? <DecisionMix counts={plan.decision_counts} legend={false} /> : plans[index]?.error ? '—' : <Skeleton height={10} width={120} />}
              {plan && <span className="small mix-inline">{Object.entries(plan.decision_counts).map(([key, value]) => `${value} ${decisionName[key as keyof typeof decisionName].toLowerCase()}`).join(', ')}</span>}</td>
            <td data-label="Công sức">{plan ? <><strong>{secondsValue(plan.proposed?.total_workload)}</strong> s</> : '—'}</td>
            <td data-label="Lỗi ban đầu → còn lại">{plan ? <span><span className="muted">{fixed(plan.unreviewed_weighted_error_rate * 100)}%</span> → <strong>{fixed((plan.proposed?.weighted_error_rate ?? NaN) * 100)}%</strong></span> : '—'}</td>
            <td data-label="Tạo lúc" className="muted">{dateFormat.format(new Date(batch.created_at * 1000))}</td>
          </tr>
        })}</tbody>
      </table></div>}
    {recent.length > 0 && <p className="small">Công sức là giây mô phỏng ở mục tiêu đang chọn; tỉ lệ lỗi tính gộp cho cả lô.</p>}
  </section>
}

function SampleImages({ target }: { target: string }) {
  const cases = useQuery({ queryKey: ['cases', false], queryFn: () => api.cases(false) })
  const items = cases.data?.representative ?? []
  if (cases.isPending) return <Skeleton height={140} />
  if (cases.error || !items.length) return null
  return <section className="section" aria-labelledby="samples">
    <div className="section-head"><h2 id="samples" className="section-title">Ảnh mẫu BDD100K</h2><MetricLabel metric="decision" text="Ảnh đại diện cho từng quyết định" className="caption" /></div>
    <div className="sample-grid">
      {items.map(item => <Link key={item.image_id} to={`/analysis/image/${encodeURIComponent(item.image_id)}?target=${target}`} viewTransition className="sample">
        <Thumb imageId={item.image_id} width="100%" />
        <span className="decision"><Mark color={DECISION_COLOR[item.decision]} />{decisionName[item.decision]}<span className="faint">{fixed(item.predicted_workload, 0)} s</span></span>
      </Link>)}
    </div>
  </section>
}
