import { useRef, useState, type DragEvent } from 'react'
import { Link, useParams } from 'react-router-dom'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { ArrowLeft, ExternalLink, Send, Upload } from 'lucide-react'
import { Badge, Button, Info, Loading, PageHeader, Panel, State } from '../../components/ui'
import { demoApi, type Batch, type DemoRoute } from '../../services/demo'
import { RouteBadge, WarningBadge, effortLevel, hours, percent, routeName, routeTone, seconds } from './common'

const routeOrder: DemoRoute[] = ['ACCEPT', 'CORRECTION', 'MANUAL']
type Progress = { done: number; total: number; failed: string[] }

export default function BatchPage() {
  const { batchId = '' } = useParams()
  const cache = useQueryClient()
  const input = useRef<HTMLInputElement>(null)
  const [progress, setProgress] = useState<Progress>()
  const [dragging, setDragging] = useState(false)
  const [warningsOnly, setWarningsOnly] = useState(false)
  const batch = useQuery({ queryKey: ['demo-batch', batchId], queryFn: () => demoApi.batch(batchId) })
  const summary = useQuery({ queryKey: ['demo-summary'], queryFn: demoApi.summary })
  const cvat = useMutation({
    mutationFn: () => demoApi.sendToCvat(batchId),
    onSuccess: () => cache.invalidateQueries({ queryKey: ['demo-batch', batchId] }),
  })

  async function uploadFiles(list: FileList | File[]) {
    const files = [...list].filter(file => /image\/(jpeg|png)/.test(file.type))
    if (!files.length) return
    const state: Progress = { done: 0, total: files.length, failed: [] }
    setProgress({ ...state })
    for (const file of files) {  // one at a time: the server runs YOLO three times per image
      try {
        await demoApi.upload(batchId, file)
      } catch (error) {
        state.failed.push(`${file.name}: ${error instanceof Error ? error.message : 'lỗi'}`)
      }
      state.done += 1
      setProgress({ ...state })
      if (state.done % 3 === 0 || state.done === state.total) await cache.invalidateQueries({ queryKey: ['demo-batch', batchId] })
    }
    cache.invalidateQueries({ queryKey: ['demo-batches'] })
  }
  function drop(event: DragEvent) {
    event.preventDefault()
    setDragging(false)
    uploadFiles(event.dataTransfer.files)
  }

  if (batch.isPending) return <Loading />
  if (batch.error) return <State title="Không mở được lô ảnh" description={batch.error.message} retry={() => batch.refetch()} />
  const data = batch.data
  const uploading = progress != null && progress.done < progress.total
  const locked = data.cvat != null
  const cvatReady = summary.data?.cvat === 'Configured'
  const rows = warningsOnly ? data.queue.filter(row => row.missed_person_warning) : data.queue
  return <div className="demo-page">
    <Link to="/" className="demo-back"><ArrowLeft size={15} /> Tất cả lô</Link>
    <PageHeader title={data.name || 'Lô ảnh'} subtitle="Hàng đợi xếp ảnh nghi sót người lên trước, rồi theo xác suất có lỗi nặng: người kiểm tra làm từ trên xuống." />
    {!locked && <section className={'panel demo-drop' + (dragging ? ' dragging' : '')} onDragOver={event => { event.preventDefault(); setDragging(true) }} onDragLeave={() => setDragging(false)} onDrop={drop}>
      <Upload size={22} />
      <div>
        <strong>Kéo thả ảnh JPEG/PNG vào đây</strong>
        <p className="muted">Ảnh camera hành trình là phù hợp nhất (mô hình học trên BDD100K). Mỗi ảnh mất vài giây vì YOLO chạy 3 lần.</p>
        {progress && <p className="demo-progress">{uploading ? `Đang phân tích ${progress.done + 1}/${progress.total}…` : `Đã xong ${progress.total} ảnh.`}{progress.failed.length > 0 && ` ${progress.failed.length} ảnh lỗi.`}</p>}
        {progress?.failed.map(line => <p key={line} className="demo-error">{line}</p>)}
      </div>
      <input ref={input} type="file" accept="image/jpeg,image/png" multiple hidden onChange={event => { if (event.target.files) uploadFiles(event.target.files); event.target.value = '' }} />
      <Button variant="default" disabled={uploading} onClick={() => input.current?.click()}>Chọn ảnh</Button>
    </section>}
    {data.queue.length === 0 ? <Panel title="Hàng đợi kiểm tra"><State title="Lô chưa có ảnh" description="Tải ảnh lên để xem hàng đợi và giờ công." /></Panel> : <>
      <Workload batch={data} />
      <Panel title="Hàng đợi kiểm tra" subtitle={`${data.queue.length} ảnh · ${data.warnings} ảnh nghi sót người`}
        aside={<label className="check-label"><input type="checkbox" checked={warningsOnly} onChange={event => setWarningsOnly(event.target.checked)} /> Chỉ ảnh nghi sót người</label>}>
        <div className="table-scroll"><table className="data-table demo-queue">
          <thead><tr>
            <th>#</th><th>Ảnh</th><th>Tuyến</th><th>Cảnh báo</th>
            <th>Lỗi nặng <Info text="Xác suất pre-label có lỗi nặng (vật lớn bị sót/sai, hoặc sót người)." /></th>
            <th>Sót người</th><th>Công sửa</th><th>Khung AI</th><th>Nghi sót</th><th>Giây dự đoán</th>
          </tr></thead>
          <tbody>{rows.map(row => <tr key={row.image_id}>
            <td>{row.rank}</td>
            <td><Link className="table-image-link" to={`/lo/${batchId}/anh/${encodeURIComponent(row.image_id)}`}>
              <img className="demo-thumb" src={demoApi.fileUrl(batchId, row.image_id)} alt="" loading="lazy" />{row.source_name ?? row.image_id}</Link></td>
            <td><RouteBadge route={row.route} /></td>
            <td>{row.missed_person_warning ? <WarningBadge /> : <span className="muted">—</span>}</td>
            <td>{percent(row.p_bad)}</td>
            <td>{percent(row.p_critical_miss)}</td>
            <td>{effortLevel(row.effort_index)}</td>
            <td>{row.n_predictions}</td>
            <td>{row.candidate_count}</td>
            <td>{seconds(row.predicted_route_seconds)}</td>
          </tr>)}</tbody>
        </table></div>
      </Panel>
      {data.failed.length > 0 && <Panel title="Ảnh không phân tích được">{data.failed.map(row => <p key={row.image_id} className="demo-error">{row.image_id}: {row.error}</p>)}</Panel>}
      <Panel title="Gửi sang CVAT" subtitle="Mỗi tuyến thành một task: duyệt nhanh, sửa nhãn (kèm khung AI), vẽ lại (ảnh trống). Không gửi nhãn chuẩn.">
        <div className="demo-cvat">
          {locked ? <>
            <Badge tone="blue">Đã gửi {data.cvat!.images.length} ảnh</Badge>
            {data.cvat!.tasks.map(task => <a key={task.id} className="button button-outline button-sm" href={`${data.cvat!.url}/tasks/${task.id}`} target="_blank" rel="noreferrer"><ExternalLink size={14} /> {routeName[task.route as DemoRoute] ?? task.route} · task {task.id}</a>)}
          </> : <>
            <Button variant="default" disabled={!cvatReady || cvat.isPending || uploading} onClick={() => cvat.mutate()}><Send size={15} /> {cvat.isPending ? 'Đang gửi…' : 'Gửi lô sang CVAT'}</Button>
            {!cvatReady && <span className="muted">Máy chủ chưa cấu hình CVAT (chạy với <code>--demo-cvat</code> và thông tin đăng nhập CVAT).</span>}
            {cvat.error && <span className="demo-error">{cvat.error.message}</span>}
          </>}
        </div>
      </Panel>
    </>}
  </div>
}

function Workload({ batch }: { batch: Batch }) {
  const workload = batch.workload!
  const total = Math.max(1, batch.queue.length)
  const saving = workload.always_correct_seconds > 0 && workload.predicted_seconds != null
    ? 1 - workload.predicted_seconds / workload.always_correct_seconds : null
  return <section className="demo-grid">
    <section className="panel kpi-grid demo-kpis" aria-label="Giờ công của lô">
      <div className="kpi kpi-key"><p>Giờ công dự đoán</p><div className="kpi-value">{hours(workload.predicted_seconds)}</div>
        <div className="kpi-context">{workload.residuals_available && workload.lower != null ? `khoảng ${percent(workload.confidence)}: ${hours(workload.lower)} – ${hours(workload.upper)}` : 'chưa có khoảng (thiếu dữ liệu hiệu chỉnh)'}</div></div>
      <div className="kpi"><p>Nếu luôn sửa nhãn</p><div className="kpi-value">{hours(workload.always_correct_seconds)}</div>
        <div className="kpi-context">tiết kiệm {percent(saving, 1)} nhờ phân tuyến</div></div>
      <div className="kpi"><p>Ảnh nghi sót người</p><div className="kpi-value">{batch.warnings}<small> / {batch.queue.length}</small></div>
        <div className="kpi-context">kiểm tra trước</div></div>
      <div className="kpi"><p>Trung bình mỗi ảnh</p><div className="kpi-value">{seconds((workload.predicted_seconds ?? 0) / total)}</div>
        <div className="kpi-context">giây mô phỏng, không phải giờ đo</div></div>
    </section>
    <Panel title="Phân tuyến" subtitle="Số ảnh và giờ công dự đoán theo từng tuyến.">
      <div className="demo-routes">{routeOrder.map(route => {
        const part = batch.by_route[route]
        return <div key={route} className="demo-route-row">
          <span className={'badge tone-' + routeTone[route]}>{routeName[route]}</span>
          <div className="bar-track"><i style={{ width: percent(part.images / total), background: `var(--${routeTone[route]})` }} /></div>
          <span>{part.images} ảnh · {hours(part.predicted_seconds)}</span>
        </div>
      })}</div>
    </Panel>
  </section>
}
