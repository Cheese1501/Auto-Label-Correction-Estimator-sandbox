import { useEffect, useState } from 'react'
import { Link, useParams } from 'react-router-dom'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { ArrowLeft, ExternalLink, Play, Square, Timer } from 'lucide-react'
import { Badge, Button, Info, Loading, Panel, State } from '../../components/ui'
import { demoApi, type DemoAnswer, type DemoRoute, type TimingRow } from '../../services/demo'
import { BoxedImage, RouteBadge, WarningBadge, effortLevel, number, percent, reasonText, routeAction, routeName, seconds, sourceName } from './common'

const taskOf: Record<DemoRoute, TimingRow['task']> = { ACCEPT: 'quick_review', CORRECTION: 'correction', MANUAL: 'manual' }
const taskName: Record<TimingRow['task'], string> = { quick_review: 'Duyệt nhanh', correction: 'Sửa nhãn', manual: 'Vẽ lại từ đầu' }

export default function ImagePage() {
  const { batchId = '', imageId = '' } = useParams()
  const image = useQuery({ queryKey: ['demo-image', batchId, imageId], queryFn: () => demoApi.image(batchId, imageId) })
  const batch = useQuery({ queryKey: ['demo-batch', batchId], queryFn: () => demoApi.batch(batchId) })
  if (image.isPending) return <Loading />
  if (image.error) return <State title="Không mở được ảnh" description={image.error.message} retry={() => image.refetch()} />
  const answer = image.data.answer
  const queue = batch.data?.queue ?? []
  const position = queue.findIndex(row => row.image_id === imageId)
  const next = position >= 0 ? queue[position + 1] : undefined
  const mapping = batch.data?.cvat?.images.find(row => row.image_id === imageId)
  return <>
    <div className="demo-nav">
      <Link to={'/lo/' + batchId} className="demo-back"><ArrowLeft size={15} /> Hàng đợi của lô</Link>
      {position >= 0 && <span className="muted">Thứ tự kiểm tra {position + 1}/{queue.length}</span>}
      {next && <Link className="button button-outline button-sm" to={`/lo/${batchId}/anh/${encodeURIComponent(next.image_id)}`}>Ảnh tiếp theo</Link>}
    </div>
    <h1 className="demo-title">{image.data.source_name ?? imageId}</h1>
    {!answer ? <State title="Ảnh chưa được phân tích" description={image.data.error ?? undefined} /> : <section className="demo-analysis">
      <Panel title="Ảnh và khung AI" subtitle="Khung liền: pre-label của YOLO. Khung nét đứt: chỗ có thể bị sót (không khung AI nào trùng).">
        <BoxedImage url={demoApi.fileUrl(batchId, imageId)} width={image.data.width} height={image.data.height}
          prelabels={answer.prelabels} candidates={answer.candidate_boxes ?? []} />
      </Panel>
      <div className="demo-side">
        <Decision answer={answer} />
        {mapping && batch.data?.cvat && <Panel title="CVAT"><a className="button button-outline" href={`${batch.data.cvat.url}/tasks/${mapping.task_id}/jobs/${mapping.job_id}`} target="_blank" rel="noreferrer"><ExternalLink size={15} /> Mở job {mapping.job_id} trên CVAT</a></Panel>}
        <TimingPanel batchId={batchId} imageId={imageId} answer={answer} />
        <Details answer={answer} />
      </div>
    </section>}
  </>
}

function Decision({ answer }: { answer: DemoAnswer }) {
  return <Panel title="Đề xuất" aside={<RouteBadge route={answer.route} />}>
    <div className="demo-decision">
      <p className="demo-action">{routeAction[answer.route]}</p>
      <p className="muted">{reasonText[answer.reason] ?? answer.reason}</p>
      {answer.missed_person_warning && <div className="demo-warning"><WarningBadge /> Xác suất sót người đi bộ / người lái xe là {percent(answer.p_critical_miss)}. Kiểm tra kỹ khu vực có người, kể cả các khung nét đứt.</div>}
      <dl className="demo-facts">
        <div><dt>Lỗi nặng <Info text="Xác suất pre-label có lỗi nặng: vật lớn bị sót hoặc sai, hoặc sót người." /></dt><dd>{percent(answer.p_bad)}</dd></div>
        <div><dt>Sót người</dt><dd>{percent(answer.p_critical_miss)}</dd></div>
        <div><dt>Mức công sửa</dt><dd>{effortLevel(answer.effort_index)} ({number(answer.effort_index, 2)})</dd></div>
        <div><dt>Khung AI</dt><dd>{answer.n_predictions}</dd></div>
      </dl>
      <div className="demo-costs">
        {(['ACCEPT', 'CORRECTION', 'MANUAL'] as const).map(route => {
          const value = route === 'ACCEPT' ? answer.proxy_accept_seconds : route === 'CORRECTION' ? answer.proxy_correction_seconds : answer.proxy_manual_seconds
          return <div key={route} className={route === answer.route ? 'chosen' : ''}><span>{routeName[route]}</span><strong>{seconds(value)}</strong></div>
        })}
      </div>
      <p className="metric-note">Giây mô phỏng. Duyệt nhanh chỉ tính thời gian liếc ảnh; nếu ảnh có lỗi, phần sửa được cộng vào giờ công của lô.</p>
    </div>
  </Panel>
}

function Details({ answer }: { answer: DemoAnswer }) {
  const candidates = answer.candidate_boxes ?? []
  const bySource = Object.entries(sourceName).map(([source, name]) => [name, candidates.filter(box => box.source === source).length] as const)
  return <Panel title="Chi tiết kỹ thuật">
    <dl className="demo-facts">
      <div><dt>Số thao tác dự đoán</dt><dd>thêm {number(answer.expected_errors.add)} · xóa {number(answer.expected_errors.delete)} · chỉnh khung {number(answer.expected_errors.resize)} · đổi lớp {number(answer.expected_errors.relabel)}</dd></div>
      <div><dt>Khung nghi sót</dt><dd>{bySource.map(([name, count]) => `${name}: ${count}`).join(' · ')}</dd></div>
      <div><dt>Điểm khác thường (OOD)</dt><dd>{number(answer.ood_score, 2)}</dd></div>
      <div><dt>Thời gian xử lý</dt><dd>{Object.entries(answer.timings_ms).map(([key, value]) => `${key.replace('_ms', '')} ${value.toFixed(0)} ms`).join(' · ')}</dd></div>
      <div><dt>Mô hình</dt><dd>{answer.model_version}</dd></div>
    </dl>
  </Panel>
}

function TimingPanel({ batchId, imageId, answer }: { batchId: string; imageId: string; answer: DemoAnswer }) {
  const cache = useQueryClient()
  const [annotator, setAnnotator] = useState(() => localStorage.getItem('alce-annotator') ?? '')
  const [task, setTask] = useState<TimingRow['task']>(taskOf[answer.route])
  const [started, setStarted] = useState<number>()
  const [elapsed, setElapsed] = useState(0)
  const [result, setResult] = useState<TimingRow>()
  useEffect(() => {
    if (started == null) return
    const timer = setInterval(() => setElapsed((Date.now() - started) / 1000), 250)
    return () => clearInterval(timer)
  }, [started])
  useEffect(() => { setStarted(undefined); setElapsed(0); setResult(undefined); setTask(taskOf[answer.route]) }, [imageId, answer.route])
  const record = useMutation({
    mutationFn: (flagged?: boolean) => demoApi.recordTiming({ batch_id: batchId, image_id: imageId, annotator: annotator.trim(), task, seconds: elapsed, flagged }),
    onSuccess: row => { setResult(row); setStarted(undefined); cache.invalidateQueries({ queryKey: ['demo-timing'] }) },
  })
  const running = started != null
  const ready = annotator.trim().length > 0
  return <Panel title="Bấm giờ (pilot)" subtitle="Đo thời gian thật của người làm để so với giây dự đoán. Kết quả ghi vào nhật ký pilot." aside={<Timer size={18} />}>
    <div className="demo-timing">
      <label>Người làm<input value={annotator} maxLength={40} placeholder="vd. annotator_1" onChange={event => { setAnnotator(event.target.value); localStorage.setItem('alce-annotator', event.target.value) }} disabled={running} /></label>
      <label>Việc<select value={task} onChange={event => setTask(event.target.value as TimingRow['task'])} disabled={running}>
        {(Object.keys(taskName) as TimingRow['task'][]).map(key => <option key={key} value={key}>{taskName[key]}</option>)}
      </select></label>
      <div className="demo-clock">{elapsed.toFixed(1)} s</div>
      {!running ? <Button variant="default" disabled={!ready} onClick={() => { setResult(undefined); setElapsed(0); setStarted(Date.now()) }}><Play size={15} /> Bắt đầu</Button>
        : task === 'quick_review' ? <div className="demo-buttons">
          <Button variant="default" disabled={record.isPending} onClick={() => record.mutate(false)}><Square size={14} /> Đạt</Button>
          <Button disabled={record.isPending} onClick={() => record.mutate(true)}><Square size={14} /> Chuyển sang sửa</Button>
        </div>
        : <Button variant="default" disabled={record.isPending} onClick={() => record.mutate(undefined)}><Square size={14} /> Xong</Button>}
      {!ready && <p className="muted">Nhập tên người làm để bắt đầu.</p>}
      {record.error && <p className="demo-error">{record.error.message}</p>}
      {result && <p><Badge tone="green">Đã ghi</Badge> {taskName[result.task]}: đo {seconds(result.seconds)}, dự đoán {seconds(result.predicted_seconds)}.</p>}
    </div>
  </Panel>
}
