import { Check, ChevronDown, CircleAlert, CircleCheck, Clock, GitBranch, Minus, Plug, Shield, Sparkles, X } from 'lucide-react'
import { useMutation } from '@tanstack/react-query'
import { cvatApi } from '../../services/cvat'
import { useWorkspace } from '../../hooks/workspace'
import type { ImageResult } from '../../types/domain'
import { number, percent, savings } from '../../utils/format'
import { reasonLabel, routeLabel, traceStateLabel, traceStepLabel } from '../../utils/labels'
import { Badge, Button, Panel } from '../ui'

export function Decision({ image }: { image: ImageResult }) {
  const { route, correction, manual, risk } = image.estimate
  const delta = savings(correction, manual)
  return <section className={'panel decision tone-' + route.toLowerCase()}>
    <div className="decision-heading"><span><Shield size={17} /> Quyết định cuối</span><span className="decision-icon">{route === 'ACCEPT' ? <Check size={24} /> : route === 'CORRECTION' ? <CircleAlert size={24} /> : <X size={24} />}</span></div>
    <div className="decision-title" title={route}>{routeLabel[route]}</div><p>{image.explanation}</p>
    <dl><div><dt>Rủi ro lỗi dự đoán</dt><dd>{percent(risk)}</dd></div><div><dt>{delta != null && delta < 0 ? 'Chi phí sửa tăng thêm' : 'Tiết kiệm dự kiến khi sửa'}</dt><dd>{delta == null ? '—' : percent(Math.abs(delta))}</dd></div><div><dt>Mức bất định</dt><dd>{image.uncertainty}</dd></div><div><dt>Trạng thái Jev</dt><dd><Badge tone={image.jev.triggered ? 'purple' : 'neutral'}>{image.jev.triggered ? 'Đã gọi' : 'Bỏ qua'}</Badge></dd></div></dl>
    <div className="reason-codes">{image.reasonCodes.map(reason => <span key={reason} title={reason}>{reasonLabel(reason)}</span>)}</div>
  </section>
}
export function Trace({ image }: { image: ImageResult }) {
  const states = { Completed: CircleCheck, Skipped: Minus, Processing: Clock, Failed: X }
  return <Panel title="Các bước xử lý" subtitle="Tiến trình phân tích ảnh này" aside={<GitBranch size={17} />}>
    <ol className="trace">{image.trace.map(({ step, state, detail }) => {
      const Icon = states[state]
      return <li key={step}><Icon size={16} className={'trace-' + state.toLowerCase()} /><div>{traceStepLabel(step)}{detail && <small>{detail}</small>}</div><span>{traceStateLabel[state]}</span></li>
    })}</ol>
  </Panel>
}
export function JevPanel({ image }: { image: ImageResult }) {
  if (!image.jev.triggered) return null
  const before = image.jev.before, after = image.estimate
  const changed = before && before.route !== after.route
  const relativeToProxy = image.proxy && before?.correction != null && after.correction != null ? {
    left: Math.abs(before.correction - image.proxy.correction),
    right: Math.abs(after.correction - image.proxy.correction),
  } : null
  return <details className="panel jev-panel"><summary><Sparkles size={18} /><span><strong>Đánh giá bổ sung với Jev</strong><small>{changed ? routeLabel[before.route] + ' → ' + routeLabel[after.route] : 'So sánh ước tính ban đầu và kết quả cuối'}</small></span><ChevronDown size={16} /></summary>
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
    <div className="cvat-panel"><p>{route === 'ACCEPT' ? 'Chuyển ảnh sang CVAT và giữ nguyên nhãn AI.' : route === 'CORRECTION' ? 'Chuyển ảnh cùng các khung của nhãn AI để kiểm tra và sửa.' : 'Chuyển ảnh để gán nhãn từ đầu.'}</p>
      {current.status === 'SYNCED' ? <div className="cvat-result"><Badge tone="green">{current.jobState ?? 'Đã đồng bộ'}</Badge><span>Task {current.taskId} · Job {current.jobId ?? 'đang chờ'}</span></div> : <div className="cvat-result"><Badge>Chưa đồng bộ</Badge>{!allowed && <span>{mode === 'demo' ? 'Chọn chế độ kết nối API để gửi sang CVAT.' : 'Chưa có kết nối CVAT.'}</span>}</div>}
      {current.url ? <Button asChild variant="default"><a href={current.url} target="_blank" rel="noreferrer">Mở trong CVAT</a></Button> : <Button variant="default" disabled={!allowed || mutation.isPending || current.status === 'SYNCED'} onClick={() => mutation.mutate()}><Plug size={15} /> {mutation.isPending ? 'Đang gửi…' : 'Gửi sang CVAT'}</Button>}
      {mutation.isError && <p className="field-error" role="alert">{mutation.error.message}</p>}
    </div>
  </Panel>
}
