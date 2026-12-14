import { useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { useMutation, useQuery } from '@tanstack/react-query'
import { FolderPlus, Images } from 'lucide-react'
import { Badge, Button, Loading, PageHeader, Panel, State } from '../../components/ui'
import { demoApi } from '../../services/demo'
import { percent } from './common'

export default function Batches() {
  const navigate = useNavigate()
  const [name, setName] = useState('')
  const batches = useQuery({ queryKey: ['demo-batches'], queryFn: demoApi.batches })
  const summary = useQuery({ queryKey: ['demo-summary'], queryFn: demoApi.summary })
  const create = useMutation({
    mutationFn: () => demoApi.createBatch(name.trim() || 'Lô ' + new Date().toLocaleString('vi-VN')),
    onSuccess: batch => navigate('/lo/' + batch.id),
  })
  const check = summary.data?.bundle?.locked_policy.accept_checks.base
  return <div className="demo-page">
    <PageHeader title="Lô ảnh" subtitle="Tải ảnh lên để hệ thống chấm rủi ro từng ảnh, xếp hàng ưu tiên kiểm tra, cảnh báo ảnh nghi sót người và ước lượng giờ công của cả lô." />
    <section className="demo-grid">
      <Panel title="Tạo lô mới" subtitle="Một lô là một nhóm ảnh cần gán nhãn, ví dụ ảnh của một ngày quay hoặc một tuyến đường.">
        <form className="demo-form" onSubmit={event => { event.preventDefault(); create.mutate() }}>
          <input aria-label="Tên lô" placeholder="Tên lô (không bắt buộc)" value={name} maxLength={80} onChange={event => setName(event.target.value)} />
          <Button variant="default" type="submit" disabled={create.isPending}><FolderPlus size={16} /> {create.isPending ? 'Đang tạo…' : 'Tạo lô và tải ảnh'}</Button>
          {create.error && <p className="demo-error">{create.error.message}</p>}
        </form>
      </Panel>
      <Panel title="Mô hình đang chạy" subtitle="Policy 3 tuyến đã khóa, dùng cho mọi ảnh tải lên.">
        {summary.isPending ? <Loading /> : summary.error ? <State title="Không đọc được thông tin mô hình" description={summary.error.message} retry={() => summary.refetch()} /> : <dl className="demo-facts">
          <div><dt>Mô hình</dt><dd>{summary.data.bundle?.locked_policy.variant ?? summary.data.model_version}</dd></div>
          <div><dt>Lần chạy YOLO mỗi ảnh</dt><dd>{1 + summary.data.opinion_runs.length} (640 px{summary.data.opinion_runs.includes('second') ? ', 1280 px' : ''}{summary.data.opinion_runs.includes('flip') ? ', ảnh lật' : ''})</dd></div>
          <div><dt>Duyệt nhanh</dt><dd>{check ? (check.accept_kept ? <Badge tone="green">Đang bật</Badge> : <Badge tone="red">Đang tắt</Badge>) : '—'}</dd></div>
          {check?.guarantee === 'batch_escape' && <div><dt>Bảo đảm chất lượng</dt><dd>Tối đa {percent(check.limit)} ảnh của lô còn lỗi nặng lọt qua (cận trên đo được {percent(check.upper_bound, 2)})</dd></div>}
          <div><dt>Cảnh báo sót người</dt><dd>khi xác suất sót người &gt; {percent(summary.data.missed_person_warning_threshold)}</dd></div>
        </dl>}
      </Panel>
    </section>
    <Panel title="Các lô đã tạo" subtitle="Mở một lô để xem hàng đợi kiểm tra và giờ công.">
      {batches.isPending ? <Loading /> : batches.error ? <State title="Không tải được danh sách lô" description={batches.error.message} retry={() => batches.refetch()} />
        : batches.data.length === 0 ? <State title="Chưa có lô nào" description="Tạo một lô rồi kéo thả ảnh vào để bắt đầu." />
        : <div className="table-scroll"><table className="data-table">
          <thead><tr><th>Tên lô</th><th>Số ảnh</th><th>Tạo lúc</th><th>CVAT</th></tr></thead>
          <tbody>{batches.data.map(batch => <tr key={batch.id}>
            <td><Link className="table-image-link" to={'/lo/' + batch.id}><Images size={15} /> {batch.name || batch.id.slice(0, 14)}</Link></td>
            <td>{batch.image_count}</td>
            <td>{batch.created_at ? new Date(batch.created_at).toLocaleString('vi-VN') : '—'}</td>
            <td>{batch.sent_to_cvat ? <Badge tone="blue">Đã gửi</Badge> : <span className="muted">Chưa gửi</span>}</td>
          </tr>)}</tbody>
        </table></div>}
    </Panel>
  </div>
}
