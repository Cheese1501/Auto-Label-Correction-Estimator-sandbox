import { useQuery } from '@tanstack/react-query'
import { Download } from 'lucide-react'
import { Loading, PageHeader, Panel, State } from '../../components/ui'
import { demoApi } from '../../services/demo'
import { percent, routeName, seconds } from './common'

const taskName: Record<string, string> = { quick_review: 'Duyệt nhanh', correction: 'Sửa nhãn', manual: 'Vẽ lại từ đầu' }

export default function Pilot() {
  const timing = useQuery({ queryKey: ['demo-timing'], queryFn: demoApi.timing, refetchInterval: 20_000 })
  return <div className="demo-page">
    <PageHeader title="Pilot đo giờ" subtitle="Đo thời gian thật của người gán nhãn để thay các giả định trong mô phỏng (giây duyệt nhanh, tỉ lệ bắt lỗi, giây mỗi thao tác)." />
    <Panel title="Cách làm" subtitle="Theo docs/PILOT_PROTOCOL.md.">
      <ol className="demo-steps">
        <li>Chọn ảnh pilot bằng <code>alce pilot-plan --split calibration</code> (ảnh BDD có nhãn chuẩn, không dùng final_test). Giữ nguyên tên tệp ảnh.</li>
        <li>Tạo một lô, tải các ảnh đó lên. Nếu máy chủ có CVAT, gửi lô sang CVAT.</li>
        <li>Mở từng ảnh, nhập tên người làm, chọn đúng việc được giao, bấm <strong>Bắt đầu</strong> khi mở ảnh và <strong>Xong</strong> (hoặc <strong>Đạt / Chuyển sang sửa</strong>) khi làm xong.</li>
        <li>Tải nhật ký (nút <strong>Tải nhật ký CSV</strong> bên dưới) về máy có nhãn chuẩn, chạy <code>alce fit-pilot-seconds</code> để tính lại số giây. Chỉ đưa vào <code>cost_profiles.yaml</code> khi trưởng nhóm duyệt.</li>
      </ol>
    </Panel>
    {timing.isPending ? <Loading /> : timing.error ? <State title="Không đọc được nhật ký" description={timing.error.message} retry={() => timing.refetch()} /> : <>
      <Panel title="Tổng hợp" subtitle="Giây đo so với giây dự đoán (mô phỏng) trên cùng các ảnh."
        aside={timing.data.summary.length > 0 && <a className="button button-outline button-sm" href={demoApi.timingCsvUrl()} download><Download size={14} /> Tải nhật ký CSV</a>}>
        {timing.data.summary.length === 0 ? <State title="Chưa có lượt bấm giờ nào" description="Mở một ảnh trong lô và dùng ô Bấm giờ." /> : <div className="table-scroll"><table className="data-table">
          <thead><tr><th>Việc</th><th>Số lượt</th><th>Đo trung bình</th><th>Dự đoán trung bình</th><th>Tỉ lệ chuyển sang sửa</th></tr></thead>
          <tbody>{timing.data.summary.map(row => <tr key={row.task}>
            <td>{taskName[row.task] ?? row.task}</td><td>{row.count}</td>
            <td>{seconds(row.measured_mean_seconds)}</td><td>{seconds(row.predicted_mean_seconds)}</td>
            <td>{row.flagged_share == null ? '—' : percent(row.flagged_share)}</td>
          </tr>)}</tbody>
        </table></div>}
      </Panel>
      {timing.data.rows.length > 0 && <Panel title="Lượt gần nhất">
        <div className="table-scroll"><table className="data-table">
          <thead><tr><th>Lúc</th><th>Người làm</th><th>Ảnh</th><th>Tuyến đề xuất</th><th>Việc</th><th>Đo</th><th>Dự đoán</th></tr></thead>
          <tbody>{[...timing.data.rows].reverse().map(row => <tr key={row.recorded_at + row.image_id + row.task}>
            <td>{new Date(row.recorded_at).toLocaleString('vi-VN')}</td><td>{row.annotator}</td><td>{row.source_name ?? row.image_id}</td>
            <td>{routeName[row.route] ?? row.route}</td><td>{taskName[row.task]}{row.task === 'quick_review' && row.flagged !== '' && row.flagged != null ? (Number(row.flagged) ? ' → sửa' : ' → đạt') : ''}</td>
            <td>{seconds(row.seconds)}</td><td>{seconds(row.predicted_seconds)}</td>
          </tr>)}</tbody>
        </table></div>
      </Panel>}
    </>}
  </div>
}
