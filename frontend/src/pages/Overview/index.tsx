import { useQuery } from '@tanstack/react-query'
import { Link } from 'react-router-dom'
import { Button, Info, Loading, PageHeader, Panel, State } from '../../components/ui'
import { CostBars, Distribution } from '../../components/charts/Charts'
import { chartRow, evaluation, profileLabels } from '../../services/evaluation'
import { number, percent } from '../../utils/format'

export default function Overview() {
  const query = useQuery({ queryKey: ['live', 'v3-report'], queryFn: evaluation })
  const report = query.data
  const active = report?.methods.proposed
  const cards = active ? [
    { title: 'Ảnh đã đánh giá', value: number(active.count), context: 'BDD100K · tập kiểm thử' },
    { title: 'Tiết kiệm so với gán từ đầu', value: percent(active.savings_vs_manual), context: 'Tính trên tổng chi phí mô phỏng' },
    { title: 'Tiết kiệm thêm', value: percent(active.additional_savings, 2), context: 'So với luôn dùng AI hỗ trợ' },
    { title: 'Sai số chi phí AI hỗ trợ', value: number(active.estimation?.assisted?.mae, 1), context: 'MAE · giây mô phỏng mỗi ảnh' },
  ] : []
  return <>
    <PageHeader title="Tổng quan" subtitle="Kết quả đánh giá phân luồng và chi phí gán nhãn." action={<Button asChild variant="default"><Link to="/analysis">Phân tích ảnh</Link></Button>} />
    {query.isPending ? <Loading /> : query.isError ? <State title="Chưa tải được dữ liệu đánh giá" description={query.error.message} retry={() => query.refetch()} /> : !report || !active ? <State title="Chưa có chỉ số đánh giá" /> : <>
      <p className="source-line"><strong>ALCE V3</strong> · {report.model_version} · Cấu hình {profileLabels[report.cost_profile] ?? report.cost_profile}</p>
      <section className="panel kpi-grid" aria-label="Chỉ số chính">{cards.map(card => <div key={card.title} className="kpi">
        <p>{card.title}</p><div className="kpi-value">{card.value}</div><div className="kpi-context">{card.context}</div>
      </div>)}</section>
      <div className="dashboard-grid">
        <Panel title="So sánh chi phí gán nhãn" subtitle="Giây mô phỏng trung bình mỗi ảnh" aside={<Info text="Mốc tối ưu chọn cách rẻ hơn cho từng ảnh dựa trên nhãn chuẩn." />}>
          <CostBars rows={['always_manual', 'always_assisted', 'proposed', 'oracle'].map(method => chartRow(method, report.methods[method]))} active="proposed" />
        </Panel>
        <Panel title="Phân bố quyết định" subtitle="ALCE và mốc tối ưu theo nhãn chuẩn">
          <strong className="distribution-caption">ALCE</strong><Distribution row={chartRow('proposed', active)} />
          <strong className="distribution-caption">Theo nhãn chuẩn</strong><Distribution row={chartRow('oracle', report.methods.oracle)} />
        </Panel>
      </div>
    </>}
  </>
}
