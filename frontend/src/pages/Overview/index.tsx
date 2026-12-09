import { useQuery } from '@tanstack/react-query'
import { ArrowDownRight, ArrowRight, ArrowUpRight, ChartNoAxesCombined, Clock3, FlaskConical, Focus, Gauge, Images, Layers3, ShieldAlert, Waypoints } from 'lucide-react'
import { Link, useNavigate } from 'react-router-dom'
import { useDataApi, useWorkspace } from '../../hooks/workspace'
import { Badge, Button, Info, Loading, PageHeader, Panel, State } from '../../components/ui'
import { CostBars, Distribution, QualityScatter } from '../../components/charts/Charts'
import { number, percent } from '../../utils/format'
import { levelLabel } from '../../utils/labels'

export default function Overview() {
  const { mode } = useWorkspace()
  const api = useDataApi()
  const navigate = useNavigate()
  const query = useQuery({ queryKey: [mode, 'summary'], queryFn: api.summary })
  const summary = query.data
  const active = summary?.methods.find(row => row.method === summary.active)
  const baseline = summary?.methods.find(row => row.method === summary.baseline)
  const maeBase = summary?.methods.find(row => row.method === 'lgbm' || row.method === 'B5_operation')
  const cards = active ? [
    { title: 'Ảnh đã phân tích', value: number(active.count), context: 'Ảnh đánh giá từ BDD100K', icon: Images, tooltip: 'Số ảnh đã được phân tích trong tập đánh giá.' },
    { title: 'Tiết kiệm mô phỏng', value: percent(active.saved), context: baseline ? 'Mốc độ tin cậy ' + percent(baseline.saved) : 'So với gán nhãn thủ công', delta: baseline ? (active.saved - baseline.saved) * 100 : null, deltaUnit: ' điểm %', icon: Clock3, tooltip: 'Tỷ lệ giảm thời gian gán nhãn mô phỏng so với gán thủ công toàn bộ, đã tính công sửa nhãn chấp nhận nhầm.', key: true },
    { title: 'MAE thời gian sửa nhãn', value: number(active.costMae, 1), unit: 'giây', context: maeBase?.costMae != null ? 'Mốc LightGBM ' + number(maeBase.costMae, 1) + ' s' : 'So với chi phí mô phỏng từ GT', delta: active.costMae != null && maeBase?.costMae != null ? active.costMae - maeBase.costMae : null, deltaUnit: ' s', invert: true, icon: Gauge, tooltip: 'Sai số tuyệt đối trung bình so với chi phí sửa nhãn mô phỏng từ nhãn chuẩn (GT).', key: true },
    { title: 'Độ chính xác phân luồng', value: percent(active.accuracy), context: baseline?.accuracy != null ? 'Mốc độ tin cậy ' + percent(baseline.accuracy) : 'So với mốc GT Oracle', delta: baseline?.accuracy != null && active.accuracy != null ? (active.accuracy - baseline.accuracy) * 100 : null, deltaUnit: ' điểm %', icon: Waypoints, tooltip: 'Tỷ lệ quyết định phân luồng trùng với mốc tối ưu dựa trên nhãn chuẩn (GT Oracle).' },
    { title: 'Tỷ lệ chấp nhận nhầm', value: percent(active.risk), context: baseline?.risk != null ? 'Mốc độ tin cậy ' + percent(baseline.risk) : 'Trong số ảnh được chấp nhận', delta: baseline?.risk != null && active.risk != null ? (active.risk - baseline.risk) * 100 : null, deltaUnit: ' điểm %', invert: true, icon: ShieldAlert, tooltip: 'Tỷ lệ ảnh được giữ nguyên nhưng còn lỗi khi đối chiếu nhãn chuẩn. Chỉ số bỏ trống nếu chưa có ảnh nào được chấp nhận.' },
    { title: 'Tỷ lệ gọi Jev', value: percent(active.jev), context: baseline?.jev != null ? 'Mốc độ tin cậy ' + percent(baseline.jev) : 'Ảnh cần Jev đánh giá thêm', delta: baseline?.jev != null && active.jev != null ? (active.jev - baseline.jev) * 100 : null, deltaUnit: ' điểm %', neutral: true, icon: Layers3, tooltip: 'Tỷ lệ ảnh trong tập đánh giá được gửi cho Jev.' },
  ] : []
  return <>
    <PageHeader title="Tổng quan" subtitle="Theo dõi chất lượng nhãn AI, quyết định phân luồng và mức tiết kiệm mô phỏng." action={<Button asChild variant="default"><Link to="/analysis"><Focus size={17} /> Phân tích ảnh <ArrowRight size={16} /></Link></Button>} />
    <div className="mode-banner"><span className="banner-icon"><FlaskConical size={17} /></span><div><strong>{mode === 'demo' ? 'Dữ liệu minh họa' : 'Kết quả từ máy chủ'}</strong><p>{mode === 'demo' ? 'Kết quả minh họa trên ảnh mẫu BDD100K. Thời gian và chi phí gán nhãn đều là số liệu mô phỏng.' : 'Kết quả đánh giá đã lưu trên FastAPI. Thời gian và chi phí gán nhãn đều là số liệu mô phỏng.'}</p></div></div>
    {query.isPending ? <Loading /> : query.isError ? <State title="Chưa tải được dữ liệu đánh giá" description={query.error.message} retry={() => query.refetch()} /> : !active || !summary ? <State title="Chưa có chỉ số đánh giá" /> : <>
      <div className="section-title"><div><ChartNoAxesCombined size={17} /><h2>Hiệu quả hệ thống</h2></div></div>
      <div className="kpi-grid">{cards.map(({ icon: Icon, ...card }) => {
        const delta = card.delta
        const good = delta != null && (card.invert ? delta < 0 : delta > 0)
        const DeltaIcon = delta != null && delta < 0 ? ArrowDownRight : ArrowUpRight
        return <section key={card.title} className={'kpi panel' + (card.key ? ' kpi-key' : '')}>
          <div className="kpi-top"><span className="kpi-icon"><Icon size={16} /></span><Info text={card.tooltip} /></div>
          <p>{card.title}</p><div className="kpi-value">{card.value} {card.unit && <small>{card.unit}</small>}</div>
          <div className="kpi-context">{delta != null && Math.abs(delta) >= .05 && <span className={'delta ' + (card.neutral ? '' : good ? 'positive' : 'negative')}><DeltaIcon size={12} />{delta > 0 ? '+' : ''}{number(delta, 1)}{card.deltaUnit}</span>}<span>{card.context}</span></div>
        </section>
      })}</div>
      <div className="dashboard-grid">
        <Panel title="So sánh chi phí gán nhãn" subtitle="Số giây mô phỏng trung bình mỗi ảnh · càng thấp càng tốt" aside={<Info text="Chi phí bao gồm công sửa nhãn do chấp nhận nhầm. GT Oracle là mốc tối ưu mô phỏng dựa trên nhãn chuẩn." />}>
          <CostBars rows={summary.methods.filter(row => row.method !== 'fusion' && (mode === 'demo' || ['B0_always_manual', 'B1_always_correction', 'B2_confidence_threshold', 'B5_operation', 'B7_dinov3_dense', summary.active].includes(row.method) || /oracle/i.test(row.method)))} active={summary.active} />
          <div className="panel-foot"><i className="legend-swatch accent" />{active.label}<i className="legend-swatch striped" />Mốc GT Oracle</div>
        </Panel>
        <Panel title="Phân bố quyết định" subtitle="Quyết định cuối trên các ảnh đã phân tích" aside={<Info text="Tỷ lệ giữ nguyên nhãn AI, sửa nhãn hoặc gán lại từ đầu theo chính sách phân luồng." />}><Distribution row={active} /></Panel>
        <Panel title="Chất lượng và công sửa nhãn" subtitle="Chọn một điểm để xem ảnh và quyết định phân luồng." aside={<Info text="Chất lượng đo độ đúng của nhãn AI. Công sửa là tỷ lệ giữa chi phí sửa nhãn và gán nhãn thủ công, giới hạn ở 1." />}>
          <QualityScatter images={summary.scatter} open={id => navigate('/analysis/' + encodeURIComponent(id))} />
        </Panel>
        <Panel title="Phân bố độ khó" subtitle="Phân nhóm theo số vật thể ước tính">
          {summary.difficulty.length ? <div className="difficulty-list">{summary.difficulty.map(item =>
            <Link key={item.level} to={'/dataset?level=' + item.level}><Badge tone={item.level}>{levelLabel[item.level]}</Badge><div className={'difficulty-track tone-' + item.level.toLowerCase()}><i style={{ width: 100 * item.count / active.count + '%' }} /></div><strong>{item.count}</strong><ArrowRight size={15} /></Link>,
          )}</div> : <State title="Chưa có điểm độ khó" />}
          <div className="panel-foot"><Link to="/dataset">Mở kho dữ liệu <ArrowRight size={14} /></Link></div>
        </Panel>
      </div>
    </>}
  </>
}
