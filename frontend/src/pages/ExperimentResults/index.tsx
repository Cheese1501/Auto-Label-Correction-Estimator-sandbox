import { groupLabel, operationLabel, profileLabel, routeLabel } from '../../utils/labels'
import { useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { Download, FlaskConical } from 'lucide-react'
import { ProxyScatter, RiskCurve } from '../../components/charts/Charts'
import { Badge, Button, Info, Loading, PageHeader, Panel, State } from '../../components/ui'
import { useDataApi, useWorkspace } from '../../hooks/workspace'
import { routes, type MetricRow, type Report, type Segment } from '../../types/domain'
import { csvDownload, number, percent } from '../../utils/format'

const columns: { label: string; key: keyof MetricRow; format: (value: number | null) => string }[] = [
  { label: 'MAE chất lượng', key: 'qualityMae', format: v => number(v, 3) },
  { label: 'MAE chi phí (giây mô phỏng)', key: 'costMae', format: v => number(v, 1) },
  { label: 'MAE số thao tác', key: 'opMae', format: v => number(v, 1) },
  { label: 'Thời gian tiết kiệm', key: 'saved', format: v => percent(v) },
  { label: 'Độ chính xác phân luồng', key: 'accuracy', format: v => percent(v) },
  { label: 'Chênh lệch so với tối ưu (giây mô phỏng)', key: 'regret', format: v => number(v, 1) },
  { label: 'Chấp nhận nhầm', key: 'risk', format: v => percent(v) },
  { label: 'Tự động chấp nhận', key: 'coverage', format: v => percent(v) },
  { label: 'Độ trễ (ms)', key: 'latency', format: v => number(v) },
  { label: 'Tỷ lệ gọi Jev', key: 'jev', format: v => percent(v) },
]
function download(report: Report, mode: string) {
  csvDownload('alce-experiments-' + mode + '.csv', [
    ['data_mode', 'method', ...columns.map(col => col.label)],
    ...report.summary.methods.map(row => [mode, row.label, ...columns.map(col => col.format(row[col.key] as number | null))]),
    [], ['section', 'group', 'images', 'MAE chi phí (giây mô phỏng)', 'Thời gian mô phỏng tiết kiệm', 'Độ chính xác phân luồng', 'Chấp nhận nhầm'],
    ...[...report.segments.map(row => ['difficulty', row] as const), ...report.domains.map(row => ['domain', row] as const)].map(([section, row]) => [section, row.group, row.count, row.mae, row.saved, row.accuracy, row.risk]),
    [], ['image_id', 'GT proxy cost (sim. s)', 'predicted cost (sim. s)'], ...report.proxy.map(row => [row.id, row.actual, row.predicted]),
    [], ['MAE (giây mô phỏng)', 'RMSE (sim. s)', 'Spearman'], [report.fit.mae, report.fit.rmse, report.fit.spearman],
    [], ['ablation', 'cost_mae_sim_s', 'saved_fraction'], ...report.ablation.map(row => [row.name, row.mae, row.saved]),
    [], ['quality_or_risk_threshold', 'coverage_fraction', 'false_acceptance_fraction'],
    ...report.riskCoverage.map(row => [row.threshold, row.coverage, row.risk]),
    [], ['cost_profile', 'add_sim_s', 'delete_sim_s', 'resize_sim_s', 'relabel_sim_s', 'routing_stability_fraction', 'saved_fraction'],
    ...report.profiles.map(row => [row.profile, row.add, row.delete, row.resize, row.relabel, row.stability, row.saved]),
    [], ['gt_oracle_route', ...routes],
    ...(report.summary.methods.find(row => row.method === report.summary.active)?.matrix ?? []).map((row, index) => [routes[index], ...row]),
  ])
}
function SegmentTable({ rows }: { rows: Segment[] }) {
  if (!rows.length) return <State title="Chưa có chỉ số theo nhóm" />
  return <div className="table-scroll"><table className="data-table"><thead><tr><th>Nhóm</th><th>Số ảnh</th><th>MAE (giây mô phỏng)</th><th>Tiết kiệm thời gian</th><th>Độ chính xác</th><th>Chấp nhận nhầm</th></tr></thead><tbody>{rows.map(row => <tr key={row.group}><th>{groupLabel(row.group)}</th><td>{number(row.count)}</td><td>{number(row.mae, 1)}</td><td>{percent(row.saved)}</td><td>{percent(row.accuracy)}</td><td>{percent(row.risk)}</td></tr>)}</tbody></table></div>
}

export default function ExperimentResults() {
  const { mode } = useWorkspace()
  const api = useDataApi()
  const [matrixMode, setMatrixMode] = useState('count')
  const [profile, setProfile] = useState('Standard')
  const [ablationMetric, setAblationMetric] = useState('mae')
  const query = useQuery({ queryKey: [mode, 'report'], queryFn: api.report })
  const report = query.data
  const matrix = report?.summary.methods.find(row => row.method === report.summary.active)?.matrix
  const currentProfile = report?.profiles.find(item => item.profile === profile) ?? report?.profiles[0]
  const maxAblation = Math.max(1, ...(report?.ablation.map(row => Math.abs((ablationMetric === 'mae' ? row.mae : row.saved != null ? row.saved * 100 : null) ?? 0)) ?? []))
  return <>
    <PageHeader title="Kết quả thí nghiệm" subtitle="So sánh cách phân luồng, đối chiếu với nhãn chuẩn và đánh giá rủi ro." action={<Button disabled={!report} onClick={() => report && download(report, mode)}><Download size={16} /> Xuất kết quả</Button>} />
    <div className="mode-banner"><span className="banner-icon"><FlaskConical size={17} /></span><div><strong>{mode === 'demo' ? 'Dữ liệu minh họa' : 'Kết quả đã lưu'}</strong><p>{report?.summary.disclaimer ?? 'Thời gian và chi phí gán nhãn đều là số liệu mô phỏng.'}</p></div></div>
    {query.isPending ? <Loading /> : query.isError ? <State title="Không tải được kết quả" description={query.error.message} retry={() => query.refetch()} /> : report && <div className="report-grid">
      <Panel title="So sánh phương pháp" subtitle="Kết quả phân luồng và sai số so với chi phí mô phỏng" className="span-two" aside={<Info text="Dấu gạch ngang chỉ số liệu chưa có. GT Oracle là mốc tối ưu mô phỏng dựa trên nhãn chuẩn." />}>
        <div className="table-scroll"><table className="data-table results-table"><thead><tr><th>Phương pháp</th>{columns.map(col => <th key={col.key}>{col.label}</th>)}</tr></thead><tbody>{report.summary.methods.map(row => <tr className={row.method === report.summary.active ? 'active-result' : ''} key={row.method}><th>{row.label}{row.method === report.summary.active && <Badge tone="blue">Đang dùng</Badge>}</th>{columns.map(col => <td key={col.key}>{col.format(row[col.key] as number | null)}</td>)}</tr>)}</tbody></table></div>
      </Panel>
      <Panel title="Đóng góp của từng thành phần" subtitle={mode === 'demo' ? 'Kịch bản minh họa khi bỏ từng thành phần' : 'So sánh các cấu hình đã đánh giá'} aside={<select aria-label="Chỉ số so sánh" value={ablationMetric} onChange={e => setAblationMetric(e.target.value)}><option value="mae">MAE chi phí</option><option value="saved">Tiết kiệm thời gian</option></select>}>
        {report.ablation.length ? <div className="ablation">{report.ablation.map(row => {
          const value = ablationMetric === 'mae' ? row.mae : row.saved == null ? null : row.saved * 100
          return <div key={row.name} title={row.name + ': ' + number(value, 1)}><span>{row.name}</span><div className="bar-track"><i style={{ width: (value == null ? 0 : Math.abs(value) / maxAblation * 100) + '%' }} /></div><strong>{number(value, 1)}{value != null ? ablationMetric === 'mae' ? ' s' : '%' : ''}</strong></div>
        })}</div> : <State title="Chưa có kết quả so sánh thành phần" />}
      </Panel>
      <Panel title="Dự đoán so với chi phí theo GT" subtitle="Đường đứt nét biểu thị hai giá trị bằng nhau"><ProxyScatter data={report.proxy} /><div className="panel-foot"><span>MAE <strong>{number(report.fit.mae, 1)} s</strong></span><span>RMSE <strong>{number(report.fit.rmse, 1)} s</strong></span><span>Spearman <strong>{number(report.fit.spearman, 2)}</strong></span></div></Panel>
      <Panel title="Ma trận nhầm lẫn phân luồng" subtitle="Hàng là quyết định theo GT Oracle · cột là dự đoán" aside={<select aria-label="Cách hiển thị ma trận" value={matrixMode} onChange={e => setMatrixMode(e.target.value)}><option value="count">Số lượng</option><option value="percent">% theo hàng</option></select>}>
        {matrix ? <div className="table-scroll"><table className="matrix"><thead><tr><th scope="col">GT / Dự đoán</th>{routes.map(route => <th key={route} scope="col"><Badge tone={route}>{routeLabel[route]}</Badge></th>)}</tr></thead><tbody>{matrix.map((row, i) => {
          const total = row.reduce((a, b) => a + b, 0)
          return <tr key={routes[i]}><th scope="row">{routeLabel[routes[i]]}</th>{row.map((value, j) => <td key={routes[j]} style={{ background: 'color-mix(in srgb, var(--blue) ' + (8 + (total ? value / total * 39 : 0)) + '%, transparent)' }}>{matrixMode === 'count' ? number(value) : percent(total ? value / total : null)}</td>)}</tr>
        })}</tbody></table></div> : <State title="Chưa có ma trận phân luồng" />}
      </Panel>
      <Panel title="Rủi ro theo tỷ lệ chấp nhận" subtitle="Tỷ lệ chấp nhận nhầm khi thay đổi ngưỡng chấp nhận" aside={<Info text="Mỗi điểm ứng với một ngưỡng. Khi chấp nhận nhiều ảnh hơn, tỷ lệ nhãn còn lỗi có thể tăng." />}><RiskCurve data={report.riskCoverage} /></Panel>
      <Panel title="Đánh giá theo độ khó" subtitle="Hiệu quả theo từng mức độ khó của ảnh"><SegmentTable rows={report.segments} /></Panel>
      <Panel title="Đánh giá theo điều kiện ảnh" subtitle="So sánh theo thời điểm, thời tiết, bối cảnh và mật độ đối tượng"><SegmentTable rows={report.domains} /></Panel>
      <Panel title="Phân tích độ nhạy" subtitle="So sánh trọng số thao tác và kết quả phân luồng mô phỏng" className="span-two" aside={currentProfile && <select aria-label="Cấu hình chi phí" value={currentProfile.profile} onChange={e => setProfile(e.target.value)}>{report.profiles.map(item => <option key={item.profile} value={item.profile}>{profileLabel(item.profile)}</option>)}</select>}>
        {currentProfile ? <div className="profile-grid">{(['add', 'delete', 'resize', 'relabel', 'stability', 'saved'] as const).map(key => <div key={key}><span>{key === 'saved' ? 'TIẾT KIỆM MÔ PHỎNG' : key === 'stability' ? 'ĐỘ ỔN ĐỊNH PHÂN LUỒNG' : operationLabel[key].toUpperCase()}</span><strong>{key === 'saved' || key === 'stability' ? percent(currentProfile[key]) : number(currentProfile[key], 1) + ' s'}</strong></div>)}</div> : <State title="Chưa có kết quả theo cấu hình chi phí" />}
      </Panel>
    </div>}
  </>
}
