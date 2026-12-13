import { useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { Download } from 'lucide-react'
import { Button, Loading, PageHeader, Panel, State } from '../../components/ui'
import { binaryRoutes } from '../../types/domain'
import { evaluation, methodLabels, profileLabels, type EvaluationRow } from '../../services/evaluation'
import { csvDownload, number, percent } from '../../utils/format'
import { routeLabel } from '../../utils/labels'

const tabs = ['So sánh phương pháp', 'Đóng góp thành phần', 'Đánh giá phân luồng', 'Phân tích độ bền']
const methods = ['always_manual', 'always_assisted', 'confidence', 'object_count', 'B4_direct', 'B5_operation', 'B6_dinov3_global', 'B7_dinov3_dense', 'C_direct_gap', 'D_cost_classifier', 'E_hybrid_gap', 'proposed', 'oracle']
const ablations = ['image_statistics_only', 'yolo_only', 'dinov3_only', 'B5_operation', 'yolo_dinov3_global', 'yolo_dinov3_dense', 'B6_dinov3_global', 'B7_dinov3_dense']

function Comparison({ rows }: { rows: [string, EvaluationRow][] }) {
  return <div className="table-scroll"><table className="data-table">
    <thead><tr><th>Phương pháp</th><th>Chi phí trung bình (giây mô phỏng/ảnh)</th><th>Chi phí vượt mức tối ưu (giây mô phỏng/ảnh)</th><th>Tiết kiệm thêm so với luôn dùng AI hỗ trợ</th><th>MAE chênh lệch (giây mô phỏng/ảnh)</th><th>Độ chính xác cân bằng</th><th>Macro F1</th><th>Recall gán từ đầu</th></tr></thead>
    <tbody>{rows.map(([name, row]) => <tr key={name} className={name === 'proposed' ? 'highlight' : ''}><th>{methodLabels[name]}</th>
      <td>{number(row.mean_cost, 2)}</td><td>{number(row.mean_regret, 4)}</td><td>{percent(row.additional_savings, 3)}</td>
      <td>{number(row.estimation?.gap?.mae, 2)}</td><td>{percent(row.balanced_accuracy)}</td><td>{percent(row.macro_f1)}</td><td>{percent(row.recall.MANUAL)}</td>
    </tr>)}</tbody>
  </table></div>
}

export default function ExperimentResults() {
  const [tab, setTab] = useState(0)
  const query = useQuery({ queryKey: ['live', 'v3-report'], queryFn: evaluation })
  const report = query.data
  const proposed = report?.methods.proposed
  const download = () => report && csvDownload('alce-v3-final-test.csv', [
    ['method', 'model', 'split', 'profile', 'mean_cost', 'total_regret', 'savings_vs_manual', 'additional_savings', 'gap_mae', 'balanced_accuracy', 'macro_f1', 'manual_recall'],
    ...Object.entries(report.methods).map(([name, row]) => [
      name, report.model_version, report.split, report.cost_profile, row.mean_cost, row.total_regret,
      row.savings_vs_manual, row.additional_savings, row.estimation?.gap?.mae ?? null,
      row.balanced_accuracy, row.macro_f1, row.recall.MANUAL,
    ]),
  ])
  return <>
    <PageHeader title="Kết quả thí nghiệm" subtitle="Đối chiếu với nhãn chuẩn BDD100K và các phương pháp cơ sở." action={<Button disabled={!report} onClick={download}><Download size={16} /> Xuất CSV</Button>} />
    {query.isPending ? <Loading /> : query.isError ? <State title="Chưa tải được báo cáo" description={query.error.message} retry={() => query.refetch()} /> : report && proposed && <>
      <p className="source-line"><strong>ALCE V3</strong> · {report.model_version} · Tập {report.split} · Cấu hình {profileLabels[report.cost_profile] ?? report.cost_profile}</p>
      <div className="experiment-tabs" role="group" aria-label="Nội dung báo cáo">{tabs.map((label, index) => <Button key={label} variant={tab === index ? 'default' : 'outline'} aria-pressed={tab === index} onClick={() => setTab(index)}>{label}</Button>)}</div>
      {tab === 0 && <Panel title="Chi phí và hiệu quả phân luồng" subtitle="Phương án làm mốc của cột Tiết kiệm thêm: luôn dùng AI hỗ trợ. MAE là sai số tuyệt đối trung bình, tính theo giây mô phỏng mỗi ảnh.">
        <Comparison rows={methods.map(name => [name, report.methods[name]])} />
      </Panel>}
      {tab === 1 && <div className="report-grid">
        <Panel title="So sánh bộ đặc trưng" subtitle="Các mô hình dùng cùng ảnh, pre-label và cấu hình chi phí.">
          <div className="table-scroll"><table className="data-table"><thead><tr><th>Đặc trưng</th><th>MAE AI hỗ trợ (giây mô phỏng/ảnh)</th><th>MAE chênh lệch (giây mô phỏng/ảnh)</th><th>Vượt tối ưu (giây mô phỏng/ảnh)</th></tr></thead>
            <tbody>{ablations.map(name => { const row = report.methods[name]; return <tr key={name}><th>{methodLabels[name]}</th><td>{number(row.estimation?.assisted?.mae, 2)}</td><td>{number(row.estimation?.gap?.mae, 2)}</td><td>{number(row.mean_regret, 4)}</td></tr> })}</tbody>
          </table></div>
        </Panel>
        <Panel title="Thay đổi MAE khi thêm DINOv3" subtitle="So với YOLO + thống kê ảnh. Số âm là sai số giảm.">
          <dl className="metric-list">{Object.entries(report.paired_assisted_mae).map(([name, row]) => <div key={name}><dt>{methodLabels[name]}</dt><dd>{number(row.delta, 3)} s <small>· KTC 95% {row.ci95.map(value => number(value, 3)).join(' đến ')}</small></dd></div>)}</dl>
        </Panel>
      </div>}
      {tab === 2 && <div className="report-grid">
        <Panel title="Ma trận phân luồng" subtitle="Hàng là nhãn chuẩn. Cột là quyết định của ALCE.">
          <div className="table-scroll"><table className="data-table"><thead><tr><th>Nhãn chuẩn</th>{binaryRoutes.map(route => <th key={route}>{routeLabel[route]}</th>)}</tr></thead><tbody>
            {binaryRoutes.map((route, index) => <tr key={route}><th>{routeLabel[route]}</th>{proposed.confusion[index].map((value, col) => <td key={col}>{number(value)}</td>)}</tr>)}
          </tbody></table></div>
        </Panel>
        <Panel title="Kết quả theo luồng" subtitle="Recall là tỷ lệ ảnh ALCE định tuyến đúng trong từng nhóm nhãn chuẩn.">
          <div className="table-scroll"><table className="data-table"><thead><tr><th>Luồng</th><th>ALCE chọn</th><th>Theo nhãn chuẩn</th><th>Precision</th><th>Recall</th></tr></thead><tbody>{binaryRoutes.map(route => <tr key={route}><th>{routeLabel[route]}</th><td>{number(proposed.distribution[route])}</td><td>{number(proposed.oracle_distribution[route])}</td><td>{percent(proposed.precision[route])}</td><td>{percent(proposed.recall[route])}</td></tr>)}</tbody></table></div>
        </Panel>
      </div>}
      {tab === 3 && <div className="report-grid">
        <Panel title="Độ nhạy theo giả định chi phí" subtitle="Mỗi dòng dùng cùng một cấu hình để tính chi phí dự đoán và chi phí theo nhãn chuẩn.">
          <div className="table-scroll"><table className="data-table"><thead><tr><th>Cấu hình</th><th>Gán từ đầu</th><th>Tiết kiệm so với luôn gán từ đầu</th><th>Tiết kiệm thêm so với luôn dùng AI hỗ trợ</th><th>Vượt tối ưu tổng (s)</th><th>Trùng quyết định cấu hình chuẩn</th></tr></thead>
            <tbody>{report.sensitivity.map(row => <tr key={row.profile}><th>{profileLabels[row.profile] ?? row.profile}</th><td>{number(row.distribution.MANUAL)}</td><td>{percent(row.savings_vs_manual)}</td><td>{percent(row.additional_savings, 3)}</td><td>{number(row.total_regret, 1)}</td><td>{percent(row.agreement_with_default)}</td></tr>)}</tbody></table></div>
        </Panel>
        <Panel title="Độ phủ khoảng chênh lệch chi phí" subtitle={'Mục tiêu ' + percent(report.interval.nominal_coverage, 0) + ' · Thực tế ' + percent(report.interval.coverage, 2)}>
          <dl className="metric-list"><div><dt>Độ rộng trung bình</dt><dd>{number(report.interval.mean_width, 1)} s</dd></div><div><dt>Số ảnh có khoảng chứa 0</dt><dd>{number(report.interval.crosses_zero)}</dd></div>
            {Object.entries(report.interval.subgroups).slice(0, 3).map(([key, row]) => <div key={key}><dt>{{ easy: 'Dễ', medium: 'Vừa', hard: 'Khó' }[key]} · {number(row.count)} ảnh</dt><dd>{percent(row.coverage)}</dd></div>)}
          </dl>
        </Panel>
      </div>}
    </>}
  </>
}
