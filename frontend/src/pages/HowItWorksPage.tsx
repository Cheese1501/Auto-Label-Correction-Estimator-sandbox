import { useMemo } from 'react'
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import {
  ArrowRight,
  CircleCheck,
  Clock,
  Cpu,
  GitBranch,
  Layers,
  Plug,
  ScanSearch,
  TriangleAlert,
} from 'lucide-react'
import evidenceData from '../data/evidence.json'
import retakeData from '../data/retake.json'
import { formatNumber } from '../utils/format'
import { Badge, Card, PageHeader } from '../components/ui'

const PIPELINE_STEPS = [
  {
    step: '01',
    title: 'YOLO26s vẽ nhãn sơ bộ',
    detail: 'Nhận ảnh giao thông và phát hiện các khung đối tượng ban đầu kèm độ tự tin từng khung.',
    icon: ScanSearch,
  },
  {
    step: '02',
    title: 'Trích xuất đặc trưng ngữ cảnh',
    detail: 'Tính phân bố khung, mật độ, đặc trưng ảnh và các vùng có khả năng bị sót đối tượng.',
    icon: Layers,
  },
  {
    step: '03',
    title: 'Mô hình LightGBM (B5c)',
    detail: 'Ước lượng xác suất lỗi p_bad, nguy cơ sót người p_critical_miss, công sửa E và số thao tác.',
    icon: Cpu,
  },
  {
    step: '04',
    title: 'Chính sách phân luồng 3 nhánh',
    detail: 'Chọn Duyệt nhanh (khi đủ an toàn và giới hạn lỗi lô 2% được kiểm), Sửa nhãn AI hoặc Gán từ đầu theo ngưỡng đã khóa.',
    icon: GitBranch,
  },
  {
    step: '05',
    title: 'Chuyển sang CVAT',
    detail: 'Đẩy ảnh kèm khung AI (nhánh Sửa) hoặc ảnh trống (nhánh Gán từ đầu) sang công cụ gán nhãn.',
    icon: Plug,
  },
] as const

const SERIES_COLORS = [
  '#e11d48',
  '#f59e0b',
  '#7c3aed',
  '#0ea5e9',
  '#10b981',
  '#64748b',
] as const

interface TooltipEntry {
  name?: string
  value?: number | string
  color?: string
}

function CorruptionTooltip({
  active,
  payload,
  label,
}: {
  active?: boolean
  payload?: TooltipEntry[]
  label?: string | number
}) {
  if (!active || !payload?.length) return null
  return (
    <div className="recharts-custom-tooltip">
      <strong>Mức làm hỏng: {label}</strong>
      <div className="tooltip-rows">
        {payload.map(entry => (
          <div key={String(entry.name)} className="tooltip-row">
            <span className="tooltip-label">
              <i style={{ background: entry.color }} />
              {entry.name}
            </span>
            <strong className="mono-num">
              {typeof entry.value === 'number' ? formatNumber(entry.value, 3) : entry.value}
            </strong>
          </div>
        ))}
      </div>
    </div>
  )
}

export default function HowItWorksPage() {
  const corruptionChartData = useMemo(() => {
    return retakeData.corruption.levels.map((level, index) => {
      const point: Record<string, string | number> = {
        levelLabel: `${Math.round(level * 100)}%`,
      }
      for (const series of retakeData.corruption.series) {
        point[series.name] = series.values[index]
      }
      return point
    })
  }, [])

  return (
    <div className="page-stack">
      <PageHeader
        eyebrow="Kiến trúc & cơ sở phương pháp"
        title="Cách hoạt động"
        subtitle="Từ một ảnh đường phố tới quyết định Duyệt nhanh / Sửa nhãn AI / Gán từ đầu, cùng công thức chi phí mô phỏng và kiểm chứng chỉ số công sửa E."
      />

      <section className="section-block" aria-labelledby="section-pipeline">
        <div className="section-heading">
          <div>
            <h2 id="section-pipeline">Quy trình 5 bước của ALCE</h2>
            <p>Toàn bộ quá trình suy luận trên một ảnh chạy tự động và không nhìn nhãn chuẩn (ground truth).</p>
          </div>
        </div>

        <div className="pipeline-grid">
          {PIPELINE_STEPS.map((item, idx) => {
            const Icon = item.icon
            return (
              <div key={item.step} className="card pipeline-step">
                <div className="pipeline-step-head">
                  <span className="pipeline-icon" aria-hidden="true">
                    <Icon size={17} />
                  </span>
                  <span className="pipeline-num mono">Bước {item.step}</span>
                  {idx < PIPELINE_STEPS.length - 1 && (
                    <ArrowRight size={15} className="pipeline-arrow" aria-hidden="true" />
                  )}
                </div>
                <h3>{item.title}</h3>
                <p>{item.detail}</p>
              </div>
            )
          })}
        </div>
      </section>

      <section className="section-block" aria-labelledby="section-formulas">
        <div className="section-heading">
          <div>
            <h2 id="section-formulas">Công thức chi phí &amp; bảng đơn giá thời gian</h2>
            <p>Tất cả số giây bên dưới đều là thời gian mô phỏng từ mô hình chi phí, không phải thời gian đo trực tiếp trên người thật.</p>
          </div>
          <Badge tone="neutral">
            <Clock size={12} aria-hidden="true" /> Giây mô phỏng
          </Badge>
        </div>

        <div className="formulas-grid">
          {evidenceData.formulas.map(item => (
            <article key={item.title} className="card formula-card">
              <h3>{item.title}</h3>
              <code className="formula-code">{item.formula}</code>
              <p>{item.plain}</p>
            </article>
          ))}
        </div>

        <div className="profiles-grid">
          <Card title={evidenceData.time_profile.title} subtitle={evidenceData.time_profile.note}>
            <div className="table-scroll">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Thao tác</th>
                    <th>Mã</th>
                    <th>Giây mô phỏng</th>
                  </tr>
                </thead>
                <tbody>
                  {evidenceData.time_profile.rows.map(row => (
                    <tr key={row.key}>
                      <th className="cell-wrap">{row.action}</th>
                      <td className="mono">{row.key}</td>
                      <td className="mono-num">{formatNumber(row.seconds, 1)} giây mô phỏng</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Card>

          <Card title={evidenceData.effort_profile.title}>
            <div className="table-scroll">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Thao tác</th>
                    <th>Giây mô phỏng</th>
                    <th>Nguồn tham khảo</th>
                  </tr>
                </thead>
                <tbody>
                  {evidenceData.effort_profile.rows.map(row => (
                    <tr key={row.action}>
                      <th className="cell-wrap">{row.action}</th>
                      <td className="mono-num">{formatNumber(row.seconds, 2)} s</td>
                      <td className="cell-wrap muted-cell">{row.source}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Card>
        </div>
      </section>

      <section className="section-block" aria-labelledby="section-retake">
        <div className="section-heading">
          <div>
            <h2 id="section-retake">Thiết kế lại chỉ số công sửa E (Retake)</h2>
            <p>Vì sao nhóm bỏ công thức số giây cũ và kiểm chứng chỉ số E mới từ 0 đến 1.</p>
          </div>
          <Badge tone="green">E ∈ [0, 1]</Badge>
        </div>

        <div className="retake-pair-grid">
          <Card title={retakeData.old_problem.title}>
            <div className="card-pad stack-sm">
              <code className="formula-code">{retakeData.old_problem.formula}</code>
              <div className="table-scroll">
                <table className="data-table compact-table">
                  <thead>
                    <tr>
                      <th>Tình huống</th>
                      <th>Bản cũ (giây mô phỏng)</th>
                      <th>Công thức mới E</th>
                    </tr>
                  </thead>
                  <tbody>
                    {retakeData.old_problem.examples.map(ex => (
                      <tr key={ex.case}>
                        <th className="cell-wrap">{ex.case}</th>
                        <td className="cell-wrap muted-cell">{ex.old}</td>
                        <td className="mono-num">{ex.new}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <ul className="bullet-list">
                {retakeData.old_problem.points.map(point => (
                  <li key={point}>{point}</li>
                ))}
              </ul>
            </div>
          </Card>

          <Card title={retakeData.new_formula.title} className="formula-highlight-card">
            <div className="card-pad stack-sm">
              <code className="formula-code">{retakeData.new_formula.formula}</code>
              <ul className="bullet-list">
                {retakeData.new_formula.points.map(point => (
                  <li key={point}>{point}</li>
                ))}
              </ul>
            </div>
          </Card>
        </div>

        <Card title={retakeData.good_bad.title} subtitle={retakeData.good_bad.note}>
          <div className="table-scroll">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Phép đo</th>
                  <th>Kết quả</th>
                  <th>Đánh giá</th>
                </tr>
              </thead>
              <tbody>
                {retakeData.good_bad.rows.map(row => {
                  const passed = row.verdict.startsWith('đạt')
                  return (
                    <tr key={row.measure}>
                      <th className="cell-wrap">{row.measure}</th>
                      <td className="mono-num">{row.value}</td>
                      <td>
                        <Badge tone={passed ? 'green' : 'red'}>{row.verdict}</Badge>
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        </Card>

        <Card title={retakeData.corruption.title} subtitle={retakeData.corruption.note}>
          <div className="chart-panel-body">
            <div className="chart-wrap">
              <ResponsiveContainer width="100%" height={320}>
                <LineChart
                  data={corruptionChartData}
                  margin={{ top: 14, right: 20, bottom: 18, left: 4 }}
                >
                  <CartesianGrid stroke="var(--line)" strokeDasharray="3 4" />
                  <XAxis
                    dataKey="levelLabel"
                    tick={{ fill: 'var(--muted)', fontSize: 12 }}
                    axisLine={{ stroke: 'var(--line-strong)' }}
                    tickLine={{ stroke: 'var(--line-strong)' }}
                    label={{
                      value: 'Tỉ lệ làm hỏng nhãn chuẩn',
                      position: 'insideBottom',
                      offset: -10,
                      fill: 'var(--muted)',
                      fontSize: 12,
                    }}
                  />
                  <YAxis
                    domain={[0, 1]}
                    tick={{ fill: 'var(--muted)', fontSize: 12 }}
                    axisLine={{ stroke: 'var(--line-strong)' }}
                    tickLine={{ stroke: 'var(--line-strong)' }}
                    tickFormatter={(v: number) => formatNumber(v, 1)}
                    label={{
                      value: 'Mức công sửa E trung bình',
                      angle: -90,
                      position: 'insideLeft',
                      offset: 12,
                      fill: 'var(--muted)',
                      fontSize: 12,
                    }}
                  />
                  <Tooltip content={<CorruptionTooltip />} />
                  {retakeData.corruption.series.map((series, idx) => (
                    <Line
                      key={series.name}
                      type="monotone"
                      dataKey={series.name}
                      name={series.name}
                      stroke={SERIES_COLORS[idx % SERIES_COLORS.length]}
                      strokeWidth={2.3}
                      dot={{ r: 3.5 }}
                      activeDot={{ r: 5.5 }}
                    />
                  ))}
                </LineChart>
              </ResponsiveContainer>
            </div>

            <div className="series-legend-grid" aria-label="Chú giải các đường thử nghiệm">
              {retakeData.corruption.series.map((series, idx) => (
                <div key={series.name} className="series-legend-item">
                  <span
                    className="series-swatch"
                    style={{ background: SERIES_COLORS[idx % SERIES_COLORS.length] }}
                    aria-hidden="true"
                  />
                  <div>
                    <strong>{series.name}</strong>
                    <small className="mono">Spearman ρ = {formatNumber(series.spearman, 2)}</small>
                  </div>
                </div>
              ))}
            </div>

            <p className="chart-takeaway">{retakeData.corruption.takeaway}</p>
          </div>
        </Card>

        <div className="retake-pair-grid">
          <Card title={retakeData.crowding.title} subtitle={retakeData.crowding.note}>
            <div className="table-scroll">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Phép kiểm chứng</th>
                    <th>Tương quan với số vật</th>
                  </tr>
                </thead>
                <tbody>
                  {retakeData.crowding.rows.map(row => (
                    <tr key={row.measure}>
                      <th className="cell-wrap">{row.measure}</th>
                      <td className="mono-num">{row.value}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Card>

          <Card title="7. Danh sách tiêu chí nghiệm thu">
            <ul className="criteria-list">
              {retakeData.criteria.map(item => (
                <li key={item.criterion} className={`criteria-item${item.ok ? ' is-ok' : ' is-pending'}`}>
                  <span className="criteria-icon" aria-hidden="true">
                    {item.ok ? <CircleCheck size={17} /> : <TriangleAlert size={17} />}
                  </span>
                  <div>
                    <strong>{item.criterion}</strong>
                    <p>{item.status}</p>
                  </div>
                </li>
              ))}
            </ul>
          </Card>
        </div>

        <Card title={retakeData.judge.title} subtitle={retakeData.judge.note}>
          <div className="card-pad stack-sm">
            <p className="prose-muted">{retakeData.judge.purpose}</p>
            <div className="table-scroll">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Mô hình kiểm tra</th>
                    <th>Đầu vào</th>
                    <th>Kết quả chính</th>
                  </tr>
                </thead>
                <tbody>
                  {retakeData.judge.rows.map(row => (
                    <tr
                      key={row.judge}
                      className={row.judge.includes('LightGBM B5c') ? 'row-highlight' : undefined}
                    >
                      <th className="cell-wrap">{row.judge}</th>
                      <td className="cell-wrap">{row.input}</td>
                      <td className="cell-wrap">{row.result}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </Card>
      </section>
    </div>
  )
}
