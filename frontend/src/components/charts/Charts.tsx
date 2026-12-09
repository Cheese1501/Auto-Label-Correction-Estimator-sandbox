import { CartesianGrid, Cell, Pie, PieChart, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis, ZAxis, ReferenceLine, LineChart, Line } from 'recharts'
import { number, percent } from '../../utils/format'
import { routes, type ImageResult, type MetricRow, type Report, type Route } from '../../types/domain'
import { State } from '../ui'
import { routeLabel } from '../../utils/labels'

export const routeColor = { ACCEPT: 'var(--green)', CORRECTION: 'var(--amber)', MANUAL: 'var(--red)' }
const chartTooltip = { background: 'var(--panel)', border: '1px solid var(--line)', borderRadius: 8, color: 'var(--text)', fontSize: 12 }
const axisStyle = { fill: 'var(--muted)', fontSize: 12 }
const axisNumber = new Intl.NumberFormat('vi-VN', { maximumFractionDigits: 2 })
const numberTick = (value: number) => axisNumber.format(value)
export function CostBars({ rows, active }: { rows: MetricRow[]; active: string }) {
  const max = Math.max(...rows.map(item => item.cost), 1)
  return <div className="cost-bars">{rows.map(row => {
    const oracle = /oracle/i.test(row.method), highlight = row.method === active
    return <div className={'cost-row' + (highlight ? ' highlight' : '')} key={row.method} title={oracle ? 'Mốc phân luồng tối ưu mô phỏng dựa trên nhãn chuẩn' : row.label + ' · ' + number(row.cost, 1) + ' giây mô phỏng mỗi ảnh'}>
      <label>{row.label}{oracle && <small> · tham chiếu</small>}</label><div className="bar-track"><div className={oracle ? 'oracle-bar' : ''} style={{ width: (row.cost / max * 100) + '%' }} /></div><strong>{number(row.cost, 1)}</strong>
    </div>
  })}</div>
}
export function Distribution({ row }: { row: MetricRow }) {
  if (!row.shares?.some(Boolean)) return <State title="Chưa có phân bố quyết định" />
  const data = routes.map((route, index) => ({ route, name: routeLabel[route], share: row.shares![index], value: Math.round(row.shares![index] * row.count) }))
  return <div className="distribution">
    <div className="donut"><ResponsiveContainer width="100%" height={176}><PieChart><Pie data={data} dataKey="value" nameKey="name" innerRadius={59} outerRadius={78} paddingAngle={3} cornerRadius={3} stroke="none" startAngle={90} endAngle={-270} isAnimationActive={false}>
      {data.map(d => <Cell key={d.route} fill={routeColor[d.route]} />)}
      </Pie><Tooltip contentStyle={chartTooltip} formatter={value => number(Number(value)) + ' ảnh'} /></PieChart></ResponsiveContainer>
      <div className="donut-total"><strong>{number(row.count)}</strong><small>Ảnh đã phân tích</small></div>
    </div>
    <div className="distribution-list">{data.map(d => <div key={d.route}><i style={{ background: routeColor[d.route] }} /><span>{d.name}</span><small>{number(d.value)}</small><strong>{percent(d.share, 0)}</strong></div>)}</div>
  </div>
}
export function QualityScatter({ images, open }: { images: ImageResult[]; open: (id: string) => void }) {
  if (!images.length) return <State title="Chưa có điểm để đối chiếu" />
  return <ResponsiveContainer width="100%" height={255}><ScatterChart margin={{ top: 12, right: 19, bottom: 25, left: 2 }}>
    <CartesianGrid stroke="var(--line)" strokeDasharray="3 4" /><XAxis type="number" domain={[0, 1]} dataKey="quality" name="Chất lượng" tick={axisStyle} tickFormatter={numberTick} label={{ value: 'Điểm chất lượng nhãn AI', position: 'bottom', fill: 'var(--muted)', fontSize: 12 }} />
    <YAxis type="number" domain={[0, 1]} dataKey="effort" name="Công sửa" tick={axisStyle} tickFormatter={numberTick} width={52} label={{ value: 'Công sửa nhãn', angle: -90, position: 'insideLeft', fill: 'var(--muted)', fontSize: 12 }} />
    <ZAxis range={[58, 58]} />
    <Tooltip content={({ active, payload }) => { const d = payload?.[0]?.payload; return active && d ? <div className="chart-tooltip"><strong>{d.id}</strong><span>Chất lượng {number(d.quality, 2)} · Công sửa {number(d.effort, 2)}</span><span>{routeLabel[d.route as Route]}</span></div> : null }} />
    {routes.map(route => <Scatter key={route} data={images.filter(image => image.estimate.route === route && image.effort != null && image.estimate.quality != null).map(image => ({ id: image.id, route, effort: image.effort, quality: image.estimate.quality }))} fill={routeColor[route]} onClick={point => { if (point.payload?.id) open(point.payload.id) }} style={{ cursor: 'pointer' }} />)}
  </ScatterChart></ResponsiveContainer>
}
export function ProxyScatter({ data }: { data: Report['proxy'] }) {
  if (!data.length) return <State title="Báo cáo chưa có cặp chi phí để đối chiếu" />
  const limit = Math.ceil(Math.max(...data.flatMap(point => [point.actual, point.predicted]), 1) / 10) * 10
  return <ResponsiveContainer width="100%" height={280}><ScatterChart margin={{ top: 12, right: 17, bottom: 35, left: 8 }}>
    <CartesianGrid stroke="var(--line)" strokeDasharray="3 4" /><XAxis dataKey="actual" name="Theo GT" type="number" domain={[0, limit]} tick={axisStyle} tickFormatter={numberTick} label={{ value: 'Chi phí theo GT (giây mô phỏng)', position: 'bottom', fill: 'var(--muted)', fontSize: 12 }} />
    <YAxis dataKey="predicted" name="Dự đoán" type="number" domain={[0, limit]} tick={axisStyle} tickFormatter={numberTick} label={{ value: 'Dự đoán (giây mô phỏng)', angle: -90, position: 'insideLeft', fill: 'var(--muted)', fontSize: 12 }} />
    <ReferenceLine segment={[{ x: 0, y: 0 }, { x: limit, y: limit }]} stroke="var(--muted)" strokeDasharray="4 4" />
    <Tooltip cursor={{ strokeDasharray: '3 3' }} contentStyle={chartTooltip} formatter={value => number(Number(value), 1) + ' giây mô phỏng'} />
    <Scatter data={data} fill="var(--blue)" />
  </ScatterChart></ResponsiveContainer>
}
export function RiskCurve({ data }: { data: Report['riskCoverage'] }) {
  if (!data.length) return <State title="Báo cáo chưa có kết quả thử ngưỡng" />
  return <ResponsiveContainer width="100%" height={270}><LineChart data={[...data].sort((a, b) => a.coverage - b.coverage)} margin={{ top: 15, right: 20, bottom: 32, left: 12 }}>
    <CartesianGrid stroke="var(--line)" strokeDasharray="3 4" /><XAxis type="number" domain={[0, 1]} dataKey="coverage" tick={axisStyle} tickFormatter={v => percent(v, 0)} label={{ value: 'Tỷ lệ chấp nhận', position: 'bottom', fill: 'var(--muted)', fontSize: 12 }} />
    <YAxis type="number" domain={[0, 1]} tick={axisStyle} tickFormatter={v => percent(v, 0)} label={{ value: 'Tỷ lệ chấp nhận nhầm', angle: -90, position: 'insideLeft', fill: 'var(--muted)', fontSize: 12 }} />
    <Tooltip contentStyle={chartTooltip} formatter={value => percent(Number(value))} labelFormatter={v => 'Tỷ lệ chấp nhận ' + percent(Number(v))} />
    <Line type="monotone" dataKey="risk" name="Tỷ lệ chấp nhận nhầm" stroke="var(--purple)" strokeWidth={2.5} dot={{ r: 3 }} />
  </LineChart></ResponsiveContainer>
}
