import { useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { Badge, Info, Loading, PageHeader, Panel, State } from '../../components/ui'
import { demoApi, type Bundle, type PriorityRow, type SliceRow } from '../../services/demo'
import { number, percent } from './common'

const methodName: Record<string, string> = {
  B0_always_manual: 'Luôn vẽ lại từ đầu',
  B1_always_correction: 'Luôn sửa nhãn',
  B1b_binary_correction_manual: 'Sửa hoặc vẽ lại (không duyệt nhanh)',
  B2_confidence_threshold: 'Ngưỡng độ tin YOLO',
  B2b_class_calibrated_confidence: 'Ngưỡng độ tin theo lớp (B2b)',
  B11_oracle: 'Oracle (biết trước đáp án)',
}
const problemName: Record<string, string> = { bad: 'ảnh có lỗi nặng', critical_miss: 'ảnh sót người', effort_high: 'ảnh tốn công (mức Cao)' }
const sliceSources: Record<string, string> = {
  predictions_p_bad: 'Theo dự đoán của mô hình (không cần nhãn chuẩn)',
  targets_bad: 'Theo nhãn chuẩn: tỉ lệ ảnh có lỗi nặng',
  targets_critical_miss: 'Theo nhãn chuẩn: tỉ lệ ảnh sót người',
  predictions_p_critical_miss: 'Theo dự đoán: xác suất sót người',
}

export default function Evidence() {
  const summary = useQuery({ queryKey: ['demo-summary'], queryFn: demoApi.summary })
  if (summary.isPending) return <Loading />
  if (summary.error) return <State title="Không đọc được số liệu" description={summary.error.message} retry={() => summary.refetch()} />
  const bundle = summary.data.bundle
  if (!bundle) return <State title="Chưa có số liệu" description="Chạy `alce export-web-bundle` trên máy có kết quả evaluate rồi khởi động lại máy chủ." />
  return <div className="demo-page">
    <PageHeader title="Số liệu kiểm chứng" subtitle={`Đo trên tập ${bundle.split} (${bundle.image_count.toLocaleString('vi-VN')} ảnh BDD100K có nhãn chuẩn), không phải trên ảnh tải lên. Giây là giây mô phỏng từ số thao tác, chưa phải giờ đo.`} />
    <OutputsPanel bundle={bundle} />
    <AcceptPanel bundle={bundle} />
    <PolicyPanel bundle={bundle} />
    <PriorityPanel rows={bundle.review_priority} variant={bundle.locked_policy.variant} />
    <SlicesPanel slices={bundle.slices} />
  </div>
}

function OutputsPanel({ bundle }: { bundle: Bundle }) {
  const variant = bundle.locked_policy.variant
  const scores = bundle.estimator_metrics?.[variant]
  const baselines = bundle.correction_time_baselines
  const cost = (method: string) => bundle.policy_results.find(row => row.method === method)?.cost_per_image
  const alce = cost(variant), manual = cost('B0_always_manual'), correction = cost('B1_always_correction')
  if (!scores?.proxy_corr) return null
  return <Panel title="Đầu ra theo đề bài" subtitle="Điểm chất lượng và công sửa dự đoán cho từng ảnh; MAE thời gian sửa so với baseline; thời gian tiết kiệm.">
    <dl className="demo-facts demo-facts-wide">
      {scores.quality && <div><dt>Điểm chất lượng Q <Info text="Sai số tuyệt đối trung bình và tương quan thứ hạng giữa Q dự đoán và Q tính từ nhãn chuẩn (thang 0–1)." /></dt><dd>MAE {number(scores.quality.mae, 3)} · Spearman {number(scores.quality.spearman ?? 0, 2)}</dd></div>}
      <div><dt>MAE thời gian sửa (giây/ảnh)</dt><dd><strong>ALCE {number(scores.proxy_corr.mae, 1)}</strong>
        {baselines?.prelabel_count_linear && <> · theo số khung YOLO {number(baselines.prelabel_count_linear.mae, 1)}</>}
        {baselines?.constant_median && <> · một số cố định {number(baselines.constant_median.mae, 1)}</>}</dd></div>
      {alce != null && manual != null && correction != null && <div><dt>Thời gian tiết kiệm</dt><dd>{percent(1 - alce / manual, 1)} so với vẽ tay toàn bộ · {percent(1 - alce / correction, 1)} so với luôn sửa nhãn máy</dd></div>}
      <div><dt>Còn chờ pilot</dt><dd>các số trên là giây mô phỏng; MAE so với giây đo thật cần pilot (trang Pilot đo giờ)</dd></div>
    </dl>
  </Panel>
}

function AcceptPanel({ bundle }: { bundle: Bundle }) {
  const check = bundle.locked_policy.accept_checks.base
  const policy = bundle.locked_policy.policy
  return <Panel title="Duyệt nhanh và bảo đảm chất lượng" subtitle="Ảnh duyệt nhanh vẫn có người liếc qua; bảo đảm tính trên cả lô." aside={check.accept_kept ? <Badge tone="green">Đang bật</Badge> : <Badge tone="red">Đang tắt</Badge>}>
    <dl className="demo-facts demo-facts-wide">
      <div><dt>Ảnh được duyệt nhanh</dt><dd>{check.accepted_count ?? 0} / {check.image_count ?? bundle.image_count} ảnh ({percent((check.accepted_count ?? 0) / (check.image_count ?? bundle.image_count), 1)})</dd></div>
      <div><dt>Ảnh lỗi còn lọt sau duyệt nhanh <Info text="Tỉ lệ ảnh của cả lô được duyệt nhanh, có lỗi nặng, mà người duyệt không bắt được (theo tỉ lệ bắt lỗi giả định)." /></dt><dd>{percent(check.escaped_share, 2)} · cận trên 95%: {percent(check.upper_bound, 2)} · giới hạn {percent(check.limit)}</dd></div>
      <div><dt>Luật</dt><dd>xác suất lỗi nặng ≤ {percent(policy.bad_probability_maximum as number, 1)}, xác suất sót người ≤ {percent(policy.critical_miss_probability_maximum as number)}</dd></div>
      <div><dt>Giả định chờ pilot</dt><dd>duyệt nhanh {bundle.quick_review.image_seconds} giây + {bundle.quick_review.box_seconds} giây/khung; người duyệt bắt được {percent(bundle.quick_review.catch_rate)} số ảnh lỗi</dd></div>
    </dl>
  </Panel>
}

function PolicyPanel({ bundle }: { bundle: Bundle }) {
  const variant = bundle.locked_policy.variant
  const reference = bundle.policy_results.find(row => row.method === 'B1_always_correction')?.cost_per_image
  const shown = bundle.policy_results.filter(row => row.method === variant || methodName[row.method])
  const order = (method: string) => method === variant ? 0 : method === 'B11_oracle' ? 9 : 1
  return <Panel title="So sánh chi phí" subtitle="Giây mô phỏng mỗi ảnh, đã tính phần phải sửa lại khi duyệt nhanh bỏ sót lỗi.">
    <div className="table-scroll"><table className="data-table">
      <thead><tr><th>Cách phân tuyến</th><th>Giây/ảnh</th><th>Tiết kiệm so với luôn sửa</th><th>Duyệt nhanh</th><th>Vật lỗi nặng lọt qua</th><th>Đạt bảo đảm</th></tr></thead>
      <tbody>{[...shown].sort((a, b) => order(a.method) - order(b.method) || b.cost_per_image - a.cost_per_image).map(row => <tr key={row.method} className={row.method === variant ? 'active-result' : ''}>
        <td>{row.method === variant ? <strong>ALCE ({variant})</strong> : methodName[row.method] ?? row.method}</td>
        <td>{number(row.cost_per_image)}</td>
        <td>{reference ? percent(1 - row.cost_per_image / reference, 1) : '—'}</td>
        <td>{percent(row.route_shares?.ACCEPT, 1)}</td>
        <td>{percent(row.severe_error_escape_rate_objects, 2)}</td>
        <td>{row.meets_quality_constraint == null ? '—' : row.meets_quality_constraint ? 'Đạt' : 'Không'}</td>
      </tr>)}</tbody>
    </table></div>
  </Panel>
}

function PriorityPanel({ rows, variant }: { rows: PriorityRow[]; variant: string }) {
  const problems = [...new Set(rows.map(row => row.problem))]
  const [problem, setProblem] = useState(problems.includes('critical_miss') ? 'critical_miss' : problems[0])
  const budgets = [...new Set(rows.filter(row => row.problem === problem).map(row => row.budget))].sort((a, b) => a - b)
  const queues = [...new Set(rows.filter(row => row.problem === problem).map(row => row.queue))]
  const find = (queue: string, budget: number) => rows.find(row => row.queue === queue && row.problem === problem && row.budget === budget)
  if (!rows.length) return null
  return <Panel title="Hàng đợi ưu tiên tìm lỗi tốt đến đâu" subtitle="Kiểm tra trước k% ảnh rủi ro nhất thì tìm được bao nhiêu phần trăm số ảnh có vấn đề."
    aside={<select value={problem} onChange={event => setProblem(event.target.value)}>{problems.map(name => <option key={name} value={name}>{problemName[name] ?? name}</option>)}</select>}>
    <div className="table-scroll"><table className="data-table">
      <thead><tr><th>Kiểm trước</th><th>Ngẫu nhiên</th>{queues.map(queue => <th key={queue}>{queueName(queue, variant)}</th>)}</tr></thead>
      <tbody>{budgets.map(budget => <tr key={budget}>
        <td>{percent(budget)} ảnh</td>
        <td>{percent(budget)}</td>
        {queues.map(queue => {
          const row = find(queue, budget)
          return <td key={queue}><strong>{percent(row?.recall)}</strong>{row?.recall_difference != null && <span className="demo-ci">{signedPoints(row.recall_difference)} so với B2b [{signedPoints(row.recall_difference_lower)}; {signedPoints(row.recall_difference_upper)}]</span>}</td>
        })}
      </tr>)}</tbody>
    </table></div>
  </Panel>
}

function SlicesPanel({ slices }: { slices: Record<string, SliceRow[]> }) {
  const sources = Object.keys(slices).filter(key => slices[key].length)
  const [source, setSource] = useState(sources.includes('targets_bad') ? 'targets_bad' : sources[0])
  if (!sources.length) return null
  const rows = slices[source] ?? []
  const rateKey = Object.keys(rows[0] ?? {}).find(key => key.endsWith('_rate') && !key.endsWith('lower') && !key.endsWith('upper')) ?? ''
  return <Panel title="Nhóm ảnh detector hay sai" subtitle="Nhóm theo thời tiết, cảnh, thời điểm và mật độ vật; xếp theo mức tệ hơn trung bình."
    aside={<select value={source} onChange={event => setSource(event.target.value)}>{sources.map(key => <option key={key} value={key}>{sliceSources[key] ?? key}</option>)}</select>}>
    <div className="table-scroll"><table className="data-table">
      <thead><tr><th>Nhóm ảnh</th><th>Số ảnh</th><th>Tỉ lệ</th><th>Khoảng 95%</th><th>So với trung bình</th></tr></thead>
      <tbody>{rows.map(row => <tr key={row.slice}>
        <td>{translateSlice(row.slice)}</td>
        <td>{row.image_count}</td>
        <td>{percent(row[rateKey] as number)}</td>
        <td>{percent(row[rateKey + '_lower'] as number)} – {percent(row[rateKey + '_upper'] as number)}</td>
        <td>{number(row.rate_ratio, 2)}×</td>
      </tr>)}</tbody>
    </table></div>
  </Panel>
}

const queueBy: Record<string, string> = { p_bad: 'ALCE: xếp theo lỗi nặng', p_critical_miss: 'ALCE: xếp theo sót người', effort: 'ALCE: xếp theo công sửa' }
function queueName(queue: string, variant: string) {
  if (queue.startsWith(variant + '__')) return queueBy[queue.slice(variant.length + 2)] ?? 'ALCE: ' + queue.slice(variant.length + 2)
  if (queue === 'B2_low_confidence') return 'Độ tin YOLO thấp nhất'
  return methodName[queue] ?? queue
}
const signedPoints = (value: number | null | undefined) =>
  value == null ? '—' : (value >= 0 ? '+' : '−') + Math.abs(value * 100).toFixed(0)

const sliceWords: Record<string, string> = {
  weather: 'thời tiết', scene: 'cảnh', time_of_day: 'thời điểm', density: 'số khung',
  undefined: 'không rõ', clear: 'quang', snowy: 'tuyết', rainy: 'mưa', overcast: 'u ám', foggy: 'sương mù', 'partly cloudy': 'có mây',
  'city street': 'phố', highway: 'cao tốc', residential: 'khu dân cư', 'parking lot': 'bãi đỗ', tunnel: 'hầm', 'gas stations': 'trạm xăng',
  daytime: 'ban ngày', night: 'ban đêm', 'dawn/dusk': 'bình minh/hoàng hôn',
}
function translateSlice(text: string) {
  return text.split(' & ').map(part => {
    const [key, value] = part.split('=')
    return `${sliceWords[key] ?? key}: ${sliceWords[value] ?? value}`
  }).join(' · ')
}
