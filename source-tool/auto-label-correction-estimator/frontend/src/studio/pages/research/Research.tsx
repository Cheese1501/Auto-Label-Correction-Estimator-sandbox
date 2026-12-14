import { useQuery } from '@tanstack/react-query'
import { useEffect, useLayoutEffect, useRef, type CSSProperties, type KeyboardEvent, type ReactNode } from 'react'
import { useLocation, useNavigate, useSearchParams } from 'react-router-dom'
import { api } from '../../api'
import { useTarget } from '../../context'
import { fixed, isValidNumber, percent, savingIntervalText, savingKind } from '../../format'
import { EvidenceTag, Icon, Problem, Skeleton, Stat, TargetControl, targetLabel } from '../../kit'
import { TARGETS, type Comparison, type QualitySection, type Research as Evidence, type Target } from '../../types'
import { ChartCard, Columns, Density, Dumbbell } from './charts'
import '../../styles/research.css'

const GROUPS = [
  { id: 'system', label: 'Hiệu quả hệ thống', short: 'Hiệu quả', title: 'Hiệu quả toàn hệ thống', icon: 'research' },
  { id: 'errors', label: 'Ước lượng lỗi', short: 'Lỗi', title: 'Ước lượng lỗi', icon: 'search' },
  { id: 'effort', label: 'Công sức', short: 'Công sức', title: 'Ước lượng công sức', icon: 'layers' },
  { id: 'decision', label: 'Ra quyết định', short: 'Quyết định', title: 'Khả năng ra quyết định', icon: 'work' },
  { id: 'detector', label: 'Nhãn AI', short: 'Nhãn AI', title: 'Chất lượng nhãn AI', icon: 'fit' },
] as const
type GroupId = typeof GROUPS[number]['id']

const FIXED_DIFFERENCE = 'proposed - best_single_option_from_cal_b'
const MANUAL_DIFFERENCE = 'proposed - manual_only_from_cal_b'
const ORACLE_DIFFERENCE = 'oracle - best_single_option_from_cal_b'

export default function Research() {
  const [target, setTarget] = useTarget()
  const [search] = useSearchParams()
  const location = useLocation()
  const navigate = useNavigate()
  const requested = search.get('tab') ?? location.hash.slice(1)
  const group = GROUPS.find(item => item.id === requested) ?? GROUPS[0]
  const tabs = useRef<HTMLDivElement>(null)
  const query = useQuery({ queryKey: ['research'], queryFn: api.research, staleTime: Infinity })
  const evidence = query.data
  const quality = evidence?.quality_constrained

  const select = (id: GroupId) => {
    if (id === group.id) return
    const params = new URLSearchParams(location.search)
    params.set('tab', id)
    void navigate({ search: `?${params}`, hash: '' })
  }

  function navigateTabs(event: KeyboardEvent<HTMLButtonElement>, index: number) {
    const last = GROUPS.length - 1
    const navigation: Partial<Record<string, number>> = { ArrowLeft: index === 0 ? last : index - 1, ArrowRight: index === last ? 0 : index + 1, Home: 0, End: last }
    const next = navigation[event.key]
    if (next === undefined) return
    event.preventDefault()
    const id = GROUPS[next].id
    select(id)
    tabs.current?.querySelector<HTMLButtonElement>(`#research-tab-${id}`)?.focus({ preventScroll: true })
  }

  useEffect(() => {
    if (!search.has('tab') && location.hash === `#${group.id}`) {
      const params = new URLSearchParams(location.search)
      params.set('tab', group.id)
      void navigate({ search: `?${params}`, hash: '' }, { replace: true, preventScrollReset: true })
    }
  }, [group.id, location.hash, location.search, navigate, search])

  useLayoutEffect(() => {
    const strip = tabs.current
    const active = strip?.querySelector<HTMLButtonElement>('[aria-selected="true"]')
    if (!strip || !active) return
    const current = active.getBoundingClientRect(), available = strip.getBoundingClientRect()
    if (current.left < available.left) strip.scrollLeft += current.left - available.left - 4
    else if (current.right > available.right) strip.scrollLeft += current.right - available.right + 4
  }, [group.id, query.isSuccess])

  return <main className="page research-page">
    <header className="page-header">
      <div className="heading">
        <h1 className="page-title">Nghiên cứu</h1>
        <p className="caption">Kết quả đánh giá ALCE trên BDD100K</p>
      </div>
    </header>
    {query.isPending ? <><Skeleton height={52} /><Skeleton height={360} /></>
      : query.error ? <Problem title="Không tải được kết quả nghiên cứu" message={query.error.message} retry={() => void query.refetch()} />
      : !evidence || !quality ? <Problem title="Chưa có kết quả v5-qc cuối" message="Máy chủ không tìm thấy báo cáo đánh giá v5-qc trên final_test." />
      : <>
        <div className="research-tablist" ref={tabs} role="tablist" aria-label="Các nhóm đánh giá">
          {GROUPS.map((item, index) => <button key={item.id} type="button" role="tab" id={`research-tab-${item.id}`}
            aria-label={item.label} aria-selected={group.id === item.id} aria-controls={`research-panel-${item.id}`} tabIndex={group.id === item.id ? 0 : -1}
            onClick={() => select(item.id)} onKeyDown={event => navigateTabs(event, index)}>
            <Icon name={item.icon} size={17} />
            <span className="research-tab-label">{item.label}</span>
            <span className="research-tab-short" aria-hidden="true">{item.short}</span>
          </button>)}
        </div>
        {GROUPS.map(item => <section key={item.id} role="tabpanel" className="research-panel" id={`research-panel-${item.id}`}
          aria-labelledby={`research-tab-${item.id}`} tabIndex={0} hidden={group.id !== item.id}>
          {group.id === item.id && <>
            <header className="research-panel-head">
              <h2>{item.title}</h2>
              {(item.id === 'system' || item.id === 'decision') && <TargetControl value={target} onChange={setTarget} />}
            </header>
            {item.id === 'system' && <System quality={quality} target={target} />}
            {item.id === 'errors' && <Errors evidence={evidence} />}
            {item.id === 'effort' && <Effort evidence={evidence} />}
            {item.id === 'decision' && <Decisions evidence={evidence} quality={quality} target={target} />}
            {item.id === 'detector' && <Detector evidence={evidence} />}
          </>}
        </section>)}
      </>}
  </main>
}

function Finding({ evidence, children }: { evidence: string; children: ReactNode }) {
  return <div className="research-finding">
    <p>{children}</p>
    <EvidenceTag kind="research" detail={evidence} />
  </div>
}

function ResearchNotes({ children }: { children: ReactNode }) {
  return <details className="research-notes">
    <summary>Phương pháp và hạn chế</summary>
    <div className="research-note-body">{children}</div>
  </details>
}

const METHODS = [
  { key: 'proposed', label: 'ALCE', color: 'var(--accent)' },
  { key: 'fixed_option', label: 'Phương án cố định', color: 'var(--neutral)' },
  { key: 'manual_only', label: 'Gán lại toàn bộ', color: 'var(--manual)' },
  { key: 'oracle', label: 'Oracle', color: 'var(--oracle-chart)' },
] as const

function System({ quality, target }: { quality: QualitySection; target: Target }) {
  const { points, paired_workload_differences: differences } = quality.targets[target]
  const groups = TARGETS.map(key => ({
    label: targetLabel(key), values: METHODS.map(method => quality.targets[key].points[method.key].mean_workload), selected: key === target,
  }))
  const step = Math.max(1, Math.ceil(Math.max(...groups.flatMap(item => item.values)) / 100)) * 25
  const met = TARGETS.filter(key => quality.targets[key].points.proposed.meets_target).length
  const savingLabel = (item: Comparison, method: string) => {
    const kind = savingKind(item.value, item.reference, 1)
    return `${kind === 'saving' ? 'Tiết kiệm' : kind === 'extra' ? 'Tốn thêm' : 'Chênh lệch'} so với ${method}`
  }
  return <>
    <Finding evidence={`${quality.split} · ${fixed(quality.images, 0)} ảnh`}>
      ALCE đạt <strong>{met}/{TARGETS.length} mục tiêu lỗi</strong> trên tập đánh giá.
    </Finding>
    <div className="research-kpis">
      <Stat metric="saving" label={savingLabel(differences[FIXED_DIFFERENCE], 'phương án cố định')} value={fixed(Math.abs(differences[FIXED_DIFFERENCE].difference))} unit="s/ảnh" changeKey={target} />
      <Stat label={savingLabel(differences[MANUAL_DIFFERENCE], 'gán lại toàn bộ')} value={fixed(Math.abs(differences[MANUAL_DIFFERENCE].difference))} unit="s/ảnh" changeKey={target} />
      <Stat metric="residualError" value={percent(points.proposed.weighted_error_rate, 2)} tone={points.proposed.meets_target ? 'good' : 'warn'}
        detail={`${points.proposed.meets_target ? 'Đạt mục tiêu' : 'Cao hơn mục tiêu'} · nhãn AI ban đầu ${percent(quality.unreviewed_prelabels_weighted_error_rate)}`} changeKey={target} />
    </div>
    <div className="research-grid system-grid">
      <ChartCard title="Công sức ở ba mục tiêu" caption="Giây mô phỏng mỗi ảnh, làm tròn">
        <Columns groups={groups} series={[...METHODS]} ticks={[0, step, step * 2, step * 3, step * 4]} format={value => fixed(value, 0)} label="Công sức ở ba mục tiêu" />
      </ChartCard>
      <ChartCard title={`So sánh ở mục tiêu ${targetLabel(target)}`} caption="Lỗi có trọng số gộp trên cả tập">
        <table className="dashboard-table method-table">
          <thead><tr><th scope="col">Phương án</th><th scope="col">Giây/ảnh</th><th scope="col">Lỗi còn lại</th></tr></thead>
          <tbody>{METHODS.map(method => <tr key={method.key} className={method.key === 'proposed' ? 'is-highlight' : undefined}>
            <th scope="row"><i className="method-key" style={{ background: method.color }} />{method.label}</th>
            <td>{fixed(points[method.key].mean_workload)}</td>
            <td>{percent(points[method.key].weighted_error_rate, 2)}
              {!points[method.key].meets_target && <span className="method-status warn"> Vượt mục tiêu</span>}</td>
          </tr>)}</tbody>
        </table>
      </ChartCard>
    </div>
    <ResearchNotes>
      <p>{targetLabel(target)} so với phương án cố định: {savingIntervalText(differences[FIXED_DIFFERENCE].ci95)} mỗi ảnh. So với gán lại toàn bộ: {savingIntervalText(differences[MANUAL_DIFFERENCE].ci95)} mỗi ảnh. Khoảng tin cậy dùng bootstrap ghép cặp.</p>
      <p>Oracle có nhãn chuẩn và cho một mốc tham chiếu về công sức. Quy tắc P5 cũ có chi phí thấp hơn nhưng không đạt mục tiêu lỗi. Giây được mô phỏng theo mô hình chi phí, chưa đo trên người gán nhãn. final_test là holdout dùng lại sau khi khóa phương pháp.</p>
    </ResearchNotes>
  </>
}

const EVENTS = [
  ['delete', 'Box thừa'], ['duplicate', 'Box trùng'], ['severe_resize_iou_below_050', 'Lệch khung nặng'], ['relabel', 'Sai lớp'],
]

function Errors({ evidence }: { evidence: Evidence }) {
  const errors = evidence.object_errors, missing = evidence.missing
  const methods = missing.final_test.methods
  const confidence = errors.confidence, model = errors.lightgbm_hierarchical
  const rows = EVENTS.map(([key, label]) => ({ label, before: confidence.per_event_auprc[key], after: model.per_event_auprc[key] }))
  const scale = Math.max(0.5, Math.ceil(Math.max(...rows.flatMap(row => [row.before ?? 0, row.after ?? 0])) * 2) / 2)
  return <>
    <Finding evidence={`AUPRC · ${errors.split} / vùng thiếu · ${missing.final_test.split}`}>
      ALCE kết hợp xếp hạng box cần kiểm với khoanh vùng tìm vật bị sót.
    </Finding>
    <div className="research-kpis">
      <Stat metric="auprc" label="AUPRC trung bình" value={fixed(model.macro_auprc_all, 2)} detail={`Độ tin cậy YOLO ${fixed(confidence.macro_auprc_all, 2)}`} />
      <Stat metric="auprc" label="AUPRC với box nhỏ" value={fixed(model.macro_auprc_small, 2)} detail={`Độ tin cậy YOLO ${fixed(confidence.macro_auprc_small, 2)}`} />
      <Stat metric="areaRecall" label="Vật sót được bao phủ" value={percent(methods.unified_regions.all_missed, 0)} detail={`Khi xem ${percent(missing.area_budget, 0)} diện tích ảnh`} />
    </div>
    <div className="research-grid">
      <ChartCard title="AUPRC theo loại lỗi" caption="Giá trị cao hơn giúp ưu tiên box có khả năng sai">
        <Dumbbell label="Loại lỗi" rows={rows} scale={scale} format={value => fixed(value, 2)} beforeLabel="YOLO" afterLabel="ALCE" />
        <p className="small chart-footnote">YOLO dùng độ tin cậy của box. ALCE dùng LightGBM.</p>
      </ChartCard>
      <ChartCard title="Vật bị sót được bao phủ" caption="Tỉ lệ theo từng nhóm vật">
        <table className="dashboard-table coverage-table">
          <thead><tr><th scope="col">Phương pháp</th><th scope="col">Mọi vật</th><th scope="col">Vật nhỏ</th><th scope="col">Chỉ tìm được qua vùng</th></tr></thead>
          <tbody>{([['b1_only', 'Chỉ ứng viên'], ['b2_regions_only', 'Chỉ vùng'], ['unified_regions', 'ALCE']] as const).map(([key, name]) =>
            <tr key={key} className={key === 'unified_regions' ? 'is-highlight' : undefined}>
              <th scope="row">{name}</th>
              {['all_missed', 'small', 'group_r_region_targets'].map(metric => {
                const value = methods[key][metric]
                return <td key={metric}><span className="coverage-value" style={{
                  '--coverage': isValidNumber(value) ? `${value * 25}%` : '0%',
                } as CSSProperties}>{percent(value, 0)}</span></td>
              })}
            </tr>
          )}</tbody>
        </table>
      </ChartCard>
    </div>
    <ResearchNotes>
      <p>AUPRC đo chất lượng xếp hạng từng loại lỗi. Giá trị tuyệt đối còn thấp, đặc biệt ở lỗi sai lớp. Vùng gợi ý chỉ giới hạn nơi tìm vật thiếu, người gán nhãn vẫn cần xác nhận và vẽ.</p>
    </ResearchNotes>
  </>
}

function Effort({ evidence }: { evidence: Evidence }) {
  const effort = evidence.effort, f1 = effort.level_macro_f1
  const low = effort.good_images_predicted_low, density = evidence.effort_density
  return <>
    <Finding evidence={`${effort.split} · ${fixed(effort.effort_score.images, 0)} ảnh`}>
      Effort Score phân biệt tốt ảnh dễ và ảnh khó. Việc chia thành ba mức công sức vẫn còn sai lệch.
    </Finding>
    <div className="research-kpis">
      <Stat metric="auroc" label="AUROC ảnh tốt / ảnh cần sửa nhiều" value={fixed(effort.good_bad_auroc.auroc, 2)}
        detail={`KTC 95% ${effort.good_bad_auroc.ci95.map((value: number) => fixed(value, 2)).join('–')}`} />
      <Stat metric="macroF1" value={fixed(f1?.cal_b_tuned, 2)} detail={`Hiệu chỉnh cal-B · ngưỡng gốc ${fixed(f1?.original, 2)}`} />
      <Stat metric="mae" label="MAE Effort Score" value={fixed(effort.effort_score.mae, 3)} detail={`Giây sửa sai lệch ${fixed(effort.correction_seconds.mae, 1)} s/ảnh`} />
    </div>
    <div className="research-grid effort-grid">
      <ChartCard title="Dự đoán và tham chiếu" caption="Ô có màu rõ hơn chứa nhiều ảnh hơn. Đường chéo là khớp hoàn toàn.">
        {density ? <Density counts={density.counts} edges={density.edges} /> : <p className="caption">Chưa có dữ liệu mật độ.</p>}
      </ChartCard>
      <ChartCard title="Xếp hạng và phân mức">
        <table className="dashboard-table effort-table">
          <thead><tr><th scope="col">Tương quan Spearman</th><th scope="col">Giá trị</th></tr></thead>
          <tbody>
            <tr><th scope="row">Effort Score</th><td>{fixed(effort.effort_score.spearman, 2)}</td></tr>
            <tr><th scope="row">Giây sửa</th><td>{fixed(effort.correction_seconds.spearman, 2)}</td></tr>
          </tbody>
        </table>
        <div className="effort-shift">
          <h4>Ảnh tốt được xếp mức công sức thấp</h4>
          <div className="effort-shift-values">
            <span><strong>{percent(low.original.predicted_low_share, 0)}</strong><span className="small">Ngưỡng gốc</span></span>
            <span aria-hidden="true">→</span>
            <span><strong>{percent(low.cal_b_tuned.predicted_low_share, 0)}</strong><span className="small">Hiệu chỉnh cal-B</span></span>
          </div>
          <span className="small">Trong {fixed(effort.good_images, 0)} ảnh gần như không cần sửa</span>
        </div>
      </ChartCard>
    </div>
    <ResearchNotes>
      <p>Effort Score biểu thị chi phí sửa lỗi tương đối so với vẽ lại, theo nhãn chuẩn. Dự đoán có xu hướng tập trung về mức giữa. Ngưỡng cal-B được khóa trước khi đánh giá trên final_test. Giây sửa là công sức mô phỏng.</p>
    </ResearchNotes>
  </>
}

function Decisions({ evidence, quality, target }: { evidence: Evidence; quality: QualitySection; target: Target }) {
  const block = quality.targets[target], manual = block.manual_detection_vs_oracle
  const quantiles = evidence.decision_calibration.targets[target].realized_per_image_rate_quantiles
  const digits = target === '0.02' ? 2 : 1
  const groups = TARGETS.map(key => ({ label: targetLabel(key), values: [quality.targets[key].share_of_oracle_saving_captured], selected: key === target }))
  const min = Math.min(0, Math.floor(Math.min(...groups.flatMap(item => item.values))))
  const max = Math.max(1, Math.ceil(Math.max(...groups.flatMap(item => item.values))))
  return <>
    <Finding evidence={`${quality.split} · ${fixed(quality.images, 0)} ảnh`}>
      ALCE thu được một phần lợi ích của Oracle. Tỉ lệ nhận diện ảnh cần gán lại thay đổi theo mục tiêu lỗi.
    </Finding>
    <div className="research-kpis">
      <Stat metric="manualPrecision" value={percent(manual.precision, 0)} detail={`ALCE chọn ${fixed(manual.predicted_manual_images, 0)} ảnh`} changeKey={target} />
      <Stat metric="manualRecall" value={percent(manual.recall, 0)} detail={`Oracle chọn ${fixed(manual.oracle_manual_images, 0)} ảnh`} changeKey={target} />
      <Stat metric="imageResidualError" label="Lỗi từng ảnh · trung vị" value={percent(quantiles['0.5'], digits)}
        detail={`Phân vị 90 · ${percent(quantiles['0.9'], digits)}`} changeKey={target} />
    </div>
    <div className="research-grid">
      <ChartCard title="Phần lợi ích Oracle ALCE thu được" caption="100% tương ứng số giây Oracle tiết kiệm so với phương án cố định">
        <Columns label="Phần lợi ích Oracle theo mục tiêu" groups={groups} series={[{ label: 'ALCE', color: 'var(--accent)' }]}
          ticks={[min, min + (max - min) / 2, max]} format={value => percent(value, 0)} />
      </ChartCard>
      <ChartCard title="Số giây tiết kiệm và lỗi cả tập" caption="Giây mô phỏng mỗi ảnh so với phương án cố định">
        <table className="dashboard-table">
          <thead><tr><th scope="col">Mục tiêu</th><th scope="col">ALCE</th><th scope="col">Oracle</th><th scope="col">Lỗi ALCE</th></tr></thead>
          <tbody>{TARGETS.map(key => {
            const item = quality.targets[key], differences = item.paired_workload_differences
            return <tr key={key} className={key === target ? 'is-highlight' : undefined}>
              <th scope="row">{targetLabel(key)}</th>
              <td>{fixed(-differences[FIXED_DIFFERENCE].difference, 1)} s</td>
              <td>{fixed(-differences[ORACLE_DIFFERENCE].difference, 1)} s</td>
              <td>{percent(item.points.proposed.weighted_error_rate, 2)}</td>
            </tr>
          })}</tbody>
        </table>
      </ChartCard>
    </div>
    <ResearchNotes>
      <p>Trên mỗi ảnh, ALCE chọn phương án có công sức W cộng μ lần lỗi còn lại R nhỏ nhất. Oracle dùng nhãn chuẩn để tìm mức tham chiếu. Mục tiêu chất lượng áp dụng cho tỉ lệ lỗi có trọng số gộp trên cả tập, nên lỗi trên từng ảnh có thể cao hơn mục tiêu.</p>
      <p>Precision và Recall đo sự trùng khớp với Oracle riêng cho quyết định gán từ đầu. Khi số ảnh Oracle chọn ít, kết quả nhận diện dễ biến động.</p>
    </ResearchNotes>
  </>
}

const CLASS_LABELS: Record<string, string> = {
  pedestrian: 'Người đi bộ', rider: 'Người đi xe', car: 'Ô tô', truck: 'Xe tải', bus: 'Xe buýt',
  train: 'Tàu hỏa', motorcycle: 'Xe máy', bicycle: 'Xe đạp', 'traffic light': 'Đèn giao thông', 'traffic sign': 'Biển báo',
}

function Detector({ evidence }: { evidence: Evidence }) {
  const detector = evidence.detector, before = detector.pretrained, after = detector.fine_tuned
  const classes = Object.keys(after.recall_by_class).sort((a, b) =>
    (after.recall_by_class[b].recall ?? -1) - (after.recall_by_class[a].recall ?? -1)
    || after.recall_by_class[b].ground_truth - after.recall_by_class[a].ground_truth)
  const rows = classes.map(key => ({
    label: CLASS_LABELS[key] ?? key, detail: `· ${fixed(after.recall_by_class[key].ground_truth, 0)} vật`,
    before: before.recall_by_class[key]?.recall ?? null, after: after.recall_by_class[key].recall,
  }))
  return <>
    <Finding evidence={`${fixed(detector.images, 0)} ảnh final_test`}>
      Fine-tune cải thiện khả năng bao phủ của nhãn AI. Đọc Recall của lớp hiếm cùng số vật được đánh giá.
    </Finding>
    <div className="research-grid detector-grid">
      <ChartCard title="Recall của 10 lớp" caption="Mỗi cặp điểm so sánh trước và sau fine-tune trên cùng thang 0–100%">
        <Dumbbell label="Lớp" rows={rows} scale={1} format={value => percent(value, 0)} beforeLabel="Trước" afterLabel="Sau" />
      </ChartCard>
      <div className="detector-summary">
        <ChartCard title="Chất lượng nhãn ở final_test">
          <div className="detector-hero">
            <Stat metric="recall" value={percent(after.recall)} detail={`Trước fine-tune ${percent(before.recall)}`} />
          </div>
          <div className="detector-metrics">
            <Stat metric="precision" value={percent(after.precision)} detail={`Trước ${percent(before.precision)}`} />
            <Stat label="F1" value={fixed(after.f1, 2)} detail={`Trước ${fixed(before.f1, 2)}`} />
          </div>
        </ChartCard>
        <div className="research-card detector-validation">
          <Stat metric="map50" value={fixed(detector.training.map50, 2)} detail={`Tập ${detector.training.split} · IoU 0,5`} />
        </div>
      </div>
    </div>
    <ResearchNotes>
      <p>Precision, Recall và F1 được đánh giá bằng nhãn chuẩn trên {fixed(detector.images, 0)} ảnh final_test, với ngưỡng ghép IoU 0,2 và đúng lớp. mAP50 lấy từ log huấn luyện trên {detector.training.split} với IoU 0,5, dùng một thiết lập đánh giá khác.</p>
      <p>Vật hoặc lớp hiếm có ít mẫu nên Recall theo lớp có thể dao động. Đánh giá hiện dùng BDD100K và nhãn chuẩn của bộ dữ liệu này cũng có thể có sai sót.</p>
    </ResearchNotes>
  </>
}
