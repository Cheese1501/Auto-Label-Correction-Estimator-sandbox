// The viewer and its inspector share the same selected box, region and error filter.
import { useQuery } from '@tanstack/react-query'
import { useCallback, useRef, useState } from 'react'
import { Link, useParams, useSearchParams } from 'react-router-dom'
import { api } from '../../api'
import { useTarget } from '../../context'
import { PUBLIC_DEMO } from '../../deployment'
import { decisionName, fixed } from '../../format'
import { DECISION_COLOR, Icon, Problem, Skeleton, TargetSeg, sameTarget } from '../../kit'
import type { BoxEstimate } from '../../types'
import { WorkspaceViewer, type ViewerHandle } from '../../WorkspaceViewer'
import { HEATMAP_GRADIENT, KIND_COLOR, KIND_NAME, Overlay, TRUTH_NAME, useHeatmap, type Item, type Kind, type Layers } from './overlay'
import { AnnotationChecks, DecisionExplanation, ImageEstimate, SelectionCard, TruthSummary } from './panels'
import '../../styles/image.css'

const INSTRUCTIONS = {
  quick_review: 'Lướt qua và xác nhận nhãn AI.',
  correction: 'Giữ nhãn AI, kiểm các box và vùng đánh dấu.',
  manual_annotation: 'Vẽ lại nhãn cho toàn bộ vật trong ảnh.',
}

export default function ImageDetail() {
  const { imageId = '' } = useParams()
  return <Detail key={imageId} imageId={imageId} />
}

function Detail({ imageId }: { imageId: string }) {
  const { batchId } = useParams()
  const [target, setTarget] = useTarget()
  const [search, setSearch] = useSearchParams()
  const evaluation = search.get('evaluation') === '1' && !PUBLIC_DEMO
  const query = useQuery({ queryKey: ['image', imageId, evaluation], queryFn: () => api.image(imageId, evaluation), placeholderData: previous => previous?.image_id === imageId ? previous : undefined })
  const batch = useQuery({ queryKey: ['batch', batchId, target], queryFn: () => api.batch(batchId!, target), enabled: !!batchId, placeholderData: previous => previous })
  const [kind, setKind] = useState<Kind | null>(null)
  const [hover, setHover] = useState<Item | null>(null)
  const [selected, setSelected] = useState<Item | null>(null)
  const [layers, setLayers] = useState<Layers>({ boxes: true, errors: true, regions: true, heatmap: false })
  const [focus, setFocus] = useState(false)
  const [scale, setScale] = useState(1)
  const viewer = useRef<ViewerHandle>(null)
  const viewerFrame = useRef<HTMLDivElement>(null)
  const analysis = query.data
  const heatmap = useHeatmap(analysis ?? EMPTY_ANALYSIS)
  const pick = useCallback((item: Item) => setSelected(item), [])

  const images = batch.data?.images ?? []
  const index = images.findIndex(image => image.image_id === imageId)
  const withQuery = (path: string) => `${path}?target=${target}${evaluation ? '&evaluation=1' : ''}`
  const imagePath = (id: string) => withQuery(`/analysis/${batchId}/image/${encodeURIComponent(id)}`)
  const previous = index > 0 ? imagePath(images[index - 1].image_id) : null
  const next = index >= 0 && index < images.length - 1 ? imagePath(images[index + 1].image_id) : null
  const back = batchId ? (images.length === 1 ? withQuery('/analysis') : withQuery(`/analysis/${batchId}`)) : withQuery('/analysis')
  const backLabel = batchId && images.length !== 1 ? batch.data?.batch.name ?? 'Lô ảnh' : 'Phân tích'

  if (query.isPending) return <main className="image-page" aria-busy="true"><div className="image-loading"><div className="viewer-column"><div className="scan" /></div><div className="inspector"><Skeleton height={260} /></div></div></main>
  if (query.error || !analysis) return <main className="page"><Problem title="Không tải được ảnh" message={query.error?.message} retry={() => void query.refetch()} /></main>
  const block = analysis.quality_constrained
  const choice = block?.targets.find(item => sameTarget(item.target_weighted_error_rate, target))
  if (!block || !choice) return <main className="page"><Problem title="Ảnh chưa có đề xuất cho mục tiêu này" message="Máy chủ không trả về quyết định v5-qc cho mục tiêu đã chọn." /></main>

  const hasTruth = analysis.source?.kind === 'final_test' && !PUBLIC_DEMO
  const truth = evaluation ? analysis.evaluation : undefined
  const truthOn = !!truth
  const truthTarget = truth?.quality_constrained?.targets.find(item => sameTarget(item.target_weighted_error_rate, target))
  const truthKind = (box: BoxEstimate) => truth?.boxes.find(item => item.pred_id === box.pred_id)?.true_kind
  const plan = choice.decision === 'manual_annotation' ? [] : choice.region_keys_to_check
  const unreviewedRate = block.predicted_unreviewed_weighted_errors != null && block.predicted_weighted_objects > 0 ? block.predicted_unreviewed_weighted_errors / block.predicted_weighted_objects : NaN
  const active = hover ?? selected
  const toggleTruth = () => { const nextSearch = new URLSearchParams(search); if (evaluation) nextSearch.delete('evaluation'); else nextSearch.set('evaluation', '1'); setSearch(nextSearch, { replace: true }) }
  const activeTruth = active?.startsWith('b') ? truthKind(analysis.boxes.find(box => box.pred_id === Number(active.slice(1)))!) : undefined
  const toggleLayer = (key: keyof Layers) => setLayers(value => ({ ...value, [key]: !value[key] }))
  const filterChecks = (value: Kind | null) => {
    setKind(value)
    setSelected(null)
    if (value) setLayers(current => value === 'add' ? { ...current, regions: true } : { ...current, boxes: true })
  }
  const locateCheck = (item: Item) => {
    pick(item)
    const frame = viewerFrame.current
    if (frame && frame.getBoundingClientRect().bottom <= 96) frame.scrollIntoView({ block: 'center' })
  }

  return <main className={'image-page' + (focus ? ' is-focus' : '')}>
    <header className="image-header">
      <Link to={back} className="crumb" viewTransition><Icon name="back" size={14} /><span className="crumb-text">{backLabel}</span></Link>
      <span className="image-title" title={analysis.image_id}>{batchId && index >= 0 && images.length > 1 ? `Ảnh ${index + 1}/${images.length}` : 'Chi tiết ảnh'}</span>
      {batchId && images.length > 1 && <span className="image-nav">
        <NavButton to={previous} label="Ảnh trước" icon="back" /><NavButton to={next} label="Ảnh sau" icon="next" />
      </span>}
      <span className="header-spacer" />
      <TargetSeg value={target} onChange={setTarget} />
      {hasTruth && <button type="button" className="switch" onClick={toggleTruth} aria-pressed={truthOn} title="So với nhãn chuẩn, chỉ để đánh giá">
        <span className="switch-track"><span className="switch-thumb" /></span>Nhãn chuẩn</button>}
    </header>

    <div className="image-body">
      <section className="viewer-column" aria-label="Ảnh và nhãn">
        <div className="viewer-toolbar">
          <div className="layer-group" role="group" aria-label="Lớp hiển thị">
            <LayerButton on={layers.boxes} label="Nhãn AI" swatch={<span className="kind-swatch outline" style={{ borderColor: '#ffffff' }} />} toggle={() => toggleLayer('boxes')} />
            <LayerButton on={layers.boxes && layers.errors} disabled={!layers.boxes} label="Mức nghi lỗi" swatch={<span className="kind-swatch" style={{ background: 'linear-gradient(90deg,#f4d35e,#ff6b7a,#ff8ad8)' }} />} toggle={() => toggleLayer('errors')} />
            <LayerButton on={layers.regions} label="Vùng nghi thiếu" swatch={<span className="kind-swatch outline dashed" />} toggle={() => toggleLayer('regions')} />
            <LayerButton on={layers.heatmap} disabled={!heatmap?.url} label="Bản đồ nhiệt" swatch={<span className="kind-swatch" style={{ background: HEATMAP_GRADIENT }} />} toggle={() => toggleLayer('heatmap')} />
          </div>
          {kind && <button type="button" className="chip" onClick={() => setKind(null)}><span className="status-dot" style={{ background: KIND_COLOR[kind] }} />{KIND_NAME[kind]}<Icon name="close" size={13} /><span className="sr-only">Bỏ lọc</span></button>}
          <div className="zoom-group">
            <button type="button" className="icon-button" onClick={() => viewer.current?.zoomOut()} disabled={scale <= 1} aria-label="Thu nhỏ"><Icon name="minus" size={16} /></button>
            <span className="zoom-value">{Math.round(scale * 100)}%</span>
            <button type="button" className="icon-button" onClick={() => viewer.current?.zoomIn()} disabled={scale >= 8} aria-label="Phóng to"><Icon name="plus" size={16} /></button>
            <button type="button" className="icon-button" onClick={() => viewer.current?.fit()} aria-label="Vừa khung" title="Vừa khung (phím 0)"><Icon name="fit" size={16} /></button>
            <button type="button" className="icon-button" onClick={() => setFocus(value => !value)} aria-pressed={focus} aria-label={focus ? 'Thoát toàn khung' : 'Toàn khung'} title="Toàn khung (phím F)"><Icon name={focus ? 'collapse' : 'expand'} size={16} /></button>
          </div>
        </div>
        {analysis.input_note && <p className="input-note">{analysis.input_note}</p>}
        <div className="viewer-frame" ref={viewerFrame}>
          <WorkspaceViewer ref={viewer} imageUrl={api.imageUrl(analysis.image_id)} width={analysis.image.width} height={analysis.image.height} label={`Ảnh ${analysis.image_id}`}
            overlay={unit => <Overlay analysis={analysis} unit={unit} layers={layers} kind={kind} plan={plan} active={active} selected={selected} truthKind={truthKind} truthOn={truthOn}
              heatmapUrl={heatmap?.url ?? null} pick={pick} hover={setHover} />}
            onScale={setScale} onBackground={() => setSelected(null)}
            onKey={key => { if (key === 'Escape') { setSelected(null); return true } if (key === 'f' || key === 'F') { setFocus(value => !value); return true } return false }}>
            {active && <SelectionCard analysis={analysis} item={active} plan={plan} truthLabel={truthOn ? TRUTH_NAME[activeTruth ?? 'correct'] ?? activeTruth : undefined}
              closable={!!selected && hover === null} close={() => setSelected(null)} />}
            {layers.heatmap && heatmap?.url && <div className="heatmap-legend"><span>0</span><span className="ramp" style={{ background: HEATMAP_GRADIENT }} /><span>{fixed(heatmap.maximum, 2)} vật/ô</span></div>}
          </WorkspaceViewer>
        </div>
        {!focus && batchId && images.length > 1 && <nav className="filmstrip" aria-label="Ảnh trong lô">
          {images.map((image, position) => <Link key={image.image_id} to={imagePath(image.image_id)} className="film" aria-label={`Ảnh ${position + 1}, ${decisionName[image.decision]}`} aria-current={position === index ? 'true' : undefined}>
            <img src={api.imageUrl(image.image_id)} alt="" loading="lazy" />
            <span style={{ background: DECISION_COLOR[image.decision] }} />
          </Link>)}
        </nav>}
      </section>

      {!focus && <aside className="inspector" aria-label="Kết quả phân tích">
        <section className="overview" aria-label="Tổng quan">
          <div className="overview-decision">
            <span className="decision-mark" style={{ background: DECISION_COLOR[choice.decision] }} />
            <h2 className="figure figure-m changed" key={choice.decision + target}>{decisionName[choice.decision]}</h2>
          </div>
          <p className="caption">{INSTRUCTIONS[choice.decision]}</p>
        </section>
        <AnnotationChecks analysis={analysis} kind={kind} setKind={filterChecks} plan={plan} selected={selected}
          pick={locateCheck} manual={choice.decision === 'manual_annotation'} truth={truth?.operations} />
        <ImageEstimate choice={choice} before={unreviewedRate} />
        <DecisionExplanation analysis={analysis} choice={choice} />
        {truthTarget && <TruthSummary choice={choice} result={truthTarget} />}
      </aside>}
    </div>
  </main>
}

// Placeholder for the heatmap hook while the analysis loads (hooks run before the early returns).
const EMPTY_ANALYSIS = { missing: { heatmap: { rows: 0, columns: 0, values: [], quantity: '' } } } as unknown as Parameters<typeof useHeatmap>[0]

function LayerButton({ on, label, swatch, toggle, disabled }: { on: boolean; label: string; swatch: React.ReactNode; toggle: () => void; disabled?: boolean }) {
  return <button type="button" className="layer" onClick={toggle} aria-pressed={on} disabled={disabled}>{swatch}<span>{label}</span></button>
}

function NavButton({ to, label, icon }: { to: string | null; label: string; icon: string }) {
  return to ? <Link className="icon-button" to={to} aria-label={label} title={label}><Icon name={icon} size={16} /></Link>
    : <button type="button" className="icon-button" disabled aria-label={label}><Icon name={icon} size={16} /></button>
}
