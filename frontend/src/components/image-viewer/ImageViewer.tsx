import { useEffect, useRef, useState, type CSSProperties, type PointerEvent } from 'react'
import { Box, Expand, Hand, ImageOff, Minus, Plus, RotateCcw, Tags } from 'lucide-react'
import { Button } from '../ui'
import type { Box as BoundingBox, ErrorKind, ImageResult } from '../../types/domain'
import { classLabel, errorLabel } from '../../utils/labels'
const modes = {
  'Original Image': 'Ảnh gốc',
  'YOLO Prediction': 'Nhãn AI',
  'Ground Truth': 'Nhãn chuẩn',
  'Error Analysis': 'Phân tích lỗi',
} as const
type Overlay = keyof typeof modes
const palette: Record<ErrorKind, string> = { correct: '#42e391', 'false positive': '#ff546c', localization: '#ffbc59', classification: '#c69aff', missing: '#60a5fa' }

export function ImageViewer({ image }: { image: ImageResult }) {
  const [mode, setMode] = useState<Overlay>('YOLO Prediction')
  const [showBoxes, setShowBoxes] = useState(true)
  const [labels, setLabels] = useState(false)
  const [confidence, setConfidence] = useState(false)
  const [category, setCategory] = useState('')
  const [zoom, setZoom] = useState(1)
  const [offset, setOffset] = useState({ x: 0, y: 0 })
  const [dragging, setDragging] = useState(false)
  const [failure, setFailure] = useState('')
  const [hoverBox, setHoverBox] = useState<BoundingBox>()
  const viewer = useRef<HTMLDivElement>(null), canvas = useRef<HTMLCanvasElement>(null)
  const layer = useRef<HTMLDivElement>(null)
  const drag = useRef<{ x: number; y: number; left: number; top: number } | null>(null)
  // Uploads have no ground truth; the API may still send empty arrays for them.
  const hasReference = image.source !== 'upload' && !image.id.startsWith('upload-')
  const available: Record<Overlay, boolean> = {
    'Original Image': true, 'YOLO Prediction': true,
    'Ground Truth': hasReference && image.groundTruth != null,
    'Error Analysis': hasReference && image.errors != null,
  }
  const source = mode === 'Ground Truth' ? image.groundTruth ?? [] : mode === 'Error Analysis' ? (image.errors ?? []).map(e => e.box) : image.predictions
  const categories = [...new Set(source.map(box => box.label))].sort()
  function movePointer(event: PointerEvent<HTMLDivElement>) {
    if (drag.current) {
      const bounds = event.currentTarget.getBoundingClientRect()
      const maxX = bounds.width * (zoom - 1) / 2, maxY = bounds.height * (zoom - 1) / 2
      setOffset({ x: Math.max(-maxX, Math.min(maxX, drag.current.left + event.clientX - drag.current.x)), y: Math.max(-maxY, Math.min(maxY, drag.current.top + event.clientY - drag.current.y)) })
      return
    }
    if (!showBoxes || mode === 'Original Image' || !layer.current || event.pointerType !== 'mouse') return
    const bounds = layer.current.getBoundingClientRect()
    const x = (event.clientX - bounds.left) / bounds.width * image.width
    const y = (event.clientY - bounds.top) / bounds.height * image.height
    let match: BoundingBox | undefined
    let smallest = Infinity
    for (const box of source) {
      if (category && box.label !== category) continue
      const [left, top, right, bottom] = box.xyxy
      const area = (right - left) * (bottom - top)
      if (x >= left && x <= right && y >= top && y <= bottom && area < smallest) {
        match = box
        smallest = area
      }
    }
    setHoverBox(match)
  }
  useEffect(() => {
    const context = canvas.current?.getContext('2d')
    if (!context) return
    context.clearRect(0, 0, image.width, image.height)
    if (mode === 'Original Image' || !showBoxes) return
    const draw = (box: BoundingBox, color: string, dashed = false) => {
      if (category && box.label !== category) return
      const [x, y, right, bottom] = box.xyxy
      context.strokeStyle = color
      context.lineWidth = Math.max(2, image.width / 540)
      context.setLineDash(dashed ? [7, 5] : [])
      context.strokeRect(x, y, right - x, bottom - y)
      const text = [labels ? classLabel(box.label) : '', confidence && box.confidence != null ? Math.round(box.confidence * 100) + '%' : ''].filter(Boolean).join(' ')
      if (!text) return
      const height = Math.max(17, image.width / 67)
      context.font = '600 ' + (height - 4) + 'px "Inter Variable", sans-serif'
      const textY = Math.max(0, y - height)
      context.fillStyle = color
      context.fillRect(x, textY, context.measureText(text).width + 8, height)
      context.fillStyle = '#07111e'
      context.textBaseline = 'middle'
      context.fillText(text, x + 4, textY + height / 2)
    }
    if (mode === 'Error Analysis') image.errors?.forEach(error => draw(error.box, palette[error.kind], error.kind === 'missing'))
    else (mode === 'Ground Truth' ? image.groundTruth : image.predictions)?.forEach(box => draw(box, mode === 'Ground Truth' ? '#42e391' : '#60a5fa'))
  }, [image, mode, category, showBoxes, labels, confidence])
  const reset = () => { setOffset({ x: 0, y: 0 }); setZoom(1) }
  function changeZoom(amount: number) {
    const next = Math.max(1, Math.min(4, zoom + amount))
    if (next === 1) reset()
    else setZoom(next)
  }
  async function fullscreen() {
    try {
      if (document.fullscreenElement) await document.exitFullscreen()
      else await viewer.current?.requestFullscreen()
    } catch { setFailure('Trình duyệt chưa hỗ trợ chế độ toàn màn hình.') }
  }
  return <section className="panel viewer" ref={viewer}>
    <div className="viewer-tabs" role="group" aria-label="Lớp hiển thị">{(Object.keys(modes) as Overlay[]).map(tab => <button key={tab} aria-pressed={mode === tab} title={!available[tab] ? 'Ảnh này chưa có nhãn chuẩn để đối chiếu' : tab === 'Ground Truth' || tab === 'Error Analysis' ? 'Lớp nhãn dùng để đối chiếu ngoại tuyến' : undefined} disabled={!available[tab]} onClick={() => { setMode(tab); setCategory(''); setHoverBox(undefined) }}>{modes[tab]}</button>)}</div>
    <div className={'image-stage' + (dragging ? ' dragging' : zoom > 1 ? ' zoomed' : '')} style={{ aspectRatio: image.width / image.height, '--image-ratio': image.width / image.height } as CSSProperties}
      onPointerDown={e => {
        if (zoom <= 1 || e.button !== 0) return
        drag.current = { x: e.clientX, y: e.clientY, left: offset.x, top: offset.y }
        e.currentTarget.setPointerCapture(e.pointerId)
        setHoverBox(undefined)
        setDragging(true)
      }}
      onPointerMove={movePointer}
      onPointerLeave={() => setHoverBox(undefined)}
      onLostPointerCapture={() => { drag.current = null; setDragging(false) }}>
      <div className="image-layer" ref={layer} style={{ transform: 'translate(' + offset.x + 'px,' + offset.y + 'px) scale(' + zoom + ')' }}>
        <img src={image.url} alt={'Cảnh giao thông ' + image.id} draggable={false} onError={() => setFailure('Không tải được ảnh.')} />
        <canvas width={image.width} height={image.height} ref={canvas} aria-label={modes[mode] + ' · khung đối tượng'} />
      </div>
      {failure && <span className="viewer-error" role="alert"><ImageOff size={15} />{failure}</span>}
      {hoverBox && showBoxes && <span className="box-hover">{classLabel(hoverBox.label)}{hoverBox.confidence != null && ' · ' + Math.round(hoverBox.confidence * 100) + '%'}</span>}
      {zoom > 1 && !hoverBox && <span className="pan-hint"><Hand size={14} /> Kéo để di chuyển</span>}
    </div>
    <div className="viewer-tools">
      <div><Button size="icon" variant="ghost" aria-label="Thu nhỏ" disabled={zoom <= 1} onClick={() => changeZoom(-.25)}><Minus size={16} /></Button><span className="zoom-value">{Math.round(zoom * 100)}%</span><Button size="icon" variant="ghost" aria-label="Phóng to" disabled={zoom >= 4} onClick={() => changeZoom(.25)}><Plus size={16} /></Button><Button size="icon" variant="ghost" aria-label="Đặt lại mức thu phóng" onClick={reset}><RotateCcw size={15} /></Button><Button size="icon" variant="ghost" aria-label="Bật hoặc tắt toàn màn hình" onClick={fullscreen}><Expand size={16} /></Button></div>
      <div>
        <button className="tool-toggle" disabled={mode === 'Original Image'} aria-pressed={showBoxes} onClick={() => setShowBoxes(!showBoxes)}><Box size={15} /> Khung</button>
        <button className="tool-toggle" disabled={mode === 'Original Image'} aria-pressed={labels} onClick={() => setLabels(!labels)}><Tags size={15} /> Nhãn</button>
        <button className="tool-toggle" disabled={mode === 'Original Image' || mode === 'Ground Truth'} aria-pressed={confidence} onClick={() => setConfidence(!confidence)}>Độ tin cậy</button>
        <select value={category} onChange={e => { setCategory(e.target.value); setHoverBox(undefined) }} aria-label="Lọc khung theo loại đối tượng" disabled={mode === 'Original Image'}><option value="">Mọi loại</option>{categories.map(item => <option key={item} value={item}>{classLabel(item)}</option>)}</select>
      </div>
    </div>
    {mode === 'Error Analysis' && <div className="error-legend"><span>Đối chiếu với GT</span>{(Object.keys(palette) as ErrorKind[]).map(kind => <span key={kind}><i style={{ borderColor: palette[kind], borderStyle: kind === 'missing' ? 'dashed' : 'solid' }} />{errorLabel[kind]}</span>)}</div>}
    {mode === 'Ground Truth' && <div className="error-legend">Đánh giá ngoại tuyến · Nhãn chuẩn BDD100K</div>}
    {!hasReference && <div className="error-legend">Ảnh tải lên chưa có nhãn chuẩn nên chưa thể đánh dấu lỗi trên từng khung.</div>}
  </section>
}
