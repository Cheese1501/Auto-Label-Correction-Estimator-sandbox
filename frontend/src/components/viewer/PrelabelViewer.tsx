import { useMemo, useState, type CSSProperties } from 'react'
import { Box, Eye, EyeOff, Tags } from 'lucide-react'
import type { PrelabelBox } from '../../types/alce'
import { useRedact } from '../../hooks/redact'
import { formatPercent, getClassStyle, isFiniteNumber } from '../../utils/format'
import { Badge } from '../ui'

interface PrelabelViewerProps {
  imageUrl: string
  fallbackUrl?: string | null
  width: number
  height: number
  title: string
  prelabels: PrelabelBox[]
}

export function PrelabelViewer({
  imageUrl,
  fallbackUrl,
  width,
  height,
  title,
  prelabels,
}: PrelabelViewerProps) {
  const { redacted } = useRedact()
  const [showBoxes, setShowBoxes] = useState(true)
  const [showLabels, setShowLabels] = useState(true)
  const [activeClass, setActiveClass] = useState<string>('')
  const [hoveredIndex, setHoveredIndex] = useState<number | null>(null)
  const [src, setSrc] = useState(imageUrl)

  const safeWidth = width > 0 ? width : 1280
  const safeHeight = height > 0 ? height : 720
  const aspectRatio = safeWidth / safeHeight

  const classCounts = useMemo(() => {
    const map = new Map<string, number>()
    for (const box of prelabels) {
      map.set(box.class_name, (map.get(box.class_name) ?? 0) + 1)
    }
    return [...map.entries()].sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
  }, [prelabels])

  const visibleBoxes = useMemo(() => {
    return prelabels
      .map((box, index) => ({ box, index }))
      .filter(({ box }) => !activeClass || box.class_name === activeClass)
  }, [prelabels, activeClass])

  const hoveredBox = hoveredIndex != null ? prelabels[hoveredIndex] ?? null : null

  return (
    <section className="card viewer-card" aria-label="Ảnh và khung nhãn sơ bộ YOLO">
      <div className="viewer-header">
        <div className="viewer-title-group">
          <strong className="viewer-title" title={title}>
            {title}
          </strong>
          <span className="viewer-dims">
            {safeWidth} × {safeHeight} px · {prelabels.length} khung YOLO
          </span>
        </div>

        <div className="viewer-controls">
          <button
            type="button"
            className="toggle-pill"
            aria-pressed={showBoxes}
            onClick={() => setShowBoxes(prev => !prev)}
          >
            <Box size={14} aria-hidden="true" />
            <span>Hiện khung</span>
          </button>

          <button
            type="button"
            className="toggle-pill"
            disabled={!showBoxes}
            aria-pressed={showBoxes && showLabels}
            onClick={() => setShowLabels(prev => !prev)}
          >
            <Tags size={14} aria-hidden="true" />
            <span>Hiện nhãn</span>
          </button>
        </div>
      </div>

      <div className="viewer-stage-wrap">
        <div
          className="viewer-stage"
          style={
            {
              aspectRatio: `${safeWidth} / ${safeHeight}`,
              '--stage-ratio': String(aspectRatio),
            } as CSSProperties
          }
        >
          {redacted ? (
            <div
              className="redacted-surface"
              role="img"
              aria-label={`Ảnh gốc đã được ẩn theo chế độ chụp màn hình (${safeWidth} × ${safeHeight} px)`}
            >
              <span className="redacted-watermark">
                <EyeOff size={15} aria-hidden="true" />
                Ảnh gốc đã ẩn (?redact=1) — giữ nguyên toàn bộ khung và số liệu
              </span>
            </div>
          ) : (
            <img
              src={src}
              alt={`Ảnh phân tích: ${title}`}
              className="viewer-image"
              draggable={false}
              onError={() => {
                if (fallbackUrl && src !== fallbackUrl) setSrc(fallbackUrl)
              }}
            />
          )}

          {showBoxes && (
            <div className="viewer-overlay" aria-label="Lớp khung nhãn sơ bộ">
              {visibleBoxes.map(({ box, index }) => {
                const [rawX1, rawY1, rawX2, rawY2] = box.box_xyxy
                const x1 = Math.max(0, Math.min(safeWidth, rawX1))
                const y1 = Math.max(0, Math.min(safeHeight, rawY1))
                const x2 = Math.max(x1, Math.min(safeWidth, rawX2))
                const y2 = Math.max(y1, Math.min(safeHeight, rawY2))

                const leftPct = (x1 / safeWidth) * 100
                const topPct = (y1 / safeHeight) * 100
                const widthPct = ((x2 - x1) / safeWidth) * 100
                const heightPct = ((y2 - y1) / safeHeight) * 100
                const style = getClassStyle(box.class_name)
                const isHovered = hoveredIndex === index
                const chipInside = topPct < 6

                return (
                  <div
                    key={`${index}-${box.class_name}-${x1}-${y1}`}
                    className={`bbox${isHovered ? ' is-hovered' : ''}${hoveredIndex != null && !isHovered ? ' is-dimmed' : ''}`}
                    style={
                      {
                        left: `${leftPct}%`,
                        top: `${topPct}%`,
                        width: `${widthPct}%`,
                        height: `${heightPct}%`,
                        '--box-color': style.color,
                        '--box-ink': style.textColor,
                      } as CSSProperties
                    }
                    onMouseEnter={() => setHoveredIndex(index)}
                    onMouseLeave={() => setHoveredIndex(null)}
                  >
                    {showLabels && (
                      <span className={`bbox-chip${chipInside ? ' is-inside' : ''}`}>
                        <span>{style.label}</span>
                        {isFiniteNumber(box.confidence) && (
                          <strong>{Math.round(box.confidence * 100)}%</strong>
                        )}
                      </span>
                    )}
                  </div>
                )
              })}
            </div>
          )}

          {hoveredBox && showBoxes && (
            <div className="viewer-hover-pill" role="status">
              <i style={{ background: getClassStyle(hoveredBox.class_name).color }} />
              <strong>{getClassStyle(hoveredBox.class_name).label}</strong>
              <span className="mono">({hoveredBox.class_name})</span>
              {isFiniteNumber(hoveredBox.confidence) && (
                <span>· Độ tự tin {formatPercent(hoveredBox.confidence, 0)}</span>
              )}
            </div>
          )}
        </div>
      </div>

      <div className="viewer-footer">
        {classCounts.length > 0 ? (
          <div className="class-filter-bar" role="group" aria-label="Lọc theo lớp đối tượng">
            <button
              type="button"
              className={`class-chip${activeClass === '' ? ' is-active' : ''}`}
              onClick={() => setActiveClass('')}
            >
              <Eye size={13} aria-hidden="true" />
              Tất cả ({prelabels.length})
            </button>
            {classCounts.map(([cls, count]) => {
              const clsStyle = getClassStyle(cls)
              const active = activeClass === cls
              return (
                <button
                  key={cls}
                  type="button"
                  className={`class-chip${active ? ' is-active' : ''}`}
                  onClick={() => setActiveClass(prev => (prev === cls ? '' : cls))}
                >
                  <i style={{ background: clsStyle.color }} aria-hidden="true" />
                  <span>{clsStyle.label}</span>
                  <small>{count}</small>
                </button>
              )
            })}
          </div>
        ) : (
          <div className="viewer-empty-note">
            <Badge tone="neutral">Không có khung YOLO</Badge>
            <span>Mô hình phát hiện không tìm thấy vật thể nào trong ảnh này.</span>
          </div>
        )}
      </div>
    </section>
  )
}
