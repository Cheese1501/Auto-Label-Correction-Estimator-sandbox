import type { CSSProperties, ReactNode } from 'react'
import { fixed, isValidNumber } from '../../format'

type Series = { label: string; color: string }
type ColumnGroup = { label: string; values: number[]; selected?: boolean }
type PairRow = { label: string; before: number | null; after: number | null; detail?: string }

export function ChartCard({ title, caption, children }: { title: string; caption?: string; children: ReactNode }) {
  return <figure className="research-card">
    <figcaption className="chart-heading">
      <h3>{title}</h3>
      {caption && <p className="small">{caption}</p>}
    </figcaption>
    {children}
  </figure>
}

export function Columns({ groups, series, ticks, format, valueFormat = format, label }: {
  groups: ColumnGroup[]; series: Series[]; ticks: number[]; format: (value: number) => string;
  valueFormat?: (value: number) => string; label: string
}) {
  const minimum = ticks[0], maximum = ticks[ticks.length - 1]
  const position = (value: number) => (value - minimum) / (maximum - minimum) * 100
  const baseline = position(0)
  return <div className="column-chart">
    <div className={`column-scroll${series.length > 1 ? ' is-grouped' : ''}`} role="region" aria-label={label} tabIndex={series.length > 1 ? 0 : undefined}>
      <div className="column-grid" style={{ '--groups': groups.length } as CSSProperties}>
        <div className="column-axis" aria-hidden="true">
          {ticks.map(tick => <span key={tick} style={{ bottom: `${position(tick)}%` }}>{format(tick)}</span>)}
        </div>
        <div className="column-guides" aria-hidden="true">
          {ticks.map(tick => <span key={tick} style={{ bottom: `${position(tick)}%` }} />)}
        </div>
        {groups.map((group, index) => <div className={`column-group${group.selected ? ' is-current' : ''}`} key={group.label} style={{ gridColumn: index + 2 }}>
          <div className="column-values">
            {series.map((entry, index) => {
              const value = group.values[index], valid = isValidNumber(value)
              const end = valid ? position(value) : baseline
              return <div key={entry.label} className="column-slot">
                <span className="column-bar" style={{ background: entry.color, bottom: `${Math.min(end, baseline)}%`, height: `${Math.abs(end - baseline)}%` }} aria-hidden="true" />
                <span className={`column-value${value < 0 ? ' below-zero' : ''}`} style={{ bottom: `${end}%` }}>
                  <span className="sr-only">{group.label}, {entry.label}: </span>{valid ? valueFormat(value) : '—'}
                </span>
              </div>
            })}
          </div>
          <span className="column-label">{group.label}</span>
        </div>)}
      </div>
    </div>
    {series.length > 1 && <div className="research-legend">{series.map(entry =>
      <span key={entry.label}><i style={{ background: entry.color }} />{entry.label}</span>
    )}</div>}
  </div>
}

/** A shared horizontal scale plus exact values, available without hover. */
export function Dumbbell({ rows, scale, format, beforeLabel, afterLabel, label }: {
  rows: PairRow[]; scale: number; format: (value: number | null) => string;
  beforeLabel: string; afterLabel: string; label: string
}) {
  return <table className="dashboard-table dumbbell-table" aria-label={label}>
    <thead><tr>
      <th scope="col">{label}</th>
      <td className="dumbbell-axis" aria-hidden="true"><span>{format(0)}</span><span>{format(scale / 2)}</span><span>{format(scale)}</span></td>
      <th scope="col"><i className="pair-key before" />{beforeLabel}</th>
      <th scope="col"><i className="pair-key after" />{afterLabel}</th>
    </tr></thead>
    <tbody>{rows.map(({ label: name, detail, before, after }) =>
      <tr key={name}>
        <th scope="row">{name}{detail && <span className="sample-count"> {detail}</span>}</th>
        <td aria-hidden="true"><div className="dumbbell-track">
          {isValidNumber(before) && isValidNumber(after) && <span className="dumbbell-link" style={{
            left: `${Math.min(before, after) / scale * 100}%`, width: `${Math.abs(after - before) / scale * 100}%`,
          }} />}
          {isValidNumber(before) && <span className="pair-key before pair-dot" style={{ left: `${before / scale * 100}%` }} />}
          {isValidNumber(after) && <span className="pair-key after pair-dot" style={{ left: `${after / scale * 100}%` }} />}
        </div></td>
        <td>{format(before)}</td>
        <td className="compare-result">{format(after)}</td>
      </tr>
    )}</tbody>
  </table>
}

/** Counts stay in the orientation supplied by the frozen Effort Score evidence. */
export function Density({ counts, edges }: { counts: number[][]; edges: number[] }) {
  const maxCount = Math.max(1, ...counts.flat()), columns = counts[0]?.length ?? 0
  const low = edges[0], high = edges[edges.length - 1]
  const ticks = [0, 0.5, 1]
  return <div className="density" role="img" aria-label="Mật độ Effort Score dự đoán theo trục ngang và tham chiếu theo trục dọc">
    <span className="density-y">Tham chiếu</span>
    <div className="density-plot">
      <div className="density-grid" style={{ gridTemplateColumns: `repeat(${columns}, minmax(0, 1fr))` }}>
        {[...counts].reverse().map((row, rowIndex) => row.map((count, column) =>
          <span key={`${rowIndex}-${column}`} style={{ background: count ? `color-mix(in srgb, var(--accent) ${100 * (0.12 + 0.88 * Math.sqrt(count / maxCount))}%, transparent)` : 'var(--sunken)' }} />
        ))}
      </div>
      <span className="density-diagonal" aria-hidden="true" />
      {ticks.map(tick => <span key={tick}>
        <span className="density-tick x" style={{ left: `${tick * 100}%` }}>{fixed(low + tick * (high - low), 2)}</span>
        <span className="density-tick y" style={{ bottom: `${tick * 100}%` }}>{fixed(low + tick * (high - low), 2)}</span>
      </span>)}
    </div>
    <span className="density-x">Dự đoán</span>
  </div>
}
