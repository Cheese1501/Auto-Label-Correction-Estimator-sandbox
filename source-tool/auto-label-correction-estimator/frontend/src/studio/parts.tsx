// Domain pieces shared by several pages: decision badge, decision mix, image thumbnail.
import { useState } from 'react'
import { api } from './api'
import { decisionName, fixed } from './format'
import { DECISION_COLOR, DECISION_ORDER, Mark } from './kit'
import type { Decision } from './types'

export function DecisionBadge({ decision }: { decision: Decision }) {
  return <span className="decision"><Mark color={DECISION_COLOR[decision]} />{decisionName[decision]}</span>
}

/** Stacked bar and legend of a decision split; counts or shares. */
export function DecisionMix({ counts, total, legend = true, unit = 'ảnh', shares }: {
  counts: Partial<Record<Decision, number>>; total?: number; legend?: boolean; unit?: string; shares?: boolean
}) {
  const sum = total ?? DECISION_ORDER.reduce((value, decision) => value + (counts[decision] ?? 0), 0)
  const label = DECISION_ORDER.filter(decision => counts[decision]).map(decision => `${decisionName[decision]} ${shares ? fixed((counts[decision] ?? 0) * 100) + '%' : counts[decision]}`).join(', ')
  return <div className="mix">
    <div className="stack" role="img" aria-label={label}>
      {DECISION_ORDER.map(decision => <span key={decision} style={{ flexGrow: counts[decision] ?? 0, background: DECISION_COLOR[decision] }} />)}
    </div>
    {legend && <ul className="mix-legend">
      {DECISION_ORDER.filter(decision => (counts[decision] ?? 0) > 0).map(decision => <li key={decision}>
        <DecisionBadge decision={decision} />
        <span className="mix-value">{shares ? `${fixed((counts[decision] ?? 0) * 100)}%` : counts[decision]}
          {!shares && sum > 0 && <span className="faint"> {unit}</span>}</span>
      </li>)}
    </ul>}
  </div>
}

/** 16:9 thumbnail that fades in once loaded and keeps its box while loading. */
export function Thumb({ imageId, width = 96 }: { imageId: string; width?: number | string }) {
  const [loaded, setLoaded] = useState(false)
  return <span className="thumb" style={{ width }}>
    <img src={api.imageUrl(imageId)} alt="" loading="lazy" decoding="async" onLoad={() => setLoaded(true)} style={{ opacity: loaded ? 1 : 0 }} />
  </span>
}
