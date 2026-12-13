import { ChevronDown } from 'lucide-react'
import { ImageViewer } from '../../components/image-viewer/ImageViewer'
import { EffortDetails, Metadata, OperationsPanel, QualityPanel } from '../../components/score-card/AnalysisMetrics'
import { CvatPanel, DecisionTechnical, JevPanel, Recommendation, Trace } from '../../components/decision-card/Decision'
import { useJevAccess, type JevAccess } from '../../components/decision-card/ManualJevPanel'
import type { ImageResult } from '../../types/domain'

// Desktop: image (about 60%) on the left, recommendation and CVAT on the right.
// Mobile: recommendation first, then the image, the two metric groups and CVAT.
// The recommendation comes first in the DOM so keyboard and screen reader order match mobile.
// `jev` lets the mockup gallery simulate Jev; the live page uses the server configuration.
export function AnalysisLayout({ image, jev }: { image: ImageResult; jev?: JevAccess }) {
  const serverJev = useJevAccess()
  const access = jev ?? serverJev
  return <div className="analysis-layout">
    <div className="analysis-side">
      <Recommendation image={image} jev={access} key={image.id} />
      <CvatPanel image={image} key={image.id + '-cvat'} />
    </div>
    <div className="analysis-main">
      <ImageViewer image={image} key={image.id} />
      <div className="analysis-metrics">
        <QualityPanel image={image} />
        <OperationsPanel image={image} key={image.id + '-ops'} />
      </div>
    </div>
    <details className="panel result-disclosure technical-details" key={image.id + '-technical'}>
      <summary>Chi tiết kỹ thuật<ChevronDown size={16} aria-hidden="true" /></summary>
      <div className="technical-grid">
        <DecisionTechnical image={image} />
        <EffortDetails image={image} />
        <Metadata image={image} />
        <Trace image={image} />
      </div>
      <JevPanel image={image} />
    </details>
  </div>
}
