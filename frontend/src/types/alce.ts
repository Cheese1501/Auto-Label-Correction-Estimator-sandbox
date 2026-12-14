export type RouteDecision = 'ACCEPT' | 'CORRECTION' | 'MANUAL'

export type EffortBand = 'LOW' | 'MEDIUM' | 'HIGH'

export interface HealthResponse {
  status: string
  model_version?: string | null
  detector_version?: string | null
  uses_dinov3?: boolean
  experiment_version?: string | null
  web_extensions?: boolean
  public_demo?: boolean
  cvat?: 'Disabled' | 'Configured' | 'Unavailable' | 'LocalPackage' | string
}

export interface PrelabelBox {
  class_name: string
  confidence: number | null
  box_xyxy: [number, number, number, number]
}

export interface ExpectedErrors {
  add: number | null
  delete: number | null
  resize: number | null
  relabel: number | null
}

export interface PredictResponse {
  image_id: string
  quality_score: number | null
  n_predictions: number | null
  expected_errors: ExpectedErrors | null
  expected_operations: number | null
  estimated_gt_count: number | null
  proxy_correction_seconds: number | null
  proxy_manual_seconds: number | null
  proxy_delta_seconds: number | null
  proxy_delta_interval_90: [number | null, number | null] | null
  p_bad: number | null
  p_critical_miss: number | null
  effort_index: number | null
  ood_score: number | null
  route: RouteDecision
  reason: string | null
  cost_profile: string | null
  model_version: string | null
  detector_version: string | null
  prelabels: PrelabelBox[] | null
  timings_ms: Record<string, number | null> | null
  disclaimer: string | null
  web_id: string | null
  level: 'EASY' | 'MEDIUM' | 'HARD' | null
  level_source: string | null
}

export interface DemoPolicy {
  variant: string
  locked_at: string
  accept_enabled: boolean
  critical_miss_probability_maximum: number
  bad_probability_maximum: number
  effort_accept_maximum: number
  effort_manual_minimum: number
  effort_level_cuts: {
    low_maximum: number
    medium_maximum: number
  }
}

export interface DemoSample {
  image_id: string
  caption: string
  url: string
}

export interface DemoSamplesResponse {
  samples: DemoSample[]
}

export interface CvatTaskInfo {
  status: string
  taskId?: number | string | null
  jobId?: number | string | null
  url?: string | null
  jobState?: string | null
  workflowStatus?: string | null
}

export interface AnalyzedImage {
  prediction: PredictResponse
  imageUrl: string
  assetUrl: string | null
  width: number
  height: number
  fileName: string
  sourceKind: 'upload' | 'sample'
  file?: File
}
