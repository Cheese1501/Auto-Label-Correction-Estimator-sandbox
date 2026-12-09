import { request } from './api'
import type { MetricRow } from '../types/domain'

export type BinaryRoute = 'AI_ASSISTED' | 'MANUAL'
type Regression = { mae: number; rmse: number; spearman: number | null }
type RouteCounts = Record<BinaryRoute, number>
export type EvaluationRow = {
  count: number; mean_cost: number; total_regret: number; mean_regret: number
  savings_vs_manual: number; additional_savings: number; balanced_accuracy: number
  accuracy: number; macro_f1: number; confusion: number[][]
  distribution: RouteCounts; oracle_distribution: RouteCounts
  precision: Record<BinaryRoute, number | null>; recall: Record<BinaryRoute, number | null>
  estimation?: { assisted?: Regression; manual?: Regression; gap?: Regression; quality_mae?: number; operation_mae?: Record<string, number> }
}
export type Evaluation = {
  experiment_version: 'v3'; model_version: string; split: string; cost_profile: string
  methods: Record<string, EvaluationRow>
  sensitivity: (EvaluationRow & { profile: string; agreement_with_default: number })[]
  interval: {
    coverage: number; nominal_coverage: number; mean_width: number; crosses_zero: number
    subgroups: Record<string, { count: number; coverage: number | null }>
  }
  paired_assisted_mae: Record<string, { delta: number; ci95: [number, number] }>
}
export const methodLabels: Record<string, string> = {
  proposed: 'ALCE', oracle: 'Tối ưu theo nhãn chuẩn',
  always_manual: 'Luôn gán từ đầu', always_assisted: 'Luôn dùng AI hỗ trợ',
  confidence: 'Theo độ tin cậy YOLO', object_count: 'Theo số khung YOLO',
  B4_direct: 'Ước tính hai chi phí riêng', B5_operation: 'YOLO + thống kê ảnh',
  B6_dinov3_global: 'YOLO + thống kê ảnh + DINOv3 toàn ảnh',
  B7_dinov3_dense: 'YOLO + thống kê ảnh + DINOv3 toàn ảnh và vùng',
  C_direct_gap: 'Ước tính trực tiếp chênh lệch', D_cost_classifier: 'Phân loại theo chi phí',
  E_hybrid_gap: 'Kết hợp dự đoán thao tác và chênh lệch',
  image_statistics_only: 'Chỉ thống kê ảnh', yolo_only: 'Chỉ YOLO',
  dinov3_only: 'Chỉ DINOv3', yolo_dinov3_global: 'YOLO + DINOv3 toàn ảnh',
  yolo_dinov3_dense: 'YOLO + DINOv3 theo vùng',
}
export const profileLabels: Record<string, string> = { base_v1: 'Chuẩn', fast: 'Nhanh', careful: 'Kỹ' }
export const evaluation = async () => {
  const report = await request<Evaluation>('/metrics?split=final_test')
  if (report.experiment_version !== 'v3') throw new Error('FastAPI đang phục vụ kết quả cũ. Hãy khởi động máy chủ ALCE V3.')
  return report
}
export function chartRow(method: string, row: EvaluationRow): MetricRow {
  return {
    method, label: methodLabels[method] ?? method, count: row.count, cost: row.mean_cost,
    saved: row.savings_vs_manual, additional: row.additional_savings, accuracy: row.accuracy,
    risk: null, coverage: null, jev: null, regret: row.mean_regret,
    costMae: row.estimation?.assisted?.mae ?? null, qualityMae: row.estimation?.quality_mae ?? null,
    opMae: null, latency: null, matrix: row.confusion,
    shares: [row.distribution.AI_ASSISTED / row.count, row.distribution.MANUAL / row.count],
  }
}
