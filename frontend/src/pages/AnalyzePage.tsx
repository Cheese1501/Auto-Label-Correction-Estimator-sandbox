import { useEffect, useRef, useState, type DragEvent } from 'react'
import { Link } from 'react-router-dom'
import { useMutation, useQuery } from '@tanstack/react-query'
import {
  AlertCircle,
  Check,
  ChevronDown,
  Clock,
  Cpu,
  Download,
  ExternalLink,
  EyeOff,
  ImageUp,
  Info,
  LoaderCircle,
  PenLine,
  Plug,
  RotateCw,
  ShieldAlert,
  ShieldCheck,
  TriangleAlert,
  Upload,
  Wrench,
} from 'lucide-react'
import { alceApi, DEFAULT_POLICY, toApiUrl, triggerBlobDownload } from '../services/api'
import type { AnalyzedImage, CvatTaskInfo, DemoPolicy, DemoSample, PredictResponse } from '../types/alce'
import { useRedact } from '../hooks/redact'
import {
  EFFORT_BAND_META,
  ROUTE_META,
  explainReason,
  formatCompactNumber,
  formatCostProfile,
  formatMs,
  formatNumber,
  formatPercent,
  formatSeconds,
  formatSignedSeconds,
  formatTimingLabel,
  getAcceptBlockReasons,
  getClassStyle,
  getEffortBand,
  isFiniteNumber,
} from '../utils/format'
import { Badge, Button, Card, PageHeader } from '../components/ui'
import { PrelabelViewer } from '../components/viewer/PrelabelViewer'

function DecisionCard({
  prediction,
  policy,
}: {
  prediction: PredictResponse
  policy: DemoPolicy
}) {
  const meta = ROUTE_META[prediction.route] ?? ROUTE_META.CORRECTION
  const RouteIcon =
    prediction.route === 'ACCEPT'
      ? ShieldCheck
      : prediction.route === 'CORRECTION'
        ? Wrench
        : PenLine

  const blockReasons =
    prediction.route !== 'ACCEPT' ? getAcceptBlockReasons(prediction, policy) : []

  const highEffortTriggered =
    prediction.route === 'MANUAL' &&
    isFiniteNumber(prediction.effort_index) &&
    prediction.effort_index >= policy.effort_manual_minimum

  return (
    <section
      className={`card decision-card tone-${meta.tone}`}
      aria-labelledby="decision-route-title"
    >
      <div className="decision-top">
        <span className="decision-eyebrow">Quyết định phân luồng</span>
        <Badge tone={meta.tone}>{prediction.route}</Badge>
      </div>

      <h2 id="decision-route-title" className="decision-title">
        <RouteIcon size={24} aria-hidden="true" />
        <span>{meta.title}</span>
      </h2>

      <p className="decision-reason">{explainReason(prediction.reason, prediction.route)}</p>
      <p className="decision-action-hint">{meta.summary}</p>

      {highEffortTriggered && (
        <div className="decision-note">
          <TriangleAlert size={15} aria-hidden="true" />
          <span>
            Khối lượng chỉnh sửa E = {formatNumber(prediction.effort_index, 2)} đạt từ ngưỡng{' '}
            {formatNumber(policy.effort_manual_minimum, 2)} trở lên nên chính sách chuyển thẳng sang
            Gán từ đầu.
          </span>
        </div>
      )}

      {prediction.route !== 'ACCEPT' && (
        <div className="why-not-accept">
          <div className="why-not-accept-head">
            <ShieldAlert size={15} aria-hidden="true" />
            <strong>Vì sao không duyệt nhanh</strong>
          </div>
          <ul>
            {blockReasons.map(item => (
              <li key={item.key}>
                <strong>{item.title}:</strong> {item.detail}
              </li>
            ))}
          </ul>
        </div>
      )}
    </section>
  )
}

function RiskAndEffortMeters({
  prediction,
  policy,
}: {
  prediction: PredictResponse
  policy: DemoPolicy
}) {
  const pBad = prediction.p_bad
  const pCrit = prediction.p_critical_miss
  const effort = prediction.effort_index

  const badExceeds = isFiniteNumber(pBad) && pBad > policy.bad_probability_maximum
  const critExceeds = isFiniteNumber(pCrit) && pCrit > policy.critical_miss_probability_maximum
  const effortBand = getEffortBand(effort, policy)
  const effortMeta = effortBand ? EFFORT_BAND_META[effortBand] : null

  const lowCutPct = Math.max(0, Math.min(100, policy.effort_level_cuts.low_maximum * 100))
  const medCutPct = Math.max(lowCutPct, Math.min(100, policy.effort_level_cuts.medium_maximum * 100))
  const critMarkerPct = Math.max(
    0,
    Math.min(100, policy.critical_miss_probability_maximum * 100),
  )

  return (
    <section className="meters-grid" aria-label="Ba thước đo rủi ro và khối lượng sửa">
      <div className="card meter-card">
        <div className="meter-head">
          <span className="meter-label">Khả năng nhãn có lỗi đáng kể</span>
          <Badge tone={badExceeds ? 'amber' : 'green'}>
            {isFiniteNumber(pBad)
              ? badExceeds
                ? `Vượt ngưỡng ${formatPercent(policy.bad_probability_maximum, 0)}`
                : 'Rất thấp'
              : 'Chưa có'}
          </Badge>
        </div>
        <div className="meter-value-row">
          <strong className="meter-value">{formatPercent(pBad, 1)}</strong>
          <span className="meter-code mono">p_bad</span>
        </div>
        <div className="meter-track" aria-hidden="true">
          <div
            className={`meter-fill tone-${badExceeds ? 'amber' : 'green'}`}
            style={{ width: `${isFiniteNumber(pBad) ? Math.min(100, Math.max(0, pBad * 100)) : 0}%` }}
          />
          <span
            className="meter-marker"
            style={{ left: `${Math.max(1, policy.bad_probability_maximum * 100)}%` }}
            title={`Ngưỡng duyệt nhanh: ${formatPercent(policy.bad_probability_maximum, 0)}`}
          />
        </div>
        <p className="meter-caption">
          Xác suất ảnh có ít nhất một lỗi đáng kể cần sửa. Ngưỡng duyệt nhanh cho phép tối đa{' '}
          <strong>{formatPercent(policy.bad_probability_maximum, 0)}</strong>.
        </p>
      </div>

      <div className="card meter-card">
        <div className="meter-head">
          <span className="meter-label">Khả năng sót hoặc nhầm người</span>
          <Badge tone={critExceeds ? 'red' : 'green'}>
            {isFiniteNumber(pCrit)
              ? critExceeds
                ? `Chặn duyệt nhanh (>${formatPercent(policy.critical_miss_probability_maximum, 0)})`
                : `Dưới ngưỡng ${formatPercent(policy.critical_miss_probability_maximum, 0)}`
              : 'Chưa có'}
          </Badge>
        </div>
        <div className="meter-value-row">
          <strong className="meter-value">{formatPercent(pCrit, 1)}</strong>
          <span className="meter-code mono">p_critical_miss</span>
        </div>
        <div className="meter-track meter-track-marked" aria-hidden="true">
          <div
            className={`meter-fill tone-${critExceeds ? 'red' : 'green'}`}
            style={{ width: `${isFiniteNumber(pCrit) ? Math.min(100, Math.max(0, pCrit * 100)) : 0}%` }}
          />
          <span
            className="meter-marker meter-marker-strong"
            style={{ left: `${critMarkerPct}%` }}
            title={`Ngưỡng chặn Duyệt nhanh: ${formatPercent(policy.critical_miss_probability_maximum, 0)}`}
          />
        </div>
        <div className="meter-axis">
          <span>0%</span>
          <span className="meter-axis-threshold" style={{ left: `${critMarkerPct}%` }}>
            Chặn {formatPercent(policy.critical_miss_probability_maximum, 0)}
          </span>
          <span>100%</span>
        </div>
        <p className="meter-caption">
          Nguy cơ bỏ sót hoặc nhận nhầm người đi bộ / người đi xe — lỗi an toàn quan trọng nhất.
        </p>
      </div>

      <div className="card meter-card">
        <div className="meter-head">
          <span className="meter-label">Khối lượng chỉnh sửa</span>
          {effortMeta ? (
            <Badge tone={effortMeta.tone}>Mức {effortMeta.label}</Badge>
          ) : (
            <Badge tone="neutral">Chưa có</Badge>
          )}
        </div>
        <div className="meter-value-row">
          <strong className="meter-value">{formatNumber(effort, 2)}</strong>
          <span className="meter-code mono">E ∈ [0, 1]</span>
        </div>
        <div className="effort-band-track" aria-hidden="true">
          <span className="effort-band effort-band-low" style={{ width: `${lowCutPct}%` }} />
          <span
            className="effort-band effort-band-medium"
            style={{ width: `${medCutPct - lowCutPct}%` }}
          />
          <span
            className="effort-band effort-band-high"
            style={{ width: `${100 - medCutPct}%` }}
          />
          {isFiniteNumber(effort) && (
            <i
              className="effort-needle"
              style={{ left: `${Math.min(100, Math.max(0, effort * 100))}%` }}
            />
          )}
        </div>
        <div className="effort-band-legend">
          <span>
            <i className="dot-green" /> Ít ≤ {formatNumber(policy.effort_level_cuts.low_maximum, 2)}
          </span>
          <span>
            <i className="dot-amber" /> Vừa ≤ {formatNumber(policy.effort_level_cuts.medium_maximum, 2)}
          </span>
          <span>
            <i className="dot-red" /> Nhiều &gt; {formatNumber(policy.effort_level_cuts.medium_maximum, 2)}
          </span>
        </div>
        <p className="meter-caption">
          {effortMeta
            ? `${effortMeta.hint}. 0 là không cần sửa, 1 là phải vẽ lại toàn bộ.`
            : '0 là không cần sửa gì, 1 là phải vẽ lại toàn bộ ảnh.'}
        </p>
      </div>
    </section>
  )
}

function CostComparisonCard({ prediction }: { prediction: PredictResponse }) {
  const correction = prediction.proxy_correction_seconds
  const manual = prediction.proxy_manual_seconds
  const delta = isFiniteNumber(prediction.proxy_delta_seconds)
    ? prediction.proxy_delta_seconds
    : isFiniteNumber(correction) && isFiniteNumber(manual)
      ? manual - correction
      : null

  const savingShare =
    isFiniteNumber(manual) && manual > 0 && isFiniteNumber(delta) ? delta / manual : null

  const intervalRaw = prediction.proxy_delta_interval_90
  const intervalBounds: [number, number] | null =
    Array.isArray(intervalRaw) &&
    isFiniteNumber(intervalRaw[0]) &&
    isFiniteNumber(intervalRaw[1])
      ? [Math.min(intervalRaw[0], intervalRaw[1]), Math.max(intervalRaw[0], intervalRaw[1])]
      : null
  const intervalLow = intervalBounds ? intervalBounds[0] : null
  const intervalHigh = intervalBounds ? intervalBounds[1] : null
  const crossesZero =
    intervalBounds !== null && intervalBounds[0] <= 0 && intervalBounds[1] >= 0

  const maxSec = Math.max(
    isFiniteNumber(correction) ? correction : 0,
    isFiniteNumber(manual) ? manual : 0,
    1,
  )

  return (
    <Card
      title="So sánh thời gian ước tính"
      subtitle="Giây mô phỏng từ mô hình chi phí — không phải thời gian đo trên người thật"
      aside={
        <Badge tone="neutral">
          <Clock size={12} aria-hidden="true" /> Thời gian mô phỏng
        </Badge>
      }
    >
      <div className="cost-card-body">
        <div className="cost-bars-list">
          <div className={`cost-bar-item${prediction.route === 'CORRECTION' ? ' is-selected' : ''}`}>
            <div className="cost-bar-label">
              <span>Sửa nhãn AI (kiểm tra &amp; chỉnh khung)</span>
              <strong>
                {isFiniteNumber(correction)
                  ? `${formatSeconds(correction, 1)} mô phỏng`
                  : 'Chưa có ước tính'}
              </strong>
            </div>
            <div className="cost-bar-track" aria-hidden="true">
              <div
                className="cost-bar-fill fill-correction"
                style={{
                  width: isFiniteNumber(correction) ? `${(correction / maxSec) * 100}%` : '0%',
                }}
              />
            </div>
          </div>

          <div className={`cost-bar-item${prediction.route === 'MANUAL' ? ' is-selected' : ''}`}>
            <div className="cost-bar-label">
              <span>Gán từ đầu (vẽ lại trên ảnh trống)</span>
              <strong>
                {isFiniteNumber(manual)
                  ? `${formatSeconds(manual, 1)} mô phỏng`
                  : 'Chưa có ước tính'}
              </strong>
            </div>
            <div className="cost-bar-track" aria-hidden="true">
              <div
                className="cost-bar-fill fill-manual"
                style={{
                  width: isFiniteNumber(manual) ? `${(manual / maxSec) * 100}%` : '0%',
                }}
              />
            </div>
          </div>
        </div>

        <div className="saving-summary">
          <div className="saving-row">
            <span>Tiết kiệm dự kiến khi sửa nhãn AI</span>
            <strong className={isFiniteNumber(delta) && delta > 0 ? 'text-green' : 'text-red'}>
              {isFiniteNumber(delta)
                ? `${formatSignedSeconds(delta, 1)} mô phỏng${savingShare != null ? ` (${formatPercent(Math.abs(savingShare), 0)}${delta >= 0 ? ' nhanh hơn' : ' chậm hơn'})` : ''}`
                : 'Chưa có ước tính'}
            </strong>
          </div>

          <div className="saving-row">
            <span>Khoảng tin cậy 90% của chênh lệch</span>
            <strong className="mono-num">
              {isFiniteNumber(intervalLow) && isFiniteNumber(intervalHigh)
                ? `${formatSignedSeconds(intervalLow, 1)} đến ${formatSignedSeconds(intervalHigh, 1)} mô phỏng`
                : 'Chưa có dữ liệu'}
            </strong>
          </div>

          {crossesZero && (
            <p className="saving-note warning">
              <TriangleAlert size={14} aria-hidden="true" />
              Khoảng 90% đi qua 0 nên chênh lệch thực tế giữa hai cách làm chưa thật sự chắc chắn.
            </p>
          )}
        </div>
      </div>
    </Card>
  )
}

function OperationsCard({ prediction }: { prediction: PredictResponse }) {
  const ops = prediction.expected_errors
  const tiles = [
    { key: 'add', label: 'Thêm khung', hint: 'Vật bị sót cần vẽ thêm', value: ops?.add ?? null },
    { key: 'delete', label: 'Xóa khung', hint: 'Khung thừa cần bỏ', value: ops?.delete ?? null },
    { key: 'resize', label: 'Chỉnh khung', hint: 'Khung lệch cần kéo lại', value: ops?.resize ?? null },
    { key: 'relabel', label: 'Đổi lớp', hint: 'Khung gán sai loại', value: ops?.relabel ?? null },
  ]

  return (
    <Card
      title="Thao tác sửa dự kiến"
      subtitle="Số lượt chỉnh sửa trung bình mô hình ước lượng cho cả ảnh"
    >
      <div className="ops-card-body">
        <div className="ops-grid">
          {tiles.map(tile => (
            <div key={tile.key} className="ops-tile">
              <span className="ops-tile-label">{tile.label}</span>
              <strong className="ops-tile-value">{formatNumber(tile.value, 2)}</strong>
              <small className="ops-tile-hint">{tile.hint}</small>
            </div>
          ))}
        </div>

        <div className="ops-summary-bar">
          <div>
            <span>Tổng thao tác dự kiến</span>
            <strong>{formatNumber(prediction.expected_operations, 2)}</strong>
          </div>
          <div>
            <span>Khung YOLO vẽ được</span>
            <strong>{formatCompactNumber(prediction.n_predictions, 0)}</strong>
          </div>
          <div>
            <span>Số vật ước tính trong ảnh</span>
            <strong>{formatNumber(prediction.estimated_gt_count, 1)}</strong>
          </div>
        </div>
      </div>
    </Card>
  )
}

const CVAT_INSTALL_DOCS_URL = 'https://docs.cvat.ai/docs/administration/basics/installation/'

function CvatLocalPackageCard({
  prediction,
  file,
}: {
  prediction: PredictResponse
  file: File | undefined
}) {
  const [downloadedFileName, setDownloadedFileName] = useState<string | null>(null)

  const downloadMutation = useMutation({
    mutationFn: async () => {
      if (!file) throw new Error('Không có tệp ảnh để tạo gói CVAT.')
      const result = await alceApi.downloadCvatPackage(file)
      triggerBlobDownload(result.blob, result.fileName)
      return result.fileName
    },
    onSuccess: name => setDownloadedFileName(name),
  })

  useEffect(() => {
    setDownloadedFileName(null)
    downloadMutation.reset()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [file, prediction.image_id])

  return (
    <Card
      title="Mở trong CVAT trên máy bạn"
      subtitle={
        prediction.route === 'MANUAL'
          ? 'Tải gói ảnh và hướng dẫn để tạo task vẽ từ đầu trong CVAT nội bộ'
          : 'Tải gói ảnh, khung YOLO (CVAT 1.1) và script nhập vào CVAT nội bộ'
      }
      aside={<Download size={16} className="muted-icon" aria-hidden="true" />}
    >
      <div className="cvat-body">
        <div className="cvat-action-row">
          <Button
            variant="primary"
            disabled={!file || downloadMutation.isPending}
            onClick={() => downloadMutation.mutate()}
          >
            {downloadMutation.isPending ? (
              <LoaderCircle size={15} className="spin" aria-hidden="true" />
            ) : (
              <Download size={15} aria-hidden="true" />
            )}
            {downloadMutation.isPending ? 'Đang tạo gói CVAT…' : 'Tải gói CVAT (.zip)'}
          </Button>
          {downloadedFileName && !downloadMutation.isPending && !downloadMutation.isError && (
            <Badge tone="green">
              <Check size={12} aria-hidden="true" /> Đã tải {downloadedFileName}
            </Badge>
          )}
          {!file && <span className="muted-text">Không có tệp ảnh để đóng gói.</span>}
        </div>

        {downloadMutation.isError && (
          <p className="inline-error" role="alert">
            <AlertCircle size={15} aria-hidden="true" />
            <span>{downloadMutation.error.message}</span>
          </p>
        )}

        <ol className="cvat-steps">
          <li>
            Chạy CVAT trên máy của bạn (
            <a
              href={CVAT_INSTALL_DOCS_URL}
              target="_blank"
              rel="noopener noreferrer"
              className="cvat-inline-link"
            >
              hướng dẫn cài đặt
              <ExternalLink size={12} aria-hidden="true" />
            </a>
            ).
          </li>
          <li>
            Giải nén gói, chạy <code>pip install cvat-sdk</code> rồi{' '}
            <code>python cvat_import.py --user &lt;tên đăng nhập&gt;</code> (mật khẩu được hỏi
            trong terminal, không gửi đi đâu khác).
          </li>
          <li>
            Hoặc nhập tay theo <code>HUONG_DAN.md</code> trong gói (tạo task, tải ảnh, Upload
            annotations định dạng &ldquo;CVAT 1.1&rdquo;).
          </li>
        </ol>
      </div>
    </Card>
  )
}

function CvatServerHandoffCard({
  prediction,
  cvatStatus,
}: {
  prediction: PredictResponse
  cvatStatus: string | undefined
}) {
  const configured = cvatStatus === 'Configured'
  const webId = prediction.web_id
  const [sentInfo, setSentInfo] = useState<CvatTaskInfo | null>(null)

  const sendMutation = useMutation({
    mutationFn: () => {
      if (!webId) throw new Error('Không có mã phiên ảnh (web_id) để chuyển sang CVAT.')
      return alceApi.sendToCvat(webId)
    },
    onSuccess: info => setSentInfo(info),
  })

  useEffect(() => {
    setSentInfo(null)
    sendMutation.reset()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [webId])

  return (
    <Card
      title="Chuyển sang CVAT"
      subtitle={
        prediction.route === 'MANUAL'
          ? 'Gửi ảnh trống để người gán nhãn vẽ từ đầu'
          : 'Gửi ảnh kèm khung YOLO để kiểm tra và chỉnh sửa'
      }
      aside={<Plug size={16} className="muted-icon" aria-hidden="true" />}
    >
      <div className="cvat-body">
        {!configured ? (
          <p className="cvat-muted-note">
            <Info size={15} aria-hidden="true" />
            <span>CVAT chưa được cấu hình trên máy chủ</span>
          </p>
        ) : (
          <>
            {sentInfo ? (
              <div className="cvat-sent-box">
                <div className="cvat-sent-meta">
                  <Badge tone="green">
                    <Check size={12} aria-hidden="true" /> Đã gửi sang CVAT
                  </Badge>
                  {sentInfo.taskId != null && <span>Task #{sentInfo.taskId}</span>}
                  {sentInfo.jobId != null && <span>Job #{sentInfo.jobId}</span>}
                  {sentInfo.jobState && <span>· {sentInfo.jobState}</span>}
                </div>
                {sentInfo.url && (
                  <Button asChild variant="primary" size="sm">
                    <a href={sentInfo.url} target="_blank" rel="noreferrer">
                      Mở trong CVAT
                    </a>
                  </Button>
                )}
              </div>
            ) : (
              <div className="cvat-action-row">
                <Button
                  variant="primary"
                  disabled={!webId || sendMutation.isPending}
                  onClick={() => sendMutation.mutate()}
                >
                  {sendMutation.isPending ? (
                    <LoaderCircle size={15} className="spin" aria-hidden="true" />
                  ) : (
                    <Plug size={15} aria-hidden="true" />
                  )}
                  {sendMutation.isPending ? 'Đang gửi sang CVAT…' : 'Gửi sang CVAT'}
                </Button>
                {!webId && (
                  <span className="muted-text">Thiếu mã ảnh từ máy chủ để bàn giao.</span>
                )}
              </div>
            )}

            {sendMutation.isError && (
              <p className="inline-error" role="alert">
                <AlertCircle size={15} aria-hidden="true" />
                <span>{sendMutation.error.message}</span>
              </p>
            )}
          </>
        )}
      </div>
    </Card>
  )
}

function CvatHandoffCard({
  prediction,
  file,
  cvatStatus,
  publicDemo,
}: {
  prediction: PredictResponse
  file?: File
  cvatStatus: string | undefined
  publicDemo?: boolean
}) {
  if (publicDemo || cvatStatus === 'LocalPackage') {
    return <CvatLocalPackageCard prediction={prediction} file={file} />
  }
  return <CvatServerHandoffCard prediction={prediction} cvatStatus={cvatStatus} />
}

function TechnicalDetails({
  prediction,
  policy,
}: {
  prediction: PredictResponse
  policy: DemoPolicy
}) {
  const prelabels = prediction.prelabels ?? []
  const timingEntries = Object.entries(prediction.timings_ms ?? {})
  const totalMs = timingEntries.reduce(
    (sum, [, val]) => (isFiniteNumber(val) ? sum + val : sum),
    0,
  )

  return (
    <details className="card details-disclosure">
      <summary>
        <div className="details-summary-left">
          <Cpu size={16} aria-hidden="true" />
          <span>Chi tiết kỹ thuật &amp; danh sách khung AI ({prelabels.length} khung)</span>
        </div>
        <ChevronDown size={17} className="details-chevron" aria-hidden="true" />
      </summary>

      <div className="details-content">
        <div className="details-meta-grid">
          <div className="details-block">
            <h3>Thời gian xử lý của hệ thống</h3>
            {timingEntries.length > 0 ? (
              <dl className="kv-list">
                {timingEntries.map(([key, value]) => (
                  <div key={key}>
                    <dt>{formatTimingLabel(key)}</dt>
                    <dd className="mono">{formatMs(value)}</dd>
                  </div>
                ))}
                <div className="kv-total">
                  <dt>Tổng thời gian suy luận</dt>
                  <dd className="mono">{formatMs(totalMs)}</dd>
                </div>
              </dl>
            ) : (
              <p className="muted-text">Không có số liệu thời gian xử lý.</p>
            )}
          </div>

          <div className="details-block">
            <h3>Phiên bản mô hình &amp; chính sách</h3>
            <dl className="kv-list">
              <div>
                <dt>Mô hình ước lượng</dt>
                <dd className="mono">{prediction.model_version || '—'}</dd>
              </div>
              <div>
                <dt>Phiên bản detector YOLO</dt>
                <dd className="mono">{prediction.detector_version || '—'}</dd>
              </div>
              <div>
                <dt>Bảng đơn giá chi phí</dt>
                <dd>{formatCostProfile(prediction.cost_profile)}</dd>
              </div>
              <div>
                <dt>Điểm chất lượng ước tính</dt>
                <dd className="mono">{formatNumber(prediction.quality_score, 3)}</dd>
              </div>
              <div>
                <dt>Điểm độ lạ của ảnh (OOD)</dt>
                <dd className="mono">{formatNumber(prediction.ood_score, 3)}</dd>
              </div>
              <div>
                <dt>Chính sách khóa</dt>
                <dd className="mono">
                  {policy.variant} · accept_enabled={String(policy.accept_enabled)}
                </dd>
              </div>
              <div>
                <dt>{prediction.web_id ? 'Mã ảnh / Phiên tải lên' : 'Mã ảnh'}</dt>
                <dd className="mono">
                  {prediction.image_id}
                  {prediction.web_id ? ` · ${prediction.web_id}` : ''}
                </dd>
              </div>
            </dl>
          </div>
        </div>

        <div className="details-block">
          <h3>Bảng khung nhãn sơ bộ YOLO ({prelabels.length})</h3>
          {prelabels.length > 0 ? (
            <div className="table-scroll">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>#</th>
                    <th>Lớp đối tượng</th>
                    <th>Tên gốc</th>
                    <th>Độ tin cậy</th>
                    <th>Tọa độ khung [x1, y1, x2, y2] (px)</th>
                  </tr>
                </thead>
                <tbody>
                  {prelabels.map((box, index) => {
                    const clsStyle = getClassStyle(box.class_name)
                    return (
                      <tr key={`${index}-${box.class_name}`}>
                        <td className="mono">{index + 1}</td>
                        <td>
                          <span className="class-cell">
                            <i style={{ background: clsStyle.color }} aria-hidden="true" />
                            <span>{clsStyle.label}</span>
                          </span>
                        </td>
                        <td className="mono">{box.class_name}</td>
                        <td className="mono">{formatPercent(box.confidence, 1)}</td>
                        <td className="mono">
                          [{box.box_xyxy.map(v => Math.round(v)).join(', ')}]
                        </td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>
          ) : (
            <p className="muted-text">Không có khung nhãn nào được YOLO vẽ cho ảnh này.</p>
          )}
        </div>
      </div>
    </details>
  )
}

export default function AnalyzePage() {
  const { redacted, withRedact } = useRedact()
  const fileInputRef = useRef<HTMLInputElement>(null)
  const resultRef = useRef<HTMLDivElement>(null)
  const [dragging, setDragging] = useState(false)
  const [analyzed, setAnalyzed] = useState<AnalyzedImage | null>(null)
  const [activeSampleId, setActiveSampleId] = useState<string | null>(null)
  const [lastAttempt, setLastAttempt] = useState<
    { kind: 'file'; file: File } | { kind: 'sample'; sample: DemoSample } | null
  >(null)

  const healthQuery = useQuery({
    queryKey: ['health'],
    queryFn: alceApi.health,
    retry: false,
    refetchInterval: 15_000,
    refetchOnWindowFocus: true,
  })

  const isOnline = healthQuery.data?.status === 'ok'
  const isPublicDemo = Boolean(healthQuery.data?.public_demo)

  const policyQuery = useQuery({
    queryKey: ['demo-policy'],
    queryFn: alceApi.policy,
    enabled: isOnline,
    retry: false,
    staleTime: 60_000,
  })

  const samplesQuery = useQuery({
    queryKey: ['demo-samples'],
    queryFn: alceApi.samples,
    enabled: isOnline && !isPublicDemo,
    retry: false,
    staleTime: 60_000,
  })

  const policy = policyQuery.data?.policy ?? DEFAULT_POLICY
  const samples = isPublicDemo ? [] : (samplesQuery.data ?? [])
  const isOffline = healthQuery.isError

  useEffect(() => {
    const currentUrl = analyzed?.imageUrl
    return () => {
      if (currentUrl && currentUrl.startsWith('blob:')) {
        URL.revokeObjectURL(currentUrl)
      }
    }
  }, [analyzed?.imageUrl])

  useEffect(() => {
    if (!analyzed || !resultRef.current) return
    const reduceMotion = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches
    resultRef.current.scrollIntoView({
      behavior: reduceMotion ? 'auto' : 'smooth',
      block: 'start',
    })
  }, [analyzed])

  const predictMutation = useMutation({
    mutationFn: async (
      attempt: { kind: 'file'; file: File } | { kind: 'sample'; sample: DemoSample },
    ) => {
      if (attempt.kind === 'sample') {
        setActiveSampleId(attempt.sample.image_id)
        return alceApi.predictSample(attempt.sample)
      }
      setActiveSampleId(null)
      return alceApi.predictFile(attempt.file, 'upload')
    },
    onSuccess: result => {
      setAnalyzed(result)
      setActiveSampleId(null)
    },
    onError: () => {
      setActiveSampleId(null)
    },
  })

  const submitFile = (file: File) => {
    const attempt = { kind: 'file' as const, file }
    setLastAttempt(attempt)
    predictMutation.mutate(attempt)
  }

  const submitSample = (sample: DemoSample) => {
    const attempt = { kind: 'sample' as const, sample }
    setLastAttempt(attempt)
    predictMutation.mutate(attempt)
  }

  const handleDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault()
    setDragging(false)
    const file = event.dataTransfer.files?.[0]
    if (file) submitFile(file)
  }

  return (
    <div className="page-stack">
      <PageHeader
        eyebrow="Phân luồng 3 nhánh · YOLO26s + LightGBM B5c"
        title="Phân tích ảnh"
        subtitle="Tải lên một ảnh giao thông để YOLO vẽ nhãn sơ bộ, mô hình B5c ước lượng rủi ro, công sửa và chọn giữa Duyệt nhanh, Sửa nhãn AI hoặc Gán từ đầu."
        action={
          <>
            <input
              ref={fileInputRef}
              type="file"
              accept="image/jpeg,image/png"
              hidden
              onChange={event => {
                const file = event.target.files?.[0]
                if (file) submitFile(file)
                event.target.value = ''
              }}
            />
            <Button
              variant="primary"
              disabled={predictMutation.isPending}
              onClick={() => fileInputRef.current?.click()}
            >
              {predictMutation.isPending ? (
                <LoaderCircle size={16} className="spin" aria-hidden="true" />
              ) : (
                <Upload size={16} aria-hidden="true" />
              )}
              {predictMutation.isPending
                ? 'Đang phân tích…'
                : analyzed
                  ? 'Tải ảnh khác'
                  : 'Chọn ảnh JPEG / PNG'}
            </Button>
          </>
        }
      />

      {isOffline && (
        <section className="card offline-banner" role="alert">
          <div className="offline-banner-copy">
            <div className="offline-banner-title">
              <AlertCircle size={18} aria-hidden="true" />
              <strong>Không kết nối được máy chủ</strong>
            </div>
            <p>
              Hãy khởi động backend FastAPI trên cổng 8000 bằng lệnh{' '}
              <code>alce serve --legacy --web --device cpu</code> rồi thử lại. Bạn vẫn có thể xem
              đầy đủ trang <Link to={withRedact('/results')}>Kết quả</Link> và{' '}
              <Link to={withRedact('/how-it-works')}>Cách hoạt động</Link> ngay cả khi chưa bật máy
              chủ.
            </p>
          </div>
          <Button
            variant="outline"
            disabled={healthQuery.isFetching}
            onClick={() => {
              void healthQuery.refetch()
              void policyQuery.refetch()
              if (!isPublicDemo) void samplesQuery.refetch()
            }}
          >
            <RotateCw
              size={15}
              className={healthQuery.isFetching ? 'spin' : undefined}
              aria-hidden="true"
            />
            {healthQuery.isFetching ? 'Đang thử lại…' : 'Thử kết nối lại'}
          </Button>
        </section>
      )}

      <div
        className={`card dropzone${dragging ? ' is-dragging' : ''}${analyzed ? ' is-compact' : ''}`}
        onDragOver={event => {
          event.preventDefault()
          if (!dragging) setDragging(true)
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={handleDrop}
      >
        <div className="dropzone-inner">
          <span className="dropzone-icon" aria-hidden="true">
            <ImageUp size={analyzed ? 20 : 26} />
          </span>
          <div className="dropzone-copy">
            <strong>
              {analyzed
                ? 'Kéo thả ảnh mới vào đây để phân tích ảnh khác'
                : 'Kéo thả ảnh giao thông vào đây hoặc bấm để chọn tệp'}
            </strong>
            <p>
              {isPublicDemo
                ? 'Hỗ trợ ảnh JPEG hoặc PNG, dung lượng tối đa 25 MB. Thời gian xử lý thường khoảng 1 giây. Ảnh không được lưu lại trên máy chủ.'
                : 'Hỗ trợ ảnh JPEG hoặc PNG, dung lượng tối đa 25 MB. Thời gian xử lý thường khoảng 1 giây.'}
            </p>
          </div>
          <Button
            variant={analyzed ? 'outline' : 'primary'}
            size={analyzed ? 'sm' : 'default'}
            disabled={predictMutation.isPending}
            onClick={() => fileInputRef.current?.click()}
          >
            <Upload size={15} aria-hidden="true" />
            Chọn ảnh
          </Button>
        </div>
      </div>

      {predictMutation.isPending && (
        <section className="card loading-banner" role="status" aria-live="polite">
          <LoaderCircle size={22} className="spin" aria-hidden="true" />
          <div>
            <strong>Đang phân tích ảnh…</strong>
            <p>
              Máy chủ đang chạy YOLO26s để phát hiện khung, trích xuất đặc trưng ngữ cảnh và ước
              lượng rủi ro bằng LightGBM B5c (thường mất khoảng 1 giây).
            </p>
          </div>
        </section>
      )}

      {predictMutation.isError && (
        <section className="card error-banner" role="alert">
          <div className="error-banner-copy">
            <AlertCircle size={18} aria-hidden="true" />
            <div>
              <strong>Không thể phân tích ảnh</strong>
              <p>{predictMutation.error.message}</p>
            </div>
          </div>
          {lastAttempt && (
            <Button
              variant="outline"
              size="sm"
              onClick={() => predictMutation.mutate(lastAttempt)}
            >
              <RotateCw size={14} aria-hidden="true" />
              Thử lại
            </Button>
          )}
        </section>
      )}

      {!analyzed && samples.length > 0 && (
        <section className="card samples-card" aria-label="Ảnh mẫu BDD100K">
          <header className="samples-head">
            <div>
              <h2>Ảnh mẫu có sẵn</h2>
              <p>Bấm một ảnh mẫu BDD100K để gửi trực tiếp qua YOLO26s và mô hình B5c.</p>
            </div>
            <Badge tone="neutral">{samples.length} ảnh mẫu</Badge>
          </header>
          <div className="samples-grid">
            {samples.map(sample => {
              const busy = predictMutation.isPending && activeSampleId === sample.image_id
              return (
                <button
                  key={sample.image_id}
                  type="button"
                  className={`sample-tile${busy ? ' is-busy' : ''}`}
                  disabled={predictMutation.isPending}
                  onClick={() => submitSample(sample)}
                >
                  <div className="sample-thumb">
                    {redacted ? (
                      <div className="redacted-thumb" aria-hidden="true">
                        <EyeOff size={16} />
                        <span>Ảnh ẩn (?redact=1)</span>
                      </div>
                    ) : (
                      <img src={toApiUrl(sample.url)} alt={sample.caption || sample.image_id} loading="lazy" />
                    )}
                    {busy && (
                      <span className="sample-busy-overlay">
                        <LoaderCircle size={18} className="spin" />
                      </span>
                    )}
                  </div>
                  <div className="sample-meta">
                    <strong>{sample.caption || 'Ảnh mẫu BDD100K'}</strong>
                    <span className="mono">{sample.image_id}</span>
                  </div>
                </button>
              )
            })}
          </div>
        </section>
      )}

      {analyzed && (
        <div ref={resultRef} className="analysis-result-stack">
          <div className="analysis-top-grid">
            <PrelabelViewer
              key={analyzed.imageUrl}
              imageUrl={analyzed.imageUrl}
              fallbackUrl={analyzed.assetUrl}
              width={analyzed.width}
              height={analyzed.height}
              title={analyzed.fileName}
              prelabels={analyzed.prediction.prelabels ?? []}
            />
            <div className="analysis-side-stack">
              <DecisionCard prediction={analyzed.prediction} policy={policy} />
              <CvatHandoffCard
                prediction={analyzed.prediction}
                file={analyzed.file}
                cvatStatus={healthQuery.data?.cvat}
                publicDemo={healthQuery.data?.public_demo}
              />
            </div>
          </div>

          <RiskAndEffortMeters prediction={analyzed.prediction} policy={policy} />

          <div className="analysis-bottom-grid">
            <CostComparisonCard prediction={analyzed.prediction} />
            <OperationsCard prediction={analyzed.prediction} />
          </div>

          <TechnicalDetails prediction={analyzed.prediction} policy={policy} />
        </div>
      )}

      {analyzed && samples.length > 0 && (
        <details className="card details-disclosure samples-disclosure">
          <summary>
            <div className="details-summary-left">
              <ImageUp size={16} aria-hidden="true" />
              <span>Ảnh mẫu khác</span>
              <Badge tone="neutral">{samples.length} ảnh</Badge>
            </div>
            <ChevronDown size={17} className="details-chevron" aria-hidden="true" />
          </summary>

          <div className="samples-strip-wrap">
            <div className="samples-strip" role="list" aria-label="Danh sách ảnh mẫu BDD100K">
              {samples.map(sample => {
                const busy = predictMutation.isPending && activeSampleId === sample.image_id
                const isCurrent =
                  analyzed.sourceKind === 'sample' &&
                  analyzed.prediction.image_id === sample.image_id
                return (
                  <button
                    key={sample.image_id}
                    type="button"
                    role="listitem"
                    className={`sample-strip-tile${busy ? ' is-busy' : ''}${isCurrent ? ' is-current' : ''}`}
                    disabled={predictMutation.isPending}
                    onClick={() => submitSample(sample)}
                  >
                    <div className="sample-strip-thumb">
                      {redacted ? (
                        <div className="redacted-thumb" aria-hidden="true">
                          <EyeOff size={14} />
                          <span>Ảnh ẩn</span>
                        </div>
                      ) : (
                        <img
                          src={toApiUrl(sample.url)}
                          alt={sample.caption || sample.image_id}
                          loading="lazy"
                        />
                      )}
                      {busy && (
                        <span className="sample-busy-overlay">
                          <LoaderCircle size={16} className="spin" />
                        </span>
                      )}
                    </div>
                    <span className="sample-strip-caption">
                      {sample.caption || sample.image_id}
                    </span>
                  </button>
                )
              })}
            </div>
          </div>
        </details>
      )}
    </div>
  )
}
