import { ArrowRight, Check, Clock, Info, ShieldAlert, Sparkles } from 'lucide-react'
import resultsData from '../data/results.json'
import evidenceData from '../data/evidence.json'
import judgeData from '../data/judge.json'
import { formatNumber } from '../utils/format'
import { Badge, Card, PageHeader } from '../components/ui'

function formatMetricDelta(before: number, after: number, higherIsBetter: boolean) {
  const diff = after - before
  const improved = higherIsBetter ? diff > 0 : diff < 0
  const sign = diff > 0 ? '+' : diff < 0 ? '−' : ''
  return {
    text: `${sign}${formatNumber(Math.abs(diff), 3)}`,
    improved,
  }
}

export default function ResultsPage() {
  const maxWorkflowSeconds = Math.max(...evidenceData.workflows.rows.map(row => row.seconds), 1)

  return (
    <div className="page-stack">
      <PageHeader
        eyebrow="Số liệu nghiên cứu · BDD100K calibration (3.926 ảnh)"
        title="Kết quả thực nghiệm"
        subtitle={resultsData.split_note}
      />

      <section className="section-block" aria-labelledby="section-b5-b5c">
        <div className="section-heading">
          <div>
            <h2 id="section-b5-b5c">Cải thiện của mô hình B5c so với B5</h2>
            <p>So sánh trực tiếp trên cùng tập kiểm định, đã kiểm định thống kê bằng bootstrap ghép cặp 1.000 lần.</p>
          </div>
          <Badge tone="blue">B5 → B5c</Badge>
        </div>

        <div className="metric-cards-grid">
          {resultsData.metrics.map(metric => {
            const delta = formatMetricDelta(metric.before, metric.after, metric.higher_is_better)
            const digits = metric.before < 1 && String(metric.before).split('.')[1]?.length === 2 ? 2 : 3
            return (
              <article key={metric.technical} className="card metric-compare-card">
                <div className="metric-compare-top">
                  <span className="metric-direction">
                    {metric.higher_is_better ? 'Càng cao càng tốt' : 'Càng thấp càng tốt'}
                  </span>
                  <Badge tone={delta.improved ? 'green' : 'neutral'}>{delta.text}</Badge>
                </div>

                <h3>{metric.name}</h3>
                <p className="metric-explain">{metric.explain}</p>

                <div className="metric-before-after">
                  <div>
                    <small>B5 (cũ)</small>
                    <span className="metric-num-muted">{formatNumber(metric.before, digits)}</span>
                  </div>
                  <ArrowRight size={16} className="metric-arrow" aria-hidden="true" />
                  <div>
                    <small>B5c (mới)</small>
                    <strong className="metric-num-strong">{formatNumber(metric.after, digits)}</strong>
                  </div>
                </div>

                <span className="metric-tech mono">{metric.technical}</span>
              </article>
            )
          })}
        </div>

        <div className="two-col-notes">
          <Card
            title="Vì sao nhánh Giữ nguyên (ACCEPT) đang tắt?"
            aside={<ShieldAlert size={16} className="tone-icon-amber" aria-hidden="true" />}
          >
            <ul className="bullet-list card-pad">
              {resultsData.accept_note.map(line => (
                <li key={line}>{line}</li>
              ))}
            </ul>
          </Card>

          <Card
            title="Thử nghiệm mô hình ngôn ngữ nhỏ (D-LLM)"
            aside={<Info size={16} className="muted-icon" aria-hidden="true" />}
          >
            <p className="card-pad prose-muted">{resultsData.dllm_note}</p>
          </Card>
        </div>
      </section>

      <section className="section-block" aria-labelledby="section-workflows">
        <div className="section-heading">
          <div>
            <h2 id="section-workflows">{evidenceData.workflows.title}</h2>
            <p>Mọi số giây đều là thời gian mô phỏng từ bảng đơn giá base_v1, chưa đo trên người gán nhãn thật.</p>
          </div>
          <Badge tone="neutral">
            <Clock size={12} aria-hidden="true" /> Giây mô phỏng
          </Badge>
        </div>

        <Card>
          <div className="table-scroll">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Cách làm</th>
                  <th>Giây mô phỏng / ảnh</th>
                  <th>Tiết kiệm</th>
                  <th>Giữ nguyên</th>
                  <th>Sửa nhãn</th>
                  <th>Gán từ đầu</th>
                  <th>Rủi ro &amp; nhận xét</th>
                </tr>
              </thead>
              <tbody>
                {evidenceData.workflows.rows.map(row => {
                  const highlighted = 'highlight' in row && Boolean(row.highlight)
                  return (
                    <tr key={row.name} className={highlighted ? 'row-highlight' : undefined}>
                      <th className="cell-wrap">
                        <span className="workflow-name">
                          {row.name}
                          {highlighted && <Badge tone="blue">Đang dùng</Badge>}
                        </span>
                      </th>
                      <td>
                        <div className="inline-bar-cell">
                          <span className="mono-num">{formatNumber(row.seconds, 1)} s</span>
                          <span className="mini-bar" aria-hidden="true">
                            <i style={{ width: `${(row.seconds / maxWorkflowSeconds) * 100}%` }} />
                          </span>
                        </div>
                      </td>
                      <td className="mono-num">{row.saving}</td>
                      <td className="mono-num">{row.accept}</td>
                      <td className="mono-num">{row.correction}</td>
                      <td className="mono-num">{row.manual}</td>
                      <td className="cell-wrap">{row.risk}</td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>

          <div className="takeaways-box">
            <h3>Kết luận chính từ so sánh quy trình</h3>
            <ul className="bullet-list">
              {evidenceData.workflows.takeaways.map(point => (
                <li key={point}>{point}</li>
              ))}
            </ul>
          </div>
        </Card>

        <Card
          title={evidenceData.prediction_accuracy.title}
          subtitle="Các mốc thời gian đều là giây mô phỏng theo bảng đơn giá"
        >
          <div className="table-scroll">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Hạng mục</th>
                  <th>Dự đoán</th>
                  <th>Thực tế</th>
                  <th>Ghi chú</th>
                </tr>
              </thead>
              <tbody>
                {evidenceData.prediction_accuracy.rows.map(row => (
                  <tr key={row.item}>
                    <th className="cell-wrap">{row.item}</th>
                    <td className="mono-num">{row.predicted}</td>
                    <td className="mono-num">{row.actual || '—'}</td>
                    <td className="cell-wrap muted-cell">{row.detail}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>

        <Card title="Giới hạn cần lưu ý">
          <ul className="bullet-list card-pad">
            {evidenceData.limits.map(limit => (
              <li key={limit}>{limit}</li>
            ))}
          </ul>
        </Card>
      </section>

      <section className="section-block" aria-labelledby="section-judge">
        <div className="section-heading">
          <div>
            <h2 id="section-judge">{judgeData.title}</h2>
            <p>{judgeData.summary}</p>
          </div>
          <Badge tone="purple">
            <Sparkles size={12} aria-hidden="true" /> Kết quả nghiên cứu
          </Badge>
        </div>

        <div className="card status-callout">
          <Info size={16} aria-hidden="true" />
          <span>{judgeData.status}</span>
        </div>

        <div className="judge-tables-stack">
          <Card title={judgeData.standalone.title} subtitle={judgeData.standalone.note}>
            <div className="table-scroll">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Mô hình</th>
                    <th>Ảnh lỗi (AUROC)</th>
                    <th>Sót người (AUROC)</th>
                    <th>Công sửa (Spearman)</th>
                  </tr>
                </thead>
                <tbody>
                  {judgeData.standalone.rows.map(row => (
                    <tr
                      key={row.model}
                      className={row.model.includes('B5c') ? 'row-highlight' : undefined}
                    >
                      <th className="cell-wrap">{row.model}</th>
                      <td className="mono-num">{formatNumber(row.bad, 3)}</td>
                      <td className="mono-num">{formatNumber(row.critical, 3)}</td>
                      <td className="mono-num">{formatNumber(row.effort, 3)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Card>

          <Card title={judgeData.combined.title}>
            <div className="table-scroll">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Chỉ số</th>
                    <th>B5c</th>
                    <th>B5c + Judge</th>
                    <th>Chênh lệch [KTC]</th>
                    <th>Ý nghĩa</th>
                  </tr>
                </thead>
                <tbody>
                  {judgeData.combined.rows.map(row => {
                    const digits = row.before < 0.2 ? 4 : 3
                    return (
                      <tr key={row.measure}>
                        <th className="cell-wrap">{row.measure}</th>
                        <td className="mono-num">{formatNumber(row.before, digits)}</td>
                        <td className="mono-num">{formatNumber(row.after, digits)}</td>
                        <td className="mono-num cell-wrap">{row.difference}</td>
                        <td>
                          {row.significant ? (
                            <Badge tone="green">
                              <Check size={11} aria-hidden="true" /> Có ý nghĩa
                            </Badge>
                          ) : (
                            <Badge tone="neutral">Không rõ rệt</Badge>
                          )}
                        </td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>
          </Card>
        </div>

        <Card title={judgeData.policy.title}>
          <ul className="bullet-list card-pad">
            {judgeData.policy.points.map(point => (
              <li key={point}>{point}</li>
            ))}
          </ul>
        </Card>
      </section>
    </div>
  )
}
