// Công việc: every analysed batch with the CVAT tasks ALCE created for it, one row per batch and
// target. Task state and progress are read live from CVAT; a batch without tasks is "not sent".
import { useQuery, useQueryClient } from '@tanstack/react-query'
import { useMemo, useState } from 'react'
import { Link } from 'react-router-dom'
import { api } from '../api'
import { PUBLIC_DEMO } from '../deployment'
import { decisionName } from '../format'
import { DECISION_COLOR, DECISION_ORDER, EvidenceTag, Icon, Mark, Problem, Skeleton, Spinner, Stat, Tabs, targetLabel } from '../kit'
import type { Batch, CvatGroupTask } from '../types'
import '../styles/work.css'

/** Task state derived only from the CVAT job states the API returns. */
type WorkState = 'new' | 'in progress' | 'rejected' | 'completed'
type RowState = WorkState | 'unsent' | 'unknown'
type Filter = RowState | 'all'
const STATE_NAME: Record<RowState, string> = { unknown: 'Chưa rõ trạng thái', unsent: 'Chưa gửi CVAT', new: 'Chưa bắt đầu', 'in progress': 'Đang làm', rejected: 'Bị trả lại', completed: 'Hoàn tất' }
const STAGE_NAME: Record<string, string> = { annotation: 'Gán nhãn', validation: 'Kiểm tra', acceptance: 'Nghiệm thu' }
const FILTERS: Filter[] = ['all', 'unsent', 'new', 'in progress', 'rejected', 'completed', 'unknown']
const REFRESH_MILLISECONDS = 60_000

function taskState(task: CvatGroupTask): WorkState {
  const states = task.jobs.map(job => job.state)
  if (states.length && states.every(state => state === 'completed')) return 'completed'
  if (states.includes('rejected')) return 'rejected'
  if (states.some(state => state === 'in progress' || state === 'completed')) return 'in progress'
  return 'new'
}

/** State of a batch row from its tasks: done only when every task is done. */
function groupState(tasks: CvatGroupTask[]): RowState {
  if (tasks.length === 0) return 'unsent'
  const states = tasks.map(taskState)
  if (states.every(state => state === 'completed')) return 'completed'
  if (states.includes('rejected')) return 'rejected'
  if (states.some(state => state !== 'new')) return 'in progress'
  return 'new'
}

type WorkRow = {
  key: string; batchId: string | null; name: string; target: number | null; images: number
  createdAt: number | null; tasks: CvatGroupTask[]; state: RowState; jobsDone: number; jobsTotal: number
}

const relative = new Intl.RelativeTimeFormat('vi', { numeric: 'auto' })
const fullDate = new Intl.DateTimeFormat('vi-VN', { dateStyle: 'medium', timeStyle: 'short' })
const shortDate = new Intl.DateTimeFormat('vi-VN', { day: 'numeric', month: 'numeric', year: 'numeric' })
const clock = new Intl.DateTimeFormat('vi-VN', { timeStyle: 'short' })

function ago(value: string | null): string {
  if (!value) return '—'
  const minutes = (new Date(value).getTime() - Date.now()) / 60_000
  if (Math.abs(minutes) < 60) return relative.format(Math.round(minutes), 'minute')
  if (Math.abs(minutes) < 60 * 24) return relative.format(Math.round(minutes / 60), 'hour')
  return relative.format(Math.round(minutes / 60 / 24), 'day')
}

function buildRows(tasks: CvatGroupTask[], batches: Batch[], hasTaskData: boolean): WorkRow[] {
  const byBatch = new Map(batches.map(batch => [batch.batch_id, batch]))
  const groups = new Map<string, CvatGroupTask[]>()
  for (const task of tasks) {
    const key = `${task.batch_key}|${task.target}`
    groups.set(key, [...(groups.get(key) ?? []), task])
  }
  const rows: WorkRow[] = [...groups.entries()].map(([key, group]) => {
    const first = group[0], batch = first.batch_id ? byBatch.get(first.batch_id) : undefined
    group.sort((a, b) => DECISION_ORDER.indexOf(a.decision) - DECISION_ORDER.indexOf(b.decision))
    return {
      key, batchId: first.batch_id, name: first.batch_name ?? batch?.name ?? '', target: first.target,
      images: batch?.image_ids.length ?? group.reduce((sum, task) => sum + task.frames, 0),
      createdAt: batch?.created_at ?? null, tasks: group, state: groupState(group),
      jobsDone: group.reduce((sum, task) => sum + task.jobs_completed, 0),
      jobsTotal: group.reduce((sum, task) => sum + task.jobs.length, 0),
    }
  })
  const sent = new Set(tasks.map(task => task.batch_id).filter(Boolean))
  for (const batch of batches) {
    if (sent.has(batch.batch_id)) continue
    rows.push({ key: batch.batch_id, batchId: batch.batch_id, name: batch.name, target: null, images: batch.image_ids.length,
      createdAt: batch.created_at, tasks: [], state: hasTaskData ? 'unsent' : 'unknown', jobsDone: 0, jobsTotal: 0 })
  }
  // Most recent first; rows without a known creation time (batch gone from the server) last.
  return rows.sort((a, b) => (b.createdAt ?? -1) - (a.createdAt ?? -1))
}

export default function Work() {
  const cache = useQueryClient()
  const live = { refetchInterval: REFRESH_MILLISECONDS, refetchIntervalInBackground: false, retry: false } as const
  const tasks = useQuery({ queryKey: ['cvat-group-tasks'], queryFn: api.cvatGroupTasks, ...live })
  const batches = useQuery({ queryKey: ['batches'], queryFn: api.batches, retry: false })
  const [filter, setFilter] = useState<Filter>('all')
  const [query, setQuery] = useState('')
  const [open, setOpen] = useState<Set<string>>(new Set())

  const rows = useMemo(() => buildRows(tasks.data?.items ?? [], batches.data?.items ?? [], tasks.data != null), [tasks.data, batches.data])
  const counts = useMemo(() => {
    const result: Partial<Record<Filter, number>> = { all: rows.length }
    for (const row of rows) result[row.state] = (result[row.state] ?? 0) + 1
    return result
  }, [rows])
  const shown = useMemo(() => {
    const needle = query.trim().toLocaleLowerCase('vi')
    return rows.filter(row => (filter === 'all' || row.state === filter) && (!needle || row.name.toLocaleLowerCase('vi').includes(needle)))
  }, [rows, filter, query])

  const items = tasks.data?.items ?? []
  const batchCount = new Set(rows.map(row => row.batchId ?? row.tasks[0]?.batch_key ?? row.key)).size
  const waitingImages = items.filter(task => taskState(task) !== 'completed').reduce((sum, task) => sum + task.frames, 0)
  const completedTasks = items.filter(task => taskState(task) === 'completed').length
  const sync = () => { void tasks.refetch(); void batches.refetch(); void cache.invalidateQueries({ queryKey: ['cvat-status'] }) }
  const toggle = (key: string) => setOpen(previous => { const next = new Set(previous); if (next.has(key)) next.delete(key); else next.add(key); return next })
  const loading = batches.isPending

  return <main className="page">
    <header className="page-header">
      <div className="heading">
        <h1 className="page-title">Công việc</h1>
        <span className="caption">{PUBLIC_DEMO ? 'Các lô do trình duyệt này tạo và task CVAT của chúng.' : `Các lô đã phân tích và task gán nhãn ALCE tạo trong project ${tasks.data?.sandbox_project ?? 'sandbox'} của CVAT.`}</span>
      </div>
      <div className="actions">
        {tasks.data && <span className="caption nowrap">Đồng bộ lúc {clock.format(new Date(tasks.data.synced_at))}</span>}
        <button type="button" className="button button-secondary" onClick={sync} disabled={tasks.isFetching}>
          {tasks.isFetching ? <Spinner size={16} /> : <Icon name="sync" size={16} />}Đồng bộ CVAT
        </button>
      </div>
    </header>

    {loading ? <><Skeleton height={96} /><Skeleton height={320} /></> : <>
      <section className="container" aria-label="Thống kê">
        <div className="stat-strip">
          <Stat label="Lô ảnh" value={batchCount} detail={tasks.data && batchCount > 0 ? (counts.unsent ? `${counts.unsent} lô chưa gửi CVAT` : 'Tất cả đã gửi CVAT') : undefined} />
          <Stat label="Task CVAT" value={tasks.data ? items.length : '—'}
            detail={tasks.isPending ? 'Đang đọc trạng thái từ CVAT' : tasks.error ? 'Chưa cập nhật được CVAT' : `${completedTasks} task hoàn tất`} />
          <Stat label="Ảnh đang chờ gán" value={tasks.data ? waitingImages : '—'} detail="Trong các task chưa hoàn tất" />
          <Stat label="Bị trả lại" value={tasks.data ? items.filter(task => taskState(task) === 'rejected').length : '—'} unit="task" tone={items.some(task => taskState(task) === 'rejected') ? 'warn' : undefined} />
        </div>
      </section>

      {tasks.error && <Problem title="Không đọc được task từ CVAT" message={`${tasks.error.message} Các lô vẫn hiện bên dưới, trạng thái CVAT sẽ cập nhật khi kết nối lại.`} retry={sync} />}
      {batches.error && !PUBLIC_DEMO && <Problem title="Không đọc được danh sách lô" message={batches.error.message} retry={sync} />}

      <section className="section" aria-labelledby="batches-title">
        <div className="work-toolbar">
          <h2 id="batches-title" className="section-title">Lô ảnh</h2>
          <EvidenceTag kind="live" />
          <label className="search work-search">
            <Icon name="search" size={16} />
            <span className="sr-only">Tìm theo tên lô</span>
            <input type="search" value={query} placeholder="Tìm theo tên lô" onChange={event => setQuery(event.target.value)} />
          </label>
        </div>
        <Tabs label="Lọc theo trạng thái" value={filter} onChange={setFilter}
          items={FILTERS.filter(key => key === 'all' || key === filter || counts[key]).map(key => ({ value: key, label: key === 'all' ? 'Tất cả' : STATE_NAME[key], count: counts[key] ?? 0 }))} />

        {rows.length === 0 && tasks.isPending ? <Skeleton height={96} /> : rows.length === 0 ? <div className="empty-state">
          <h3 className="section-title">Chưa có lô nào</h3>
          <p className="caption">{PUBLIC_DEMO ? 'Tải ảnh lên ở trang Phân tích để tạo lô cho trình duyệt này.' : 'Tải ảnh lên ở trang Phân tích, duyệt kế hoạch rồi gửi sang CVAT để tạo task theo từng phương án.'}</p>
          <Link to="/analysis" className="button button-primary" viewTransition>Đến trang Phân tích</Link>
        </div>
          : shown.length === 0 ? <p className="caption work-none">Không có lô nào khớp bộ lọc.</p>
          : <ul className="work-list">
            {shown.map(row => <WorkItem key={row.key} row={row} open={open.has(row.key)} onToggle={() => toggle(row.key)} />)}
          </ul>}
        <p className="small">Trạng thái và tiến độ đọc trực tiếp từ job CVAT, tự làm mới mỗi phút khi trang đang mở. Chỉ hiện task do ALCE tạo trong project sandbox.</p>
      </section>
    </>}
  </main>
}

function StateLabel({ state }: { state: RowState }) {
  return <span className={`work-state state-${state.replace(' ', '-')}`}><span className="status-dot" />{STATE_NAME[state]}</span>
}

function Progress({ done, total }: { done: number; total: number }) {
  return <span className="work-progress" title="Số job CVAT đã hoàn tất">
    <span className="caption nowrap">{done}/{total} job</span>
    <span className="bar-track thin"><span className="bar-fill" style={{ width: total ? `${done / total * 100}%` : 0, background: 'var(--good)' }} /></span>
  </span>
}

function WorkItem({ row, open, onToggle }: { row: WorkRow; open: boolean; onToggle: () => void }) {
  const analysis = row.batchId ? `/analysis/${row.batchId}${row.target != null ? `?target=${row.target}` : ''}` : null
  const panelId = `tasks-${row.key.replace(/[^a-zA-Z0-9-]/g, '-')}`
  return <li className={'work-item' + (open ? ' is-open' : '')}>
    <div className="work-row">
      <div className="work-name">
        {row.tasks.length > 0
          ? <button type="button" className="work-toggle" aria-expanded={open} aria-controls={panelId} onClick={onToggle}>
            <Icon name="chevron" size={16} />
            <span className="work-title">{row.name || 'Lô không còn trên máy chủ ALCE'}</span>
          </button>
          : <span className="work-title work-title-plain">{row.name}</span>}
        <span className="caption">
          {row.images} ảnh{row.target != null && <>, mục tiêu {targetLabel(row.target)}</>}
          {row.createdAt != null && <>, tạo {shortDate.format(new Date(row.createdAt * 1000))}</>}
        </span>
      </div>
      <StateLabel state={row.state} />
      {row.tasks.length > 0 ? <Progress done={row.jobsDone} total={row.jobsTotal} /> : <span className="caption work-progress">{row.state === 'unknown' ? '—' : 'Chưa có task'}</span>}
      <div className="work-actions">
        {analysis && <Link to={analysis} className="button button-secondary" viewTransition>{row.state === 'unsent' ? 'Duyệt kế hoạch' : 'Xem phân tích'}</Link>}
      </div>
    </div>
    {open && <ul id={panelId} className="task-list fade-in" aria-label={`Task của ${row.name}`}>
      {row.tasks.map(task => <TaskRow key={task.task_id} task={task} />)}
    </ul>}
  </li>
}

function TaskRow({ task }: { task: CvatGroupTask }) {
  const state = taskState(task)
  const stages = [...new Set(task.jobs.map(job => job.stage))].filter(stage => stage !== 'annotation')
  const assignees = [...new Set([task.assignee, ...task.jobs.map(job => job.assignee)].filter(Boolean))]
  return <li className="task-row">
    <span className="task-name">
      <Mark color={DECISION_COLOR[task.decision]} />
      <span className="task-decision">{decisionName[task.decision]}</span>
      <span className="small nowrap">#{task.task_id}, {task.frames} ảnh</span>
    </span>
    <span className="task-state">
      <StateLabel state={state} />
      {stages.length > 0 && <span className="small">{stages.map(stage => STAGE_NAME[stage] ?? stage).join(', ')}</span>}
    </span>
    <Progress done={task.jobs_completed} total={task.jobs.length} />
    <span className="task-meta">
      <span className={assignees.length ? undefined : 'faint'}>{assignees.length ? assignees.join(', ') : 'Chưa giao'}</span>
      <span className="small" title={task.updated_date ? fullDate.format(new Date(task.updated_date)) : undefined}>Cập nhật {ago(task.updated_date)}</span>
    </span>
    <a className="button button-quiet task-open" href={task.url} target="_blank" rel="noreferrer">Mở trong CVAT<Icon name="external" size={15} /></a>
  </li>
}
