import { useQuery } from '@tanstack/react-query'
import { NavLink, Outlet, ScrollRestoration } from 'react-router-dom'
import { api } from './api'
import { useStudio } from './context'
import { Icon, Problem } from './kit'

const LINKS = [
  { to: '/analysis', label: 'Phân tích', icon: 'analysis' },
  { to: '/work', label: 'Công việc', icon: 'work' },
  { to: '/research', label: 'Nghiên cứu', icon: 'research' },
]

function Logo() {
  return <svg width="26" height="26" viewBox="0 0 26 26" fill="none" strokeWidth="2.6" strokeLinejoin="round" aria-hidden="true">
    <path d="M11 10H4v12h12v-5" stroke="var(--ink)" />
    <path className="brand-frame" d="M10 4h12v12H10z" stroke="var(--accent)" />
  </svg>
}

/** CVAT connection state: writable sandbox, read-only, or not connected. */
function CvatState() {
  const status = useQuery({ queryKey: ['cvat-status'], queryFn: api.cvatStatus, staleTime: 60_000, retry: false })
  const data = status.data
  const [color, title] = status.isPending ? ['var(--line-2)', 'Đang kiểm tra kết nối CVAT']
    : !data?.connected ? ['var(--ink-3)', 'CVAT chưa kết nối' + (data?.error ? `: ${data.error}` : '')]
    : data.writes_enabled ? ['var(--good)', `CVAT đã kết nối, có quyền tạo task trong ${data.sandbox_project ?? 'sandbox'}`]
    : ['var(--warn)', 'CVAT đã kết nối, chỉ đọc']
  return <span className="cvat-state" role="status" title={title} aria-label={title}>
    <span className="status-dot" style={{ background: color }} /><span className="cvat-label">CVAT</span>
  </span>
}

function ThemeToggle() {
  const { theme, setTheme } = useStudio()
  const label = theme === 'dark' ? 'Chuyển sang giao diện sáng' : 'Chuyển sang giao diện tối'
  return <button type="button" className="icon-button" onClick={() => setTheme(theme === 'dark' ? 'light' : 'dark')} aria-label={label} title={label}>
    <Icon name={theme === 'dark' ? 'sun' : 'moon'} size={19} />
  </button>
}

export function StudioShell() {
  const { online, retry } = useStudio()
  return <div className="app">
    <nav className="nav" aria-label="Điều hướng chính">
      <NavLink to="/analysis" className="nav-brand" aria-label="ALCE, về Phân tích"><Logo /></NavLink>
      <div className="nav-links">
        {LINKS.map(link => <NavLink key={link.to} to={link.to} className="nav-link">
          <span className="nav-icon"><Icon name={link.icon} size={20} /></span>{link.label}
        </NavLink>)}
      </div>
      <div className="nav-tools"><ThemeToggle /><CvatState /></div>
    </nav>
    <div className="main-column">
      {online === 'offline' && <div className="offline-banner"><Problem title="Không kết nối được máy chủ ALCE" message="Kiểm tra máy chủ (alce v5-serve) rồi thử lại." retry={retry} /></div>}
      <Outlet />
    </div>
    <ScrollRestoration />
  </div>
}
