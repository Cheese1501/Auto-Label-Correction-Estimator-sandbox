import { Activity, Box, ChartNoAxesCombined, CircleHelp, Focus, FolderOpen, Images, LayoutDashboard, Timer, Menu, Moon, PanelLeftClose, PanelLeftOpen, Plug, RotateCw, ScanLine, Sun, X } from 'lucide-react'
import { NavLink, Outlet, useLocation } from 'react-router-dom'
import { useEffect, useState } from 'react'
import { useWorkspace } from '../../hooks/workspace'
import { Badge, Button } from '../ui'

const v3Links = [
  { to: '/', name: 'Tổng quan', icon: LayoutDashboard },
  { to: '/analysis', name: 'Phân tích ảnh', icon: Focus },
  { to: '/dataset', name: 'Kho dữ liệu', icon: Images },
  { to: '/experiments', name: 'Kết quả thí nghiệm', icon: ChartNoAxesCombined },
]
const demoLinks = [
  { to: '/', name: 'Lô ảnh', icon: FolderOpen },
  { to: '/so-lieu', name: 'Số liệu kiểm chứng', icon: ChartNoAxesCombined },
  { to: '/pilot', name: 'Pilot đo giờ', icon: Timer },
]
const apiStatus = { demo: 'API mô phỏng', connected: 'API đã kết nối', checking: 'Đang kiểm tra API', offline: 'API mất kết nối' }
const cvatStatus: Record<string, string> = { Configured: 'đã cấu hình', Connected: 'đã kết nối', Unavailable: 'chưa sẵn sàng', Disabled: 'đã tắt', Offline: 'mất kết nối' }
export function Shell() {
  const { theme, setTheme, health, healthState, healthRefreshing, retryHealth } = useWorkspace()
  const [collapsed, setCollapsed] = useState(() => localStorage.getItem('alce-sidebar') === 'collapsed')
  const [mobile, setMobile] = useState(false)
  const [about, setAbout] = useState(false)
  const location = useLocation()
  const demo = health?.experiment_version === 'three_route' && health.demo === true
  const links = demo ? demoLinks : v3Links
  const current = links.find(link => link.to !== '/' && location.pathname.startsWith(link.to)) ?? links[0]
  useEffect(() => { setMobile(false); window.scrollTo(0, 0); document.title = current.name + ' · Auto-Label Correction Estimator' }, [location.pathname, current.name])
  const collapse = () => setCollapsed(old => { localStorage.setItem('alce-sidebar', old ? 'expanded' : 'collapsed'); return !old })
  const cvat = healthState === 'connected' ? health?.cvat ?? 'Unavailable' : 'Offline'
  return <div className={'shell' + (collapsed ? ' collapsed' : '') + (mobile ? ' mobile-open' : '')}>
    <a href="#main" className="skip-link">Đến nội dung chính</a>
    {mobile && <button className="mobile-overlay" aria-label="Đóng menu" onClick={() => setMobile(false)} />}
    <aside className="sidebar">
      <NavLink to="/" className="brand" title="Auto-Label Correction Estimator"><span className="brand-icon"><ScanLine size={23} /></span><span className="brand-copy"><strong>ALCE<span>.</span></strong><small>Đánh giá nhãn AI</small></span></NavLink>
      <div className="nav-group">
        <p className="nav-label">KHÔNG GIAN LÀM VIỆC</p>
        <nav aria-label="Điều hướng chính">{links.map(({ to, name, icon: Icon }) => <NavLink key={to} to={to} end={to === '/'} title={name}><Icon size={18} /><span>{name}</span></NavLink>)}</nav>
      </div>
      <div className="sidebar-bottom">
        <button className="nav-action" onClick={() => setAbout(true)} title="Giới thiệu ALCE"><CircleHelp size={18} /><span>Giới thiệu ALCE</span></button>
        <button className="nav-action collapse-button" onClick={collapse} title={collapsed ? 'Mở rộng thanh bên' : 'Thu gọn thanh bên'}>{collapsed ? <PanelLeftOpen size={18} /> : <PanelLeftClose size={18} />}<span>Thu gọn thanh bên</span></button>
      </div>
    </aside>
    <div className="frame">
      <header className="topbar">
        <div className="breadcrumb">
          <Button size="icon" className="mobile-menu" onClick={() => setMobile(!mobile)} aria-label="Bật hoặc tắt menu" aria-expanded={mobile}><Menu size={19} /></Button>
          <span className="project">Auto-Label Correction Estimator</span><span className="slash">/</span><span className="current">{current.name}</span>
        </div>
        <div className="top-meta">
          <span className="meta-tag dataset-tag" title="Bộ dữ liệu nghiên cứu"><Box size={14} /> BDD100K</span>
          <span className="meta-tag model-tag" title={health?.model_version ?? 'Chưa tải mô hình'}>{health?.experiment_version === 'v3' ? 'V3' : demo ? '3 tuyến' : '—'}</span>
          <span className="connection"><i className={healthState} />{apiStatus[healthState]}</span>
          <span className="connection cvat-status"><Plug size={14} /> CVAT {cvatStatus[cvat] ?? 'chưa rõ trạng thái'}</span>
          <div className="theme-switch" role="group" aria-label="Giao diện sáng hoặc tối">
            <button type="button" aria-pressed={theme === 'light'} onClick={() => setTheme('light')}><Sun size={15} aria-hidden="true" /> Sáng</button>
            <button type="button" aria-pressed={theme === 'dark'} onClick={() => setTheme('dark')}><Moon size={15} aria-hidden="true" /> Tối</button>
          </div>
        </div>
      </header>
      <main id="main" className="main">
        {(healthState === 'checking' || healthState === 'offline') && <section className="panel connection-notice" aria-label="Kết nối máy chủ">
          <div>
            <h2>{healthState === 'checking' ? 'Đang kiểm tra kết nối API' : 'Không kết nối được FastAPI'}</h2>
            <p>{healthState === 'checking' ? 'Máy chủ có thể cần một lúc để tải mô hình.' : 'Hãy khởi động FastAPI rồi thử kết nối lại.'}</p>
          </div>
          <div className="connection-actions">
            <Button onClick={retryHealth} disabled={healthRefreshing}><RotateCw size={15} /> {healthRefreshing ? 'Đang kết nối…' : 'Thử kết nối lại'}</Button>
          </div>
        </section>}
        {health?.status === 'ok' && (health.experiment_version === 'v3' || demo ? <Outlet /> : <section className="panel connection-notice"><div><h2>Máy chủ đang dùng phiên bản cũ</h2><p>Hãy chạy lại FastAPI với cấu hình V3.</p></div></section>)}
      </main>
      <footer className="footer"><span><Activity size={14} /> Không gian đánh giá nhãn AI</span><span>Thời gian và chi phí gán nhãn đều là số liệu mô phỏng</span></footer>
    </div>
    {about && <div className="dialog-backdrop" onClick={() => setAbout(false)}><section className="panel dialog" role="dialog" aria-modal="true" aria-labelledby="about-title" onClick={e => e.stopPropagation()} onKeyDown={e => { if (e.key === 'Escape') setAbout(false) }}>
      <header><h2 id="about-title">Giới thiệu ALCE</h2><Button autoFocus size="icon" variant="ghost" aria-label="Đóng" onClick={() => setAbout(false)}><X size={18} /></Button></header>
      <Badge tone="blue">{demo ? 'ALCE 3 tuyến' : 'ALCE V3'}</Badge>
      <p>ALCE đánh giá nhãn do AI tạo, ước tính công sửa và phân luồng ảnh trước khi chuyển sang CVAT.</p>
      {demo ? <p>Mỗi ảnh được chấm rủi ro rồi chia vào một trong ba tuyến: duyệt nhanh, sửa nhãn hoặc vẽ lại từ đầu. Hàng đợi đưa ảnh nghi sót người lên trước.</p>
        : <p>Người gán nhãn kiểm tra toàn bộ ảnh, với khung AI có sẵn hoặc bắt đầu từ ảnh trống.</p>}
      <p>Thời gian và chi phí gán nhãn đều là số liệu mô phỏng. Trong trang Phân tích ảnh, dùng phím mũi tên trái và phải để chuyển ảnh.</p>
    </section></div>}
  </div>
}
