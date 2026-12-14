import { useEffect, useState } from 'react'
import { NavLink, Outlet, useLocation } from 'react-router-dom'
import { useQuery } from '@tanstack/react-query'
import {
  Activity,
  BookOpen,
  ChartNoAxesCombined,
  ExternalLink,
  EyeOff,
  Info,
  Menu,
  Moon,
  PanelLeftClose,
  PanelLeftOpen,
  ScanLine,
  ScanSearch,
  Sun,
  X,
} from 'lucide-react'
import { alceApi, SOURCE_CODE_URL } from '../../services/api'
import { useTheme } from '../../hooks/theme'
import { useRedact } from '../../hooks/redact'
import { Badge, Button } from '../ui'

const NAV_ITEMS = [
  { to: '/', label: 'Phân tích ảnh', icon: ScanSearch },
  { to: '/results', label: 'Kết quả', icon: ChartNoAxesCombined },
  { to: '/how-it-works', label: 'Cách hoạt động', icon: BookOpen },
] as const

export function Shell() {
  const { theme, setTheme } = useTheme()
  const { redacted, withRedact } = useRedact()
  const location = useLocation()
  const [collapsed, setCollapsed] = useState(() => {
    try {
      return localStorage.getItem('alce-sidebar') === 'collapsed'
    } catch {
      return false
    }
  })
  const [mobileOpen, setMobileOpen] = useState(false)

  const healthQuery = useQuery({
    queryKey: ['health'],
    queryFn: alceApi.health,
    retry: false,
    refetchInterval: 15_000,
    refetchOnWindowFocus: true,
  })

  const healthState: 'connected' | 'offline' | 'checking' = healthQuery.isError
    ? 'offline'
    : healthQuery.data?.status === 'ok'
      ? 'connected'
      : healthQuery.isPending
        ? 'checking'
        : 'offline'

  const currentNav =
    NAV_ITEMS.find(item => (item.to === '/' ? location.pathname === '/' : location.pathname.startsWith(item.to))) ??
    null

  useEffect(() => {
    setMobileOpen(false)
    window.scrollTo(0, 0)
    document.title = currentNav ? `${currentNav.label} · ALCE` : 'ALCE · Phân luồng nhãn AI'
  }, [location.pathname, currentNav])

  const toggleSidebar = () => {
    setCollapsed(prev => {
      const next = !prev
      try {
        localStorage.setItem('alce-sidebar', next ? 'collapsed' : 'expanded')
      } catch {
        // Ignore storage errors.
      }
      return next
    })
  }

  const shortModel = healthQuery.data?.model_version?.split('@')[0]
  const isPublicDemo = Boolean(healthQuery.data?.public_demo)

  return (
    <div className={`shell${collapsed ? ' is-collapsed' : ''}${mobileOpen ? ' is-mobile-open' : ''}`}>
      <a href="#main-content" className="skip-link">
        Chuyển tới nội dung chính
      </a>

      {mobileOpen && (
        <button
          type="button"
          className="mobile-backdrop"
          aria-label="Đóng thanh điều hướng"
          onClick={() => setMobileOpen(false)}
        />
      )}

      <aside className="sidebar" aria-label="Thanh điều hướng chính">
        <div className="sidebar-inner">
          <div className="sidebar-brand">
            <NavLink to={withRedact('/')} className="brand-link" title="ALCE — Phân luồng nhãn AI">
              <span className="brand-mark" aria-hidden="true">
                <ScanLine size={19} />
              </span>
              <span className="brand-copy">
                <strong>ALCE</strong>
                <small>Phân luồng nhãn AI</small>
              </span>
            </NavLink>
            {mobileOpen && (
              <Button
                size="icon"
                variant="ghost"
                className="mobile-close"
                aria-label="Đóng menu"
                onClick={() => setMobileOpen(false)}
              >
                <X size={18} />
              </Button>
            )}
          </div>

          <nav className="sidebar-nav" aria-label="Các trang chính">
            <p className="sidebar-section-label">KHÔNG GIAN DEMO</p>
            {NAV_ITEMS.map(({ to, label, icon: Icon }) => (
              <NavLink
                key={to}
                to={withRedact(to)}
                end={to === '/'}
                title={label}
                className={({ isActive }) => `nav-item${isActive ? ' active' : ''}`}
              >
                <Icon size={17} aria-hidden="true" />
                <span>{label}</span>
              </NavLink>
            ))}
          </nav>

          <div className="sidebar-foot">
            <div className="sidebar-meta-note">
              <span className="meta-dot" />
              <span>3 nhánh · BDD100K</span>
            </div>
            <button
              type="button"
              className="nav-item collapse-toggle"
              onClick={toggleSidebar}
              title={collapsed ? 'Mở rộng thanh bên' : 'Thu gọn thanh bên'}
            >
              {collapsed ? <PanelLeftOpen size={17} /> : <PanelLeftClose size={17} />}
              <span>Thu gọn thanh bên</span>
            </button>
          </div>
        </div>
      </aside>

      <div className="shell-frame">
        <header className="topbar">
          <div className="topbar-left">
            <Button
              size="icon"
              variant="ghost"
              className="mobile-menu-btn"
              aria-label="Mở menu điều hướng"
              aria-expanded={mobileOpen}
              onClick={() => setMobileOpen(v => !v)}
            >
              <Menu size={18} />
            </Button>
            <div className="breadcrumb">
              <span className="breadcrumb-root">ALCE</span>
              <span className="breadcrumb-sep">/</span>
              <span className="breadcrumb-current">{currentNav?.label ?? 'Không tìm thấy trang'}</span>
            </div>
          </div>

          <div className="topbar-right">
            {redacted && (
              <Badge tone="purple">
                <EyeOff size={12} aria-hidden="true" /> Chế độ ẩn ảnh
              </Badge>
            )}

            {shortModel && healthState === 'connected' && (
              <span className="topbar-chip mono" title={healthQuery.data?.model_version ?? undefined}>
                {shortModel}
              </span>
            )}

            <span
              className={`status-pill status-${healthState}`}
              title={
                healthState === 'connected'
                  ? 'Đã kết nối máy chủ FastAPI'
                  : healthState === 'checking'
                    ? 'Đang kiểm tra kết nối máy chủ'
                    : 'Chưa kết nối được máy chủ FastAPI'
              }
            >
              <i aria-hidden="true" />
              <span>
                {healthState === 'connected'
                  ? 'Máy chủ sẵn sàng'
                  : healthState === 'checking'
                    ? 'Đang kết nối…'
                    : 'Ngoại tuyến'}
              </span>
            </span>

            <div className="theme-switch" role="group" aria-label="Chế độ giao diện sáng tối">
              <button
                type="button"
                aria-pressed={theme === 'light'}
                onClick={() => setTheme('light')}
              >
                <Sun size={14} aria-hidden="true" />
                <span>Sáng</span>
              </button>
              <button
                type="button"
                aria-pressed={theme === 'dark'}
                onClick={() => setTheme('dark')}
              >
                <Moon size={14} aria-hidden="true" />
                <span>Tối</span>
              </button>
            </div>
          </div>
        </header>

        {isPublicDemo && (
          <aside className="public-demo-bar" aria-label="Thông báo bản demo nghiên cứu">
            <Info size={15} className="public-demo-bar-icon" aria-hidden="true" />
            <p className="public-demo-bar-text">
              Bản demo nghiên cứu, phi thương mại. Ảnh bạn tải lên chỉ dùng để phân tích rồi bị xóa,
              không lưu trên máy chủ. Thời gian là giây mô phỏng, không đo trên người thật. Mô hình
              huấn luyện trên BDD100K (giấy phép phi thương mại); YOLO của Ultralytics (AGPL-3.0).{' '}
              <a
                href={SOURCE_CODE_URL}
                target="_blank"
                rel="noopener noreferrer"
                className="public-demo-link"
              >
                Mã nguồn
                <ExternalLink size={12} aria-hidden="true" />
              </a>
            </p>
          </aside>
        )}

        <main id="main-content" className="shell-main">
          <Outlet />
        </main>

        <footer className="shell-footer">
          <span className="footer-brand">
            <Activity size={13} aria-hidden="true" />
            ALCE · Ước lượng công sửa và phân luồng 3 nhánh cho nhãn sơ bộ YOLO
          </span>
          <span>Mọi số giây đều là thời gian mô phỏng từ mô hình chi phí, không phải thời gian đo trên người thật.</span>
        </footer>
      </div>
    </div>
  )
}
