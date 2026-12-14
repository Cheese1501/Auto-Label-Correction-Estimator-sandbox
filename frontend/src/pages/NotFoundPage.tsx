import { Link } from 'react-router-dom'
import { ScanSearch } from 'lucide-react'
import { useRedact } from '../hooks/redact'
import { Button } from '../components/ui'

export default function NotFoundPage() {
  const { withRedact } = useRedact()

  return (
    <section className="card not-found-card" aria-labelledby="not-found-title">
      <span className="not-found-code mono">404</span>
      <h1 id="not-found-title">Không tìm thấy trang</h1>
      <p>Đường dẫn bạn vừa mở không tồn tại trong giao diện ALCE.</p>
      <Button asChild variant="primary">
        <Link to={withRedact('/')}>
          <ScanSearch size={16} aria-hidden="true" />
          Quay về trang Phân tích ảnh
        </Link>
      </Button>
    </section>
  )
}
