import { useEffect, useRef, useState } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { ChevronLeft, ChevronRight, Database, FlaskConical, ImageUp, Upload } from 'lucide-react'
import { useNavigate, useParams } from 'react-router-dom'
import { Badge, Button, Loading, PageHeader, State } from '../../components/ui'
import { AnalysisLayout } from './AnalysisLayout'
import { decodeImage, liveApi } from '../../services/api'
import { useDataApi, useWorkspace } from '../../hooks/workspace'
import { defaultFilters } from '../../types/domain'
import { routeLabel } from '../../utils/labels'
import { imageSource, imageSourceLabel } from '../../utils/costComparison'

export default function ImageAnalysis() {
  const { id } = useParams()
  const navigate = useNavigate()
  const { mode, health, uploaded, addUpload } = useWorkspace()
  const api = useDataApi()
  const cache = useQueryClient()
  const input = useRef<HTMLInputElement>(null)
  const [preview, setPreview] = useState<{ url: string; name: string }>()
  useEffect(() => () => { if (preview) URL.revokeObjectURL(preview.url) }, [preview])
  const library = useQuery({ queryKey: [mode, 'analysis-picker'], queryFn: () => api.browse({ filters: defaultFilters, page: 0, size: 30, sort: '', desc: false }) })
  const uploads = mode === 'live' ? uploaded : []
  const items = [...uploads, ...(library.data?.items.filter(item => !uploads.some(upload => upload.id === item.id)) ?? [])]
  const target = id ?? items[0]?.id
  const uploadedImage = uploads.find(image => image.id === target)
  const query = useQuery({
    queryKey: [mode, 'image', target], queryFn: () => api.image(target!),
    enabled: Boolean(target && (!uploadedImage || (health?.web_extensions && target.startsWith('upload-')))),
  })
  const image = query.data ?? uploadedImage
  const position = items.findIndex(item => item.id === target)
  const source = image ? imageSource(image, mode) : mode === 'demo' ? 'demo' : undefined
  const SourceIcon = source === 'demo' ? FlaskConical : source === 'upload' ? ImageUp : Database
  const upload = useMutation({ mutationFn: async (file: File) => {
    if (mode === 'demo') {
      await decodeImage(file)
      setPreview({ name: file.name, url: URL.createObjectURL(file) })
      return
    }
    const result = await liveApi.predict(file, health)
    addUpload(result)
    void cache.invalidateQueries({ queryKey: ['live', 'dataset'] })
    void cache.invalidateQueries({ queryKey: ['live', 'analysis-picker'] })
    setPreview(undefined)
    navigate('/analysis/' + encodeURIComponent(result.id))
  } })
  const move = (direction: number) => {
    const item = items[position + direction]
    if (position >= 0 && item) { setPreview(undefined); navigate('/analysis/' + encodeURIComponent(item.id)) }
  }
  useEffect(() => {
    function useArrow(event: KeyboardEvent) {
      if (event.altKey || event.ctrlKey || event.metaKey || /INPUT|SELECT|TEXTAREA|BUTTON/.test((event.target as HTMLElement).tagName)) return
      if (event.key === 'ArrowLeft') move(-1)
      if (event.key === 'ArrowRight') move(1)
    }
    window.addEventListener('keydown', useArrow)
    return () => window.removeEventListener('keydown', useArrow)
  })
  return <>
    <PageHeader title="Phân tích ảnh" subtitle="Xem phương án đề xuất, chi phí ước tính và thao tác sửa dự kiến cho từng ảnh." action={<><input ref={input} type="file" accept="image/jpeg,image/png" hidden onChange={e => { const file = e.target.files?.[0]; if (file) upload.mutate(file); e.target.value = '' }} /><Button variant={image ? 'outline' : 'default'} onClick={() => input.current?.click()} disabled={upload.isPending}><Upload size={16} />{upload.isPending ? 'Đang phân tích…' : 'Tải ảnh lên'}</Button></>} />
    <div className="analysis-toolbar"><div>{source && <Badge tone={source === 'demo' ? 'purple' : source === 'upload' ? 'amber' : 'blue'}><SourceIcon size={13} aria-hidden="true" /> {imageSourceLabel[source]}{source === 'upload' && ' · chưa có nhãn chuẩn'}</Badge>}<select aria-label="Chọn ảnh BDD100K" value={position >= 0 ? target : ''} onChange={e => { if (e.target.value) { setPreview(undefined); navigate('/analysis/' + encodeURIComponent(e.target.value)) } }}>
      <option value="">Chọn ảnh</option>{items.map(item => <option key={item.id} value={item.id}>{item.id} · {routeLabel[item.estimate.route]}</option>)}
    </select><span className="muted">{position >= 0 ? (position + 1) + ' / ' + items.length : ''}</span></div>
      <div><Button size="icon" aria-label="Ảnh trước" disabled={position <= 0} onClick={() => move(-1)}><ChevronLeft size={17} /></Button><Button size="icon" aria-label="Ảnh tiếp theo" disabled={position < 0 || position >= items.length - 1} onClick={() => move(1)}><ChevronRight size={17} /></Button></div>
    </div>
    {upload.isPending && <p className="upload-status" role="status">Đang phân tích ảnh tải lên. Máy chủ cần chạy YOLO và mô hình ước tính nên có thể mất vài giây.</p>}
    {upload.isError && <State title="Không xử lý được ảnh đã tải lên" description={upload.error.message} retry={() => upload.variables && upload.mutate(upload.variables)} />}
    {preview ? <div className="panel preview-upload"><img src={preview.url} alt={preview.name} /><div><strong>{preview.name}</strong><p>Chế độ minh họa chỉ hiển thị ảnh xem trước. Chọn chế độ kết nối API để phân tích ảnh này.</p><Button onClick={() => setPreview(undefined)}>Quay lại ảnh mẫu</Button></div></div> :
      image ? <AnalysisLayout image={image} /> : query.isError ? <State title="Không tải được kết quả phân tích" description={query.error.message} retry={() => query.refetch()} /> :
        library.isPending || target ? <Loading /> : <State title="Tải ảnh lên để bắt đầu" description={library.isError ? library.error.message : 'Bạn cũng có thể chọn một ảnh BDD100K khi dữ liệu đánh giá đã sẵn sàng.'} retry={library.isError ? () => library.refetch() : undefined} />}
  </>
}
