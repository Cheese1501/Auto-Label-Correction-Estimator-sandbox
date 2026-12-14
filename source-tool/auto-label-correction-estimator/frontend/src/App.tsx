import { lazy, Suspense, type ReactNode } from 'react'
import { createBrowserRouter, Link, Navigate, RouterProvider, useLocation, useParams } from 'react-router-dom'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { StudioProvider } from './studio/context'
import { StudioShell } from './studio/Shell'

// Three areas: Phân tích (batch and image analysis), Công việc (CVAT tasks), Nghiên cứu (evaluation).
const AnalysisStart = lazy(() => import('./studio/pages/AnalysisStart'))
const BatchOverview = lazy(() => import('./studio/pages/BatchOverview'))
const ImageDetail = lazy(() => import('./studio/pages/image/ImageDetail'))
const Work = lazy(() => import('./studio/pages/Work'))
const Research = lazy(() => import('./studio/pages/research/Research'))
const client = new QueryClient({ defaultOptions: { queries: { staleTime: 30_000, retry: false, refetchOnWindowFocus: false } } })
const page = (element: ReactNode) => <Suspense fallback={null}>{element}</Suspense>

/** Old routes (before the three-area structure) keep working: bookmarks and CVAT links. */
function LegacyBatch() {
  const { id = '' } = useParams()
  const { search } = useLocation()
  return <Navigate replace to={`/analysis/${encodeURIComponent(id)}${search}`} />
}
function LegacyImage() {
  const { id = '' } = useParams()
  const { search } = useLocation()
  const query = new URLSearchParams(search)
  const batch = query.get('batch')
  query.delete('batch')
  const rest = query.toString() ? `?${query}` : ''
  return <Navigate replace to={batch ? `/analysis/${encodeURIComponent(batch)}/image/${encodeURIComponent(id)}${rest}` : `/analysis/image/${encodeURIComponent(id)}${rest}`} />
}
function NotFound() {
  return <main className="page"><div className="empty-state"><h1 className="section-title">Không tìm thấy trang</h1>
    <Link to="/analysis" className="button button-secondary">Về Phân tích</Link></div></main>
}

const router = createBrowserRouter([{
  element: <StudioShell />,
  children: [
    { index: true, element: <Navigate replace to="/analysis" /> },
    { path: 'analysis', element: page(<AnalysisStart />) },
    { path: 'analysis/image/:imageId', element: page(<ImageDetail />) },
    { path: 'analysis/:batchId', element: page(<BatchOverview />) },
    { path: 'analysis/:batchId/image/:imageId', element: page(<ImageDetail />) },
    { path: 'work', element: page(<Work />) },
    { path: 'research', element: page(<Research />) },
    { path: 'batch/:id', element: <LegacyBatch /> },
    { path: 'image', element: <Navigate replace to="/analysis" /> },
    { path: 'image/:id', element: <LegacyImage /> },
    { path: '*', element: <NotFound /> },
  ],
}])

export default function App() {
  return <QueryClientProvider client={client}><StudioProvider><RouterProvider router={router} /></StudioProvider></QueryClientProvider>
}
