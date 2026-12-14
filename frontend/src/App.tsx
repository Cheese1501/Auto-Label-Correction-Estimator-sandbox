import { lazy, Suspense } from 'react'
import { BrowserRouter, Link, Route, Routes } from 'react-router-dom'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { Shell } from './components/layout/Shell'
import { Button, Loading, State } from './components/ui'
import { useWorkspace, WorkspaceProvider } from './hooks/workspace'
import Overview from './pages/Overview'
const ImageAnalysis = lazy(() => import('./pages/ImageAnalysis'))
const DatasetExplorer = lazy(() => import('./pages/DatasetExplorer'))
const ExperimentResults = lazy(() => import('./pages/ExperimentResults'))
// Development-only mockup gallery; removed from production builds.
const DemoBatches = lazy(() => import('./pages/Demo/Batches'))
const DemoBatch = lazy(() => import('./pages/Demo/BatchPage'))
const DemoImage = lazy(() => import('./pages/Demo/ImagePage'))
const DemoEvidence = lazy(() => import('./pages/Demo/Evidence'))
const DemoPilot = lazy(() => import('./pages/Demo/Pilot'))
const AnalysisMockups = import.meta.env.DEV ? lazy(() => import('./pages/ImageAnalysis/Mockups')) : null
const client = new QueryClient({ defaultOptions: { queries: { staleTime: 30_000, retry: false, refetchOnWindowFocus: false } } })
const notFound = <><State title="Không tìm thấy trang" /><Button asChild><Link to="/">Về trang đầu</Link></Button></>
function AppRoutes() {
  const { health } = useWorkspace()
  const demo = health?.experiment_version === 'three_route' && health.demo === true
  return <Suspense fallback={<Loading />}><Routes>
    <Route element={<Shell />}>
      {demo ? <>
        <Route index element={<DemoBatches />} />
        <Route path="lo/:batchId" element={<DemoBatch />} />
        <Route path="lo/:batchId/anh/:imageId" element={<DemoImage />} />
        <Route path="so-lieu" element={<DemoEvidence />} />
        <Route path="pilot" element={<DemoPilot />} />
      </> : <>
        <Route index element={<Overview />} />
        <Route path="analysis/:id?" element={<ImageAnalysis />} />
        {AnalysisMockups && <Route path="analysis-mockups" element={<AnalysisMockups />} />}
        <Route path="dataset" element={<DatasetExplorer />} />
        <Route path="experiments" element={<ExperimentResults />} />
      </>}
      <Route path="*" element={notFound} />
    </Route>
  </Routes></Suspense>
}
export default function App() {
  return <QueryClientProvider client={client}><WorkspaceProvider><BrowserRouter><AppRoutes /></BrowserRouter></WorkspaceProvider></QueryClientProvider>
}
