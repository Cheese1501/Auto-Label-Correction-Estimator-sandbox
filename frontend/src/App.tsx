import { lazy, Suspense } from 'react'
import { BrowserRouter, Link, Route, Routes } from 'react-router-dom'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { Shell } from './components/layout/Shell'
import { Button, Loading, State } from './components/ui'
import { WorkspaceProvider } from './hooks/workspace'
import Overview from './pages/Overview'
const ImageAnalysis = lazy(() => import('./pages/ImageAnalysis'))
const DatasetExplorer = lazy(() => import('./pages/DatasetExplorer'))
const ExperimentResults = lazy(() => import('./pages/ExperimentResults'))
// Development-only mockup gallery; removed from production builds.
const AnalysisMockups = import.meta.env.DEV ? lazy(() => import('./pages/ImageAnalysis/Mockups')) : null
const client = new QueryClient({ defaultOptions: { queries: { staleTime: 30_000, retry: false, refetchOnWindowFocus: false } } })
export default function App() {
  return <QueryClientProvider client={client}><WorkspaceProvider><BrowserRouter><Suspense fallback={<Loading />}><Routes>
    <Route element={<Shell />}>
      <Route index element={<Overview />} />
      <Route path="analysis/:id?" element={<ImageAnalysis />} />
      {AnalysisMockups && <Route path="analysis-mockups" element={<AnalysisMockups />} />}
      <Route path="dataset" element={<DatasetExplorer />} />
      <Route path="experiments" element={<ExperimentResults />} />
      <Route path="*" element={<><State title="Không tìm thấy trang" /><Button asChild><Link to="/">Về trang tổng quan</Link></Button></>} />
    </Route>
  </Routes></Suspense></BrowserRouter></WorkspaceProvider></QueryClientProvider>
}
