import { lazy, Suspense } from 'react'
import { BrowserRouter, Route, Routes } from 'react-router-dom'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { ThemeProvider } from './hooks/theme'
import { RedactProvider } from './hooks/redact'
import { Shell } from './components/layout/Shell'
import AnalyzePage from './pages/AnalyzePage'

const ResultsPage = lazy(() => import('./pages/ResultsPage'))
const HowItWorksPage = lazy(() => import('./pages/HowItWorksPage'))
const NotFoundPage = lazy(() => import('./pages/NotFoundPage'))

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      staleTime: 30_000,
      retry: false,
      refetchOnWindowFocus: false,
    },
  },
})

function PageFallback() {
  return (
    <div className="page-loading" role="status" aria-label="Đang tải trang">
      <div className="skeleton-bar" />
      <div className="skeleton-grid">
        <div className="skeleton-card" />
        <div className="skeleton-card" />
      </div>
    </div>
  )
}

export default function App() {
  return (
    <QueryClientProvider client={queryClient}>
      <ThemeProvider>
        <BrowserRouter>
          <RedactProvider>
            <Suspense fallback={<PageFallback />}>
              <Routes>
                <Route element={<Shell />}>
                  <Route index element={<AnalyzePage />} />
                  <Route path="results" element={<ResultsPage />} />
                  <Route path="how-it-works" element={<HowItWorksPage />} />
                  <Route path="*" element={<NotFoundPage />} />
                </Route>
              </Routes>
            </Suspense>
          </RedactProvider>
        </BrowserRouter>
      </ThemeProvider>
    </QueryClientProvider>
  )
}
