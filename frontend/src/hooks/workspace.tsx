import { createContext, useContext, useEffect, useLayoutEffect, useRef, useState, type ReactNode } from 'react'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import { liveApi, type Health } from '../services/api'
import { mockApi } from '../services/mockApi'
import type { Cvat, ImageResult } from '../types/domain'

type Mode = 'demo' | 'live'
type Theme = 'light' | 'dark'
type Workspace = {
  mode: Mode; setMode: (mode: Mode) => void
  theme: Theme; setTheme: (theme: Theme) => void
  health?: Health; healthState: 'connected' | 'offline' | 'checking' | 'demo'
  retryHealth: () => void; healthRefreshing: boolean
  uploaded: ImageResult[]; addUpload: (result: ImageResult) => void
  sync: Record<string, Cvat>; setSync: (cvat: Record<string, Cvat>) => void
}
const Context = createContext<Workspace | null>(null)
export function WorkspaceProvider({ children }: { children: ReactNode }) {
  const [mode, changeMode] = useState<Mode>(() => localStorage.getItem('alce-mode') === 'live' ? 'live' : 'demo')
  const [theme, setTheme] = useState<Theme>(() => localStorage.getItem('alce-theme') === 'light' ? 'light' : 'dark')
  const [uploaded, setUploaded] = useState<ImageResult[]>([])
  const [sync, setSync] = useState<Record<string, Cvat>>({})
  const cache = useQueryClient()
  const wasOffline = useRef(false)
  const health = useQuery({ queryKey: ['health'], queryFn: liveApi.health, enabled: mode === 'live', retry: false, refetchInterval: 15_000, refetchOnWindowFocus: true })
  useLayoutEffect(() => {
    document.documentElement.dataset.theme = theme
    document.querySelector('meta[name="theme-color"]')?.setAttribute('content', theme === 'light' ? '#f2f4fa' : '#0c0f17')
    localStorage.setItem('alce-theme', theme)
  }, [theme])
  const state = mode === 'demo' ? 'demo' : health.isError ? 'offline' : health.data?.status === 'ok' ? 'connected' : health.isPending ? 'checking' : 'offline'
  useEffect(() => {
    if (state === 'offline') wasOffline.current = true
    if (state === 'connected' && wasOffline.current) {
      wasOffline.current = false
      void cache.invalidateQueries({ queryKey: ['live'] })
    }
  }, [state, cache])
  return <Context.Provider value={{
    mode, setMode: value => { changeMode(value); localStorage.setItem('alce-mode', value) }, theme,
    setTheme,
    health: health.data, healthState: state,
    healthRefreshing: health.isFetching, retryHealth: () => { void health.refetch() },
    uploaded, addUpload: result => setUploaded(previous => [result, ...previous.filter(item => item.id !== result.id)]),
    sync, setSync: results => setSync(previous => ({ ...previous, ...results })),
  }}>{children}</Context.Provider>
}
export function useWorkspace() {
  const workspace = useContext(Context)
  if (!workspace) throw new Error('Workspace provider missing')
  return workspace
}
export function useDataApi() {
  return useWorkspace().mode === 'demo' ? mockApi : liveApi
}
