import { createContext, useCallback, useContext, useLayoutEffect, useState, type ReactNode } from 'react'
import { flushSync } from 'react-dom'
import { useQuery } from '@tanstack/react-query'
import { useSearchParams } from 'react-router-dom'
import { api } from './api'
import { TARGETS, type Health, type Target } from './types'

type Theme = 'light' | 'dark'
type Studio = {
  theme: Theme; setTheme: (theme: Theme) => void
  target: Target; setTarget: (target: Target) => void
  health?: Health; online: 'connected' | 'checking' | 'offline'; retry: () => void
}
const Context = createContext<Studio | null>(null)
const isTarget = (value: string | null): value is Target => TARGETS.includes(value as Target)
const THEME_COLOR: Record<Theme, string> = { dark: '#171f2b', light: '#eeedeb' }

export function StudioProvider({ children }: { children: ReactNode }) {
  const [theme, setThemeState] = useState<Theme>(() => localStorage.getItem('alce-studio-theme') === 'light' ? 'light' : 'dark')
  const [target, setTargetState] = useState<Target>(() => { const stored = localStorage.getItem('alce-studio-target'); return isTarget(stored) ? stored : '0.05' })
  const health = useQuery({ queryKey: ['health'], queryFn: api.health, retry: false, refetchInterval: 20_000 })
  useLayoutEffect(() => {
    document.documentElement.dataset.theme = theme
    localStorage.setItem('alce-studio-theme', theme)
    document.querySelector('meta[name="theme-color"]')?.setAttribute('content', THEME_COLOR[theme])
  }, [theme])
  const online = health.data?.status === 'ok' ? 'connected' : health.isPending ? 'checking' : 'offline'
  const setTheme = useCallback((value: Theme) => {
    const apply = () => setThemeState(value)
    // Cross-fade the theme change where the browser supports view transitions.
    const start = (document as Document & { startViewTransition?: (callback: () => void) => unknown }).startViewTransition
    if (start && !matchMedia('(prefers-reduced-motion: reduce)').matches) start.call(document, () => flushSync(apply))
    else apply()
  }, [])
  const setTarget = useCallback((value: Target) => { localStorage.setItem('alce-studio-target', value); setTargetState(value) }, [])
  return <Context.Provider value={{ theme, setTheme, target, setTarget, health: health.data, online, retry: () => { void health.refetch() } }}>{children}</Context.Provider>
}

export function useStudio() {
  const value = useContext(Context)
  if (!value) throw new Error('StudioProvider missing')
  return value
}

/** The quality target of the page: `?target=` in the URL (shareable, Back works), else the stored choice. */
export function useTarget(): [Target, (target: Target) => void] {
  const { target: stored, setTarget: store } = useStudio()
  const [search, setSearch] = useSearchParams()
  const fromUrl = search.get('target')
  const target = isTarget(fromUrl) ? fromUrl : stored
  useLayoutEffect(() => { if (isTarget(fromUrl) && fromUrl !== stored) store(fromUrl) }, [fromUrl, stored, store])
  const setTarget = useCallback((value: Target) => {
    store(value)
    setSearch(previous => { const next = new URLSearchParams(previous); next.set('target', value); return next }, { replace: true })
  }, [store, setSearch])
  return [target, setTarget]
}
