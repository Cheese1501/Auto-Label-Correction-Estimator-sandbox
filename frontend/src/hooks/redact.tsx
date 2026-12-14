import { createContext, useContext, useMemo, type ReactNode } from 'react'
import { useSearchParams } from 'react-router-dom'

interface RedactContextValue {
  redacted: boolean
  withRedact: (path: string) => string
}

const RedactContext = createContext<RedactContextValue>({
  redacted: false,
  withRedact: path => path,
})

export function RedactProvider({ children }: { children: ReactNode }) {
  const [searchParams] = useSearchParams()
  const redacted = searchParams.get('redact') === '1'

  const value = useMemo<RedactContextValue>(
    () => ({
      redacted,
      withRedact: (path: string) => {
        if (!redacted) return path
        return path.includes('?') ? `${path}&redact=1` : `${path}?redact=1`
      },
    }),
    [redacted],
  )

  return <RedactContext.Provider value={value}>{children}</RedactContext.Provider>
}

export function useRedact(): RedactContextValue {
  return useContext(RedactContext)
}
