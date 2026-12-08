import { createContext, useContext, useEffect, useMemo, useState, type ReactNode } from 'react'

const STORAGE_KEY = 'tensor-course-progress-v1'

type ProgressContextValue = {
  completed: Set<string>
  toggle: (id: string) => void
  isComplete: (id: string) => boolean
}

const ProgressContext = createContext<ProgressContextValue | null>(null)

function readProgress() {
  try {
    const stored = localStorage.getItem(STORAGE_KEY)
    return new Set<string>(stored ? JSON.parse(stored) : [])
  } catch {
    return new Set<string>()
  }
}

export function ProgressProvider({ children }: { children: ReactNode }) {
  const [completed, setCompleted] = useState<Set<string>>(readProgress)

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify([...completed]))
    } catch {
      // Курс остаётся полностью доступен, даже если хранилище отключено.
    }
  }, [completed])

  const value = useMemo(() => ({
    completed,
    toggle: (id: string) => {
      setCompleted((current) => {
        const next = new Set(current)
        if (next.has(id)) next.delete(id)
        else next.add(id)
        return next
      })
    },
    isComplete: (id: string) => completed.has(id),
  }), [completed])

  return <ProgressContext.Provider value={value}>{children}</ProgressContext.Provider>
}

// Хук и Provider намеренно живут рядом, чтобы контракт прогресса был в одном месте.
// eslint-disable-next-line react-refresh/only-export-components
export function useProgress() {
  const context = useContext(ProgressContext)
  if (!context) throw new Error('useProgress must be used inside ProgressProvider')
  return context
}
