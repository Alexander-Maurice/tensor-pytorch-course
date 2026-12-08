import { useEffect } from 'react'

export function usePageTitle(title: string) {
  useEffect(() => {
    document.title = `${title} · Тензор`
    return () => { document.title = 'Тензор — PyTorch на практике' }
  }, [title])
}
