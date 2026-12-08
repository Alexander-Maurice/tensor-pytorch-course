import { Link } from 'react-router'
import { ArrowLeft, Boxes } from 'lucide-react'
import { usePageTitle } from '@/hooks/usePageTitle'

export default function NotFound() {
  usePageTitle('Страница не найдена')
  return (
    <div className="page-shell grid min-h-[65dvh] place-items-center py-16 text-center">
      <div><Boxes className="mx-auto size-10 text-primary" /><p className="mt-6 font-mono text-sm text-primary">404 / shape mismatch</p><h1 className="mt-3 text-4xl font-bold tracking-tight">Такого тензора нет</h1><p className="mt-4 max-w-md text-muted-foreground">Возможно, ссылка устарела или в адресе опечатка. Весь курс доступен с главной страницы.</p><Link to="/" className="mt-8 inline-flex min-h-12 items-center gap-2 rounded-lg bg-primary px-6 text-sm font-semibold text-primary-foreground"><ArrowLeft className="size-4" /> На главную</Link></div>
    </div>
  )
}
