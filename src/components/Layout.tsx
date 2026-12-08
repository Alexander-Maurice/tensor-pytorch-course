import { useEffect, useMemo, useState } from 'react'
import { Link, NavLink, Outlet, useLocation } from 'react-router'
import * as Dialog from '@radix-ui/react-dialog'
import { useTheme } from 'next-themes'
import {
  ArrowRight,
  BookOpen,
  Boxes,
  Code2,
  ExternalLink,
  Menu,
  Moon,
  Search,
  Sun,
  X,
} from 'lucide-react'
import { lessons, projects } from '@/data/course'
import { useProgress } from '@/hooks/useProgress'

const navigation = [
  { to: '/course', label: 'Программа' },
  { to: '/projects', label: 'Проекты' },
  { to: '/cheatsheet', label: 'Шпаргалка' },
]

export function Layout() {
  const [searchOpen, setSearchOpen] = useState(false)
  const [menuOpen, setMenuOpen] = useState(false)
  const [query, setQuery] = useState('')
  const location = useLocation()
  const { resolvedTheme, setTheme } = useTheme()
  const { completed } = useProgress()

  useEffect(() => {
    window.scrollTo({ top: 0, behavior: 'instant' })
  }, [location.pathname])

  useEffect(() => {
    function onKeyDown(event: KeyboardEvent) {
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === 'k') {
        event.preventDefault()
        setSearchOpen((open) => !open)
      }
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [])

  const results = useMemo(() => {
    const normalized = query.trim().toLowerCase()
    if (!normalized) return [...lessons.slice(0, 4).map(item => ({ ...item, kind: 'Урок', path: `/lesson/${item.slug}` })), ...projects.slice(0, 2).map(item => ({ ...item, kind: 'Проект', path: `/project/${item.slug}` }))]
    const lessonResults = lessons
      .filter(item => `${item.title} ${item.description} ${item.outcomes.join(' ')}`.toLowerCase().includes(normalized))
      .map(item => ({ ...item, kind: 'Урок', path: `/lesson/${item.slug}` }))
    const projectResults = projects
      .filter(item => `${item.title} ${item.description} ${item.stack.join(' ')}`.toLowerCase().includes(normalized))
      .map(item => ({ ...item, kind: 'Проект', path: `/project/${item.slug}` }))
    return [...lessonResults, ...projectResults].slice(0, 8)
  }, [query])

  const totalItems = lessons.length + projects.length
  const progress = Math.round((completed.size / totalItems) * 100)

  return (
    <div className="min-h-dvh bg-background text-foreground">
      <a href="#main-content" className="fixed left-4 top-3 z-50 -translate-y-20 rounded-md bg-primary px-4 py-2 text-sm font-semibold text-primary-foreground transition focus:translate-y-0">К содержанию</a>
      <header className="sticky top-0 z-40 border-b border-border/80 bg-background/90 backdrop-blur-xl">
        <div className="mx-auto flex h-16 max-w-[1440px] items-center gap-4 px-4 sm:px-6 lg:px-10">
          <Link to="/" className="flex min-h-11 shrink-0 items-center gap-2.5 rounded-md focus-visible:outline-2 focus-visible:outline-offset-4 focus-visible:outline-primary" aria-label="Тензор — на главную">
            <span className="grid size-8 place-items-center rounded-lg bg-primary text-primary-foreground"><Boxes className="size-5" /></span>
            <span className="text-lg font-bold tracking-tight">тензор<span className="text-primary">.</span></span>
          </Link>

          <nav className="ml-6 hidden items-center gap-1 md:flex" aria-label="Основная навигация">
            {navigation.map(item => (
              <NavLink key={item.to} to={item.to} className={({ isActive }) => `rounded-md px-3 py-2 text-sm font-medium transition hover:bg-surface-hover focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary ${isActive ? 'text-foreground' : 'text-muted-foreground'}`}>
                {item.label}
              </NavLink>
            ))}
          </nav>

          <div className="ml-auto flex items-center gap-1.5">
            <button type="button" onClick={() => setSearchOpen(true)} className="flex min-h-10 cursor-pointer items-center gap-2 rounded-lg border border-border bg-surface px-3 text-sm text-muted-foreground transition hover:border-border-strong hover:text-foreground focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary" aria-label="Поиск по курсу">
              <Search className="size-4" />
              <span className="hidden lg:inline">Поиск по курсу</span>
              <kbd className="hidden rounded border border-border bg-background px-1.5 py-0.5 font-sans text-[10px] lg:inline">⌘ K</kbd>
            </button>
            <button type="button" onClick={() => setTheme(resolvedTheme === 'dark' ? 'light' : 'dark')} className="grid size-10 cursor-pointer place-items-center rounded-lg text-muted-foreground transition hover:bg-surface-hover hover:text-foreground focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary" aria-label={resolvedTheme === 'dark' ? 'Включить светлую тему' : 'Включить тёмную тему'}>
              {resolvedTheme === 'dark' ? <Sun className="size-4" /> : <Moon className="size-4" />}
            </button>
            <button type="button" onClick={() => setMenuOpen(true)} className="grid size-10 cursor-pointer place-items-center rounded-lg text-muted-foreground transition hover:bg-surface-hover hover:text-foreground focus-visible:outline-2 focus-visible:outline-primary md:hidden" aria-label="Открыть меню"><Menu className="size-5" /></button>
          </div>
        </div>
      </header>

      <main id="main-content"><Outlet /></main>

      <footer className="border-t border-border bg-surface">
        <div className="mx-auto grid max-w-[1440px] gap-10 px-5 py-12 sm:px-6 md:grid-cols-[1.4fr_1fr_1fr] lg:px-10">
          <div className="max-w-sm">
            <Link to="/" className="inline-flex items-center gap-2 font-bold"><Boxes className="size-5 text-primary" /> тензор<span className="text-primary">.</span></Link>
            <p className="mt-4 text-sm leading-6 text-muted-foreground">Практический курс по PyTorch для тех, кто знает Python и хочет понимать нейросети, а не копировать магические заклинания.</p>
            <div className="mt-5 flex items-center gap-2 text-xs text-muted-foreground"><span className="h-1.5 flex-1 overflow-hidden rounded-full bg-border"><span className="block h-full bg-primary transition-all" style={{ width: `${progress}%` }} /></span><span>{progress}%</span></div>
          </div>
          <div>
            <p className="mb-4 text-sm font-semibold">Продолжить</p>
            <div className="flex flex-col items-start gap-3 text-sm text-muted-foreground">
              <Link className="transition hover:text-primary" to="/course">Все {lessons.length} уроков</Link>
              <Link className="transition hover:text-primary" to="/projects">{projects.length} проектов</Link>
              <Link className="transition hover:text-primary" to="/cheatsheet">Шпаргалка PyTorch</Link>
            </div>
          </div>
          <div>
            <p className="mb-4 text-sm font-semibold">Первоисточники</p>
            <div className="flex flex-col items-start gap-3 text-sm text-muted-foreground">
              <a className="inline-flex items-center gap-1.5 transition hover:text-primary" href="https://docs.pytorch.org/tutorials/" target="_blank" rel="noreferrer">PyTorch <ExternalLink className="size-3" /></a>
              <a className="inline-flex items-center gap-1.5 transition hover:text-primary" href="https://course.fast.ai/" target="_blank" rel="noreferrer">fast.ai <ExternalLink className="size-3" /></a>
              <a className="inline-flex items-center gap-1.5 transition hover:text-primary" href="https://huggingface.co/docs" target="_blank" rel="noreferrer">Hugging Face <ExternalLink className="size-3" /></a>
              <a className="inline-flex items-center gap-1.5 transition hover:text-primary" href="https://www.gradio.app/docs" target="_blank" rel="noreferrer">Gradio <ExternalLink className="size-3" /></a>
            </div>
          </div>
        </div>
        <div className="border-t border-border px-5 py-5 text-center text-xs text-muted-foreground">Код можно копировать. Прогресс хранится только в этом браузере.</div>
      </footer>

      <Dialog.Root open={searchOpen} onOpenChange={(open) => { setSearchOpen(open); if (!open) setQuery('') }}>
        <Dialog.Portal>
          <Dialog.Overlay className="fixed inset-0 z-50 bg-overlay backdrop-blur-sm data-[state=closed]:animate-out data-[state=open]:animate-in data-[state=closed]:fade-out data-[state=open]:fade-in" />
          <Dialog.Content className="fixed left-1/2 top-[12%] z-50 max-h-[76dvh] w-[calc(100%-2rem)] max-w-2xl -translate-x-1/2 overflow-hidden rounded-2xl border border-border bg-popover shadow-modal focus:outline-none data-[state=closed]:animate-out data-[state=open]:animate-in data-[state=closed]:fade-out data-[state=open]:fade-in">
            <Dialog.Title className="sr-only">Поиск по курсу</Dialog.Title>
            <Dialog.Description className="sr-only">Найдите урок или проект по названию, теме или технологии</Dialog.Description>
            <div className="flex items-center gap-3 border-b border-border px-5">
              <Search className="size-5 shrink-0 text-muted-foreground" />
              <input autoFocus value={query} onChange={event => setQuery(event.target.value)} placeholder="Например: тензоры, видео или Gradio" className="h-16 min-w-0 flex-1 bg-transparent text-base outline-none placeholder:text-muted-foreground" />
              <Dialog.Close className="grid size-9 cursor-pointer place-items-center rounded-md text-muted-foreground hover:bg-surface-hover hover:text-foreground focus-visible:outline-2 focus-visible:outline-primary" aria-label="Закрыть поиск"><X className="size-4" /></Dialog.Close>
            </div>
            <div className="max-h-[calc(76dvh-4rem)] overflow-y-auto p-3">
              <p className="px-3 py-2 text-xs font-medium uppercase tracking-wider text-muted-foreground">{query ? `Найдено: ${results.length}` : 'Быстрый переход'}</p>
              {results.length > 0 ? results.map(result => (
                <Link key={result.path} to={result.path} onClick={() => { setSearchOpen(false); setQuery('') }} className="group flex items-center gap-4 rounded-xl px-3 py-3 transition hover:bg-surface-hover focus-visible:outline-2 focus-visible:outline-primary">
                  <span className="grid size-10 shrink-0 place-items-center rounded-lg bg-surface text-muted-foreground group-hover:text-primary">{result.kind === 'Урок' ? <BookOpen className="size-5" /> : <Code2 className="size-5" />}</span>
                  <span className="min-w-0 flex-1"><span className="block truncate text-sm font-semibold">{result.title}</span><span className="mt-0.5 block truncate text-xs text-muted-foreground">{result.kind} · {result.description}</span></span>
                  <ArrowRight className="size-4 shrink-0 text-muted-foreground transition group-hover:translate-x-0.5 group-hover:text-primary" />
                </Link>
              )) : <div className="px-4 py-12 text-center"><p className="font-medium">Ничего не найдено</p><p className="mt-2 text-sm text-muted-foreground">Попробуй слово «текст», «GAN» или «данные».</p></div>}
            </div>
          </Dialog.Content>
        </Dialog.Portal>
      </Dialog.Root>

      <Dialog.Root open={menuOpen} onOpenChange={setMenuOpen}>
        <Dialog.Portal>
          <Dialog.Overlay className="fixed inset-0 z-50 bg-overlay backdrop-blur-sm" />
          <Dialog.Content className="fixed inset-y-0 right-0 z-50 w-[min(22rem,90vw)] border-l border-border bg-background p-6 shadow-modal focus:outline-none">
            <div className="flex items-center justify-between"><Dialog.Title className="text-lg font-bold">Навигация</Dialog.Title><Dialog.Close className="grid size-11 cursor-pointer place-items-center rounded-lg hover:bg-surface-hover focus-visible:outline-2 focus-visible:outline-primary" aria-label="Закрыть меню"><X className="size-5" /></Dialog.Close></div>
            <Dialog.Description className="mt-2 text-sm text-muted-foreground">Выбери раздел курса</Dialog.Description>
            <nav className="mt-8 flex flex-col gap-2">
              <Link to="/" onClick={() => setMenuOpen(false)} className="rounded-lg px-4 py-3 font-medium hover:bg-surface-hover">Главная</Link>
              {navigation.map(item => <Link key={item.to} to={item.to} onClick={() => setMenuOpen(false)} className="rounded-lg px-4 py-3 font-medium hover:bg-surface-hover">{item.label}</Link>)}
            </nav>
            <Link to="/lesson/start" onClick={() => setMenuOpen(false)} className="mt-8 flex min-h-12 items-center justify-center gap-2 rounded-lg bg-primary px-4 font-semibold text-primary-foreground">Начать учиться <ArrowRight className="size-4" /></Link>
          </Dialog.Content>
        </Dialog.Portal>
      </Dialog.Root>
    </div>
  )
}
