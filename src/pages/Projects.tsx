import { useMemo, useState } from 'react'
import { Link } from 'react-router'
import { ArrowRight, CheckCircle2, Clock3, Code2, Layers3 } from 'lucide-react'
import { projects } from '@/data/course'
import { useProgress } from '@/hooks/useProgress'

const filters = ['Все', 'Изображения', 'Текст', 'Временные ряды', 'Аудио', 'Видео', 'Генерация']

export default function Projects() {
  const [filter, setFilter] = useState('Все')
  const { isComplete } = useProgress()
  const visibleProjects = useMemo(() => filter === 'Все' ? projects : projects.filter(project => project.modality === filter), [filter])

  return (
    <div className="page-shell py-12 sm:py-16">
      <header className="max-w-3xl">
        <div className="mb-5 inline-flex items-center gap-2 text-sm font-semibold text-primary"><Code2 className="size-4" /> Практика от нуля до ссылки</div>
        <h1 className="text-4xl font-extrabold tracking-[-0.04em] sm:text-5xl">Не «ещё один урок»,<br />а готовый проект</h1>
        <p className="mt-5 text-lg leading-8 text-muted-foreground">{projects.length} самостоятельных маршрутов. Каждый заканчивается работающим демо или API — с проверками, типичными ошибками, архивом кода и честным способом публикации.</p>
      </header>

      <div className="mt-10 flex flex-wrap gap-2 border-b border-border pb-8" role="group" aria-label="Фильтр проектов по типу данных">
        {filters.map(item => <button key={item} type="button" onClick={() => setFilter(item)} className={`min-h-11 cursor-pointer rounded-full border px-4 text-sm font-medium transition focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary ${filter === item ? 'border-primary bg-primary text-primary-foreground' : 'border-border bg-card text-muted-foreground hover:border-border-strong hover:text-foreground'}`} aria-pressed={filter === item}>{item}</button>)}
      </div>

      <div className="mt-10 grid gap-6 lg:grid-cols-2">
        {visibleProjects.map(project => {
          const done = isComplete(`project:${project.slug}`)
          return (
            <article key={project.slug} className="group flex flex-col rounded-2xl border border-border bg-card p-6 transition hover:border-border-strong sm:p-8">
              <div className="flex flex-wrap items-center gap-2 text-xs">
                <span className="rounded-full bg-accent px-3 py-1 font-semibold text-accent-foreground">{project.modality}</span>
                <span className="rounded-full bg-surface px-3 py-1 text-muted-foreground">{project.mode}</span>
                <span className="rounded-full bg-surface px-3 py-1 text-muted-foreground">{project.level}</span>
                {done && <span className="inline-flex items-center gap-1 text-success"><CheckCircle2 className="size-3.5" /> Пройден</span>}
              </div>
              <h2 className="mt-5 text-2xl font-bold tracking-tight">{project.title}</h2>
              <p className="mt-3 text-sm leading-6 text-muted-foreground">{project.description}</p>
              <div className="mt-6 border-l-2 border-primary pl-4"><p className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">Финальный результат</p><p className="mt-2 text-sm leading-6">{project.result}</p></div>
              <div className="mt-6 flex flex-wrap gap-2">{project.stack.map(item => <span key={item} className="rounded border border-border px-2 py-1 font-mono text-[11px] text-muted-foreground">{item}</span>)}</div>
              <div className="mt-auto flex items-center justify-between gap-4 border-t border-border pt-6">
                <span className="inline-flex items-center gap-2 text-xs text-muted-foreground"><Clock3 className="size-4" />{project.duration} · {project.steps.length} шагов</span>
                <Link to={`/project/${project.slug}`} className="inline-flex min-h-11 items-center gap-2 rounded-lg px-3 text-sm font-semibold text-primary transition hover:bg-accent focus-visible:outline-2 focus-visible:outline-primary">Открыть проект <ArrowRight className="size-4 transition group-hover:translate-x-1" /></Link>
              </div>
            </article>
          )
        })}
      </div>

      <section className="mt-16 grid gap-6 rounded-2xl bg-surface p-7 sm:p-10 lg:grid-cols-[auto_1fr_auto] lg:items-center">
        <Layers3 className="size-8 text-primary" />
        <div><h2 className="text-xl font-bold">Не знаешь, какой выбрать?</h2><p className="mt-2 text-sm leading-6 text-muted-foreground">Начни с FashionMNIST: он знакомит с полным циклом и не требует мощного компьютера.</p></div>
        <Link to="/project/fashion-classifier" className="inline-flex min-h-12 items-center justify-center gap-2 rounded-lg bg-primary px-5 text-sm font-semibold text-primary-foreground">Начать с основ <ArrowRight className="size-4" /></Link>
      </section>
    </div>
  )
}
