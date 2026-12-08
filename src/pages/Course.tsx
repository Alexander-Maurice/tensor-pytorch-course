import { Link } from 'react-router'
import { ArrowRight, Check, CheckCircle2, Clock3, Route } from 'lucide-react'
import { lessons } from '@/data/course'
import { modules } from '@/data/modules'
import { useProgress } from '@/hooks/useProgress'

export default function Course() {
  const { isComplete, completed } = useProgress()
  const lessonCount = lessons.filter(lesson => isComplete(`lesson:${lesson.slug}`)).length
  const percentage = Math.round((lessonCount / lessons.length) * 100)

  return (
    <div className="page-shell py-12 sm:py-16">
      <header className="grid gap-10 border-b border-border pb-14 lg:grid-cols-[1fr_22rem] lg:items-end">
        <div>
          <div className="mb-5 inline-flex items-center gap-2 text-sm font-semibold text-primary"><Route className="size-4" /> Учебный маршрут</div>
          <h1 className="max-w-3xl text-4xl font-extrabold tracking-[-0.04em] sm:text-5xl">Программа без пробелов и скачков</h1>
          <p className="mt-5 max-w-2xl text-lg leading-8 text-muted-foreground">{lessons.length} уроков по 20–55 минут. Можно идти подряд или открыть нужную тему — внутри каждого урока есть цель, код и задание.</p>
        </div>
        <div className="rounded-2xl border border-border bg-card p-6">
          <div className="flex items-end justify-between"><div><p className="text-sm text-muted-foreground">Твой прогресс</p><p className="mt-1 text-3xl font-bold">{lessonCount}<span className="text-lg text-muted-foreground"> / {lessons.length}</span></p></div><span className="text-2xl font-bold text-primary">{percentage}%</span></div>
          <div className="mt-5 h-2 overflow-hidden rounded-full bg-secondary"><div className="h-full rounded-full bg-primary transition-all" style={{ width: `${percentage}%` }} /></div>
          <p className="mt-3 text-xs leading-5 text-muted-foreground">Отметки сохраняются локально. Проектов отмечено: {completed.size - lessonCount}.</p>
        </div>
      </header>

      <div className="mt-14 space-y-16">
        {modules.map(module => {
          const moduleLessons = lessons.filter(lesson => lesson.module === module.id)
          return (
            <section key={module.id} id={`module-${module.id}`} className="grid gap-7 lg:grid-cols-[20rem_1fr]">
              <div>
                <span className="font-mono text-sm font-semibold text-primary">МОДУЛЬ 0{module.id}</span>
                <h2 className="mt-3 text-2xl font-bold tracking-tight">{module.title}</h2>
                <p className="mt-2 text-sm font-medium text-muted-foreground">{module.subtitle}</p>
                <p className="mt-4 max-w-sm text-sm leading-6 text-muted-foreground">{module.description}</p>
              </div>
              <div className="divide-y divide-border border-y border-border">
                {moduleLessons.map((lesson, index) => {
                  const done = isComplete(`lesson:${lesson.slug}`)
                  return (
                    <Link key={lesson.slug} to={`/lesson/${lesson.slug}`} className="group grid gap-4 py-5 sm:grid-cols-[2rem_1fr_auto] sm:items-center">
                      <span className={`grid size-7 place-items-center rounded-full ${done ? 'bg-success text-primary-foreground' : 'bg-surface text-muted-foreground'}`}>
                        {done ? <Check className="size-4" /> : <span className="font-mono text-xs">{index + 1}</span>}
                      </span>
                      <span><span className="block font-semibold transition group-hover:text-primary">{lesson.title}</span><span className="mt-1 block text-sm leading-6 text-muted-foreground">{lesson.description}</span></span>
                      <span className="flex items-center gap-4 text-xs text-muted-foreground"><span className="inline-flex items-center gap-1.5"><Clock3 className="size-3.5" />{lesson.duration} мин</span><ArrowRight className="size-4 transition group-hover:translate-x-1 group-hover:text-primary" /></span>
                    </Link>
                  )
                })}
              </div>
            </section>
          )
        })}
      </div>

      <section className="mt-20 flex flex-col items-start justify-between gap-6 rounded-2xl border border-border bg-surface p-7 sm:p-10 md:flex-row md:items-center">
        <div><p className="flex items-center gap-2 text-sm font-semibold text-primary"><CheckCircle2 className="size-4" /> Следующий шаг</p><h2 className="mt-3 text-2xl font-bold">Знания закрепляются проектом</h2><p className="mt-2 max-w-xl text-sm leading-6 text-muted-foreground">Выбери тип данных и пройди путь от датасета до публичного Gradio Space.</p></div>
        <Link to="/projects" className="inline-flex min-h-12 shrink-0 items-center gap-2 rounded-lg bg-primary px-6 text-sm font-semibold text-primary-foreground">Выбрать проект <ArrowRight className="size-4" /></Link>
      </section>
    </div>
  )
}
