import { Link } from 'react-router'
import { ArrowRight, BookOpenCheck, Check, CheckCircle2, Clock3, Route } from 'lucide-react'
import { lessons } from '@/data/course'
import { modules } from '@/data/modules'
import { bookSources, modernUpdates } from '@/data/bookCoverage'
import { useProgress } from '@/hooks/useProgress'

export default function Course() {
  const { isComplete, completed } = useProgress()
  const lessonCount = lessons.filter(lesson => isComplete(`lesson:${lesson.slug}`)).length
  const percentage = Math.round((lessonCount / lessons.length) * 100)
  const mainLessons = lessons.filter(lesson => lesson.module < 9).length

  return (
    <div className="page-shell py-12 sm:py-16">
      <header className="grid gap-10 border-b border-border pb-14 lg:grid-cols-[1fr_22rem] lg:items-end">
        <div>
          <div className="mb-5 inline-flex items-center gap-2 text-sm font-semibold text-primary"><Route className="size-4" /> Учебный маршрут</div>
          <h1 className="max-w-3xl text-4xl font-extrabold tracking-[-0.04em] sm:text-5xl">Две книги. Один понятный маршрут.</h1>
          <p className="mt-5 max-w-2xl text-lg leading-8 text-muted-foreground">{mainLessons} основных уроков в 8 модулях и {lessons.length - mainLessons} дополнительных. В каждом: зачем действуем, код, ожидаемый результат, ошибки и практика.</p>
        </div>
        <div className="rounded-2xl border border-border bg-card p-6">
          <div className="flex items-end justify-between"><div><p className="text-sm text-muted-foreground">Твой прогресс</p><p className="mt-1 text-3xl font-bold">{lessonCount}<span className="text-lg text-muted-foreground"> / {lessons.length}</span></p></div><span className="text-2xl font-bold text-primary">{percentage}%</span></div>
          <div className="mt-5 h-2 overflow-hidden rounded-full bg-secondary"><div className="h-full rounded-full bg-primary transition-all" style={{ width: `${percentage}%` }} /></div>
          <p className="mt-3 text-xs leading-5 text-muted-foreground">Отметки сохраняются локально. Проектов отмечено: {completed.size - lessonCount}.</p>
        </div>
      </header>

      <section id="sources" className="border-b border-border py-14" aria-labelledby="sources-title">
        <div className="flex items-center gap-2 text-sm font-semibold text-primary"><BookOpenCheck className="size-4" /> Карта источников</div>
        <h2 id="sources-title" className="mt-3 text-3xl font-bold tracking-tight">Ничего важного не потеряно между главами</h2>
        <p className="mt-4 max-w-3xl leading-7 text-muted-foreground">Порядок книг не склеен механически. Повторы объединены, а недостающие причинно-следственные шаги добавлены. Открой книгу, чтобы увидеть все 35 глав и связанные уроки.</p>
        <div className="mt-8 grid gap-6 lg:grid-cols-2">
          {bookSources.map(book => (
            <article key={book.id} className="rounded-2xl border border-border bg-card p-6 sm:p-7">
              <p className="text-sm font-semibold text-primary">{book.author}</p>
              <h3 className="mt-3 text-xl font-bold leading-7">{book.title}</h3>
              <p className="mt-3 text-sm leading-6 text-muted-foreground">{book.role}</p>
              <details className="mt-5 border-t border-border pt-4">
                <summary className="min-h-11 cursor-pointer py-2 text-sm font-semibold focus-visible:outline-2 focus-visible:outline-primary">Показать карту: {book.chapters.length} глав → уроки</summary>
                <div className="mt-3 divide-y divide-border">
                  {book.chapters.map(chapter => (
                    <section key={chapter.number} className="py-5" data-book-chapter={`${book.id}-${chapter.number}`}>
                      <h4 className="text-sm font-semibold leading-6"><span className="mr-2 font-mono text-primary">{String(chapter.number).padStart(2, '0')}</span>{chapter.title}</h4>
                      <p className="mt-2 text-xs leading-5 text-muted-foreground">{chapter.topics.join(' · ')}</p>
                      <div className="mt-3 flex flex-wrap gap-2">
                        {chapter.lessonSlugs.map(slug => {
                          const lesson = lessons.find(item => item.slug === slug)!
                          return <Link key={slug} to={`/lesson/${slug}`} className="inline-flex min-h-9 items-center rounded-md bg-surface px-3 text-xs font-medium transition hover:bg-surface-hover hover:text-primary focus-visible:outline-2 focus-visible:outline-primary">{lesson.title}</Link>
                        })}
                      </div>
                    </section>
                  ))}
                </div>
              </details>
            </article>
          ))}
        </div>
        <div className="mt-8 rounded-2xl bg-surface p-6 sm:p-7">
          <h3 className="font-bold">Где курс сознательно обновляет книги</h3>
          <div className="mt-5 grid gap-5 lg:grid-cols-3">
            {modernUpdates.map(update => <div key={update.old}><p className="text-sm font-semibold">{update.old}</p><p className="mt-2 text-sm leading-6 text-muted-foreground">{update.now}</p></div>)}
          </div>
        </div>
      </section>

      <div className="mt-14 space-y-16">
        {modules.map(module => {
          const moduleLessons = lessons.filter(lesson => lesson.module === module.id)
          return (
            <section key={module.id} id={`module-${module.id}`} className="grid gap-7 lg:grid-cols-[20rem_1fr]">
              <div>
                <div className="flex flex-wrap items-center gap-3"><span className="font-mono text-sm font-semibold text-primary">МОДУЛЬ {String(module.id).padStart(2, '0')}</span>{module.id === 9 && <span className="rounded-full bg-surface px-2.5 py-1 text-[11px] font-semibold text-muted-foreground">ПО ЖЕЛАНИЮ</span>}</div>
                <h2 className="mt-3 text-2xl font-bold tracking-tight">{module.title}</h2>
                <p className="mt-2 text-sm font-medium text-muted-foreground">{module.subtitle}</p>
                <p className="mt-4 max-w-sm text-sm leading-6 text-muted-foreground">{module.description}</p>
              </div>
              <div className="divide-y divide-border border-y border-border">
                {moduleLessons.map((lesson, index) => {
                  const done = isComplete(`lesson:${lesson.slug}`)
                  return (
                    <Link key={lesson.slug} to={`/lesson/${lesson.slug}`} className="group grid gap-4 py-5 sm:grid-cols-[2rem_1fr_auto] sm:items-center">
                      <span className={`grid size-7 place-items-center rounded-full ${done ? 'bg-success text-primary-foreground' : 'bg-surface text-muted-foreground'}`}>{done ? <Check className="size-4" /> : <span className="font-mono text-xs">{index + 1}</span>}</span>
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
        <div><p className="flex items-center gap-2 text-sm font-semibold text-primary"><CheckCircle2 className="size-4" /> Следующий шаг</p><h2 className="mt-3 text-2xl font-bold">Знания закрепляются проектом</h2><p className="mt-2 max-w-xl text-sm leading-6 text-muted-foreground">Выбери тип данных и пройди путь от датасета до проверенного приложения.</p></div>
        <Link to="/projects" className="inline-flex min-h-12 shrink-0 items-center gap-2 rounded-lg bg-primary px-6 text-sm font-semibold text-primary-foreground">Выбрать проект <ArrowRight className="size-4" /></Link>
      </section>
    </div>
  )
}
