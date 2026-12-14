import { Link, useParams } from 'react-router'
import { ArrowLeft, ArrowRight, BookOpen, Check, CheckCircle2, ChevronRight, Circle, Clock3, ExternalLink, Lightbulb, ListChecks } from 'lucide-react'
import { getAdjacentLesson, getLesson, lessons } from '@/data/course'
import { lessonGuides } from '@/data/guidance'
import { getLessonBookReferences, lessonDeepDives } from '@/data/deepDives'
import { modules } from '@/data/modules'
import { CodeBlock } from '@/components/CodeBlock'
import { GuideDetails } from '@/components/GuideDetails'
import { Note } from '@/components/Note'
import { useProgress } from '@/hooks/useProgress'
import { usePageTitle } from '@/hooks/usePageTitle'
import NotFound from './NotFound'

export default function LessonPage() {
  const { slug } = useParams()
  const lesson = getLesson(slug)
  const { isComplete, toggle } = useProgress()
  usePageTitle(lesson?.title || 'Урок не найден')

  if (!lesson) return <NotFound />

  const module = modules.find(item => item.id === lesson.module)!
  const moduleLessons = lessons.filter(item => item.module === lesson.module)
  const { previous, next } = getAdjacentLesson(lesson.slug)
  const done = isComplete(`lesson:${lesson.slug}`)
  const guide = lessonGuides[lesson.slug]
  const deepDives = lessonDeepDives[lesson.slug]
  const bookReferences = getLessonBookReferences(lesson.slug)

  const sidebar = (
    <nav aria-label="Уроки текущего модуля" className="space-y-1">
      <p className="mb-3 px-3 font-mono text-xs font-semibold text-primary">МОДУЛЬ 0{module.id}</p>
      <p className="mb-4 px-3 text-sm font-bold">{module.title}</p>
      {moduleLessons.map(item => {
        const active = item.slug === lesson.slug
        const itemDone = isComplete(`lesson:${item.slug}`)
        return (
          <Link key={item.slug} to={`/lesson/${item.slug}`} className={`flex min-h-11 items-start gap-2 rounded-lg px-3 py-2.5 text-sm leading-5 transition focus-visible:outline-2 focus-visible:outline-primary ${active ? 'bg-accent font-semibold text-accent-foreground' : 'text-muted-foreground hover:bg-surface-hover hover:text-foreground'}`}>
            {itemDone ? <CheckCircle2 className="mt-0.5 size-4 shrink-0 text-success" /> : <Circle className="mt-0.5 size-4 shrink-0 opacity-45" />}
            <span>{item.title}</span>
          </Link>
        )
      })}
    </nav>
  )

  return (
    <div className="page-shell py-8 sm:py-12">
      <nav className="mb-8 flex items-center gap-2 text-xs text-muted-foreground" aria-label="Хлебные крошки">
        <Link to="/course" className="hover:text-primary">Программа</Link><ChevronRight className="size-3" /><span>Модуль {module.id}</span><ChevronRight className="size-3" /><span className="truncate text-foreground">{lesson.title}</span>
      </nav>

      <details className="mb-8 rounded-xl border border-border bg-card p-3 lg:hidden">
        <summary className="px-2 py-2 text-sm font-semibold">Уроки модуля: {module.title}</summary>
        <div className="mt-3 border-t border-border pt-3">{sidebar}</div>
      </details>

      <div className="grid gap-12 lg:grid-cols-[15rem_minmax(0,1fr)] xl:gap-20">
        <aside className="hidden lg:block"><div className="sticky top-28">{sidebar}<Link to="/course" className="mt-6 flex items-center gap-2 px-3 text-xs font-semibold text-muted-foreground hover:text-primary"><ArrowLeft className="size-3.5" /> Вся программа</Link></div></aside>

        <article className="min-w-0 max-w-4xl">
          <header className="border-b border-border pb-10">
            <p className="text-sm font-semibold text-primary">{lesson.eyebrow}</p>
            <h1 className="mt-4 text-balance text-4xl font-extrabold leading-[1.12] tracking-[-0.035em] sm:text-5xl">{lesson.title}</h1>
            <p className="mt-5 max-w-2xl text-lg leading-8 text-muted-foreground">{lesson.description}</p>
            <div className="mt-6 flex flex-wrap items-center gap-4 text-xs text-muted-foreground"><span className="inline-flex items-center gap-1.5"><Clock3 className="size-4" />{lesson.duration} минут</span><span>Модуль {module.id} из {modules.length}</span></div>
            <div className="mt-7 rounded-xl border border-border bg-surface p-5">
              <p className="flex items-center gap-2 text-sm font-semibold"><ListChecks className="size-4 text-primary" /> После урока ты сможешь</p>
              <ul className="mt-4 grid gap-2 sm:grid-cols-3">{lesson.outcomes.map(outcome => <li key={outcome} className="flex items-start gap-2 text-sm leading-5 text-muted-foreground"><Check className="mt-0.5 size-4 shrink-0 text-success" />{outcome}</li>)}</ul>
            </div>
          </header>

          <section className="my-8 rounded-2xl border border-border bg-card p-6 sm:p-8" aria-labelledby="lesson-roadmap" data-lesson-guide>
            <h2 id="lesson-roadmap" className="flex items-center gap-2 text-xl font-bold"><BookOpen className="size-5 text-primary" aria-hidden="true" />Сначала — вся идея урока</h2>
            <dl className="mt-6 grid gap-6 sm:grid-cols-2">
              <div><dt className="text-sm font-semibold text-primary">Какую задачу решаем</dt><dd className="mt-2 text-sm leading-7 text-muted-foreground">{guide.problem}</dd></div>
              <div><dt className="text-sm font-semibold text-primary">Простая аналогия</dt><dd className="mt-2 text-sm leading-7 text-muted-foreground">{guide.analogy}</dd></div>
              <div><dt className="text-sm font-semibold text-primary">Как связаны уроки</dt><dd className="mt-2 text-sm leading-7 text-muted-foreground">{guide.connection}</dd></div>
              <div><dt className="text-sm font-semibold text-primary">Результат в конце</dt><dd className="mt-2 text-sm leading-7 text-muted-foreground">{guide.result}</dd></div>
            </dl>
          </section>

          <div className="content-prose">
            {lesson.sections.map((section, index) => {
              const sectionGuide = guide.sections[index]
              return (
                <section key={section.heading} id={`section-${index + 1}`} className="border-b border-border py-10" data-guide-section={index + 1}>
                  <h2 className="text-2xl font-bold tracking-tight sm:text-3xl">{section.heading}</h2>
                  {section.body.map(paragraph => <p key={paragraph} className="mt-5 leading-8 text-foreground/88">{paragraph}</p>)}
                  {section.bullets && <ul className="mt-5 space-y-3">{section.bullets.map(item => <li key={item} className="flex items-start gap-3 leading-7 text-muted-foreground"><span className="mt-3 size-1.5 shrink-0 rounded-full bg-primary" />{item}</li>)}</ul>}
                  {section.code && <CodeBlock block={section.code} />}
                  <GuideDetails
                    plain={deepDives[index]}
                    why={sectionGuide.why}
                    steps={sectionGuide.steps}
                    expected={sectionGuide.expected}
                    fix={sectionGuide.fix}
                    bookReferences={bookReferences}
                    stepsLabel={section.code ? 'Разбираем код по шагам' : 'Разбираем идею по шагам'}
                  />
                  {section.note && <Note note={section.note} />}
                </section>
              )
            })}
          </div>

          <section key={lesson.slug} className="my-10 rounded-2xl border border-primary/35 bg-accent p-6 sm:p-8">
            <p className="flex items-center gap-2 text-sm font-semibold text-primary"><Lightbulb className="size-4" /> Практика</p>
            <h2 className="mt-3 text-2xl font-bold">{lesson.task.title}</h2>
            <p className="mt-4 leading-7 text-muted-foreground">{lesson.task.instructions}</p>
            <p className="mt-5 rounded-lg border border-border bg-card p-4 text-sm leading-6 text-muted-foreground"><span className="font-semibold text-foreground">Как проверить себя: </span>{guide.practiceCheck}</p>
            <details className="mt-6 rounded-xl border border-border bg-card p-4">
              <summary className="text-sm font-semibold focus-visible:outline-2 focus-visible:outline-primary">Сначала подсказка</summary>
              <p className="mt-3 text-sm leading-6 text-muted-foreground">{lesson.task.hint}</p>
            </details>
            <details className="mt-3 rounded-xl border border-border bg-card p-4">
              <summary className="text-sm font-semibold focus-visible:outline-2 focus-visible:outline-primary">Показать решение</summary>
              <CodeBlock block={{ title: 'Возможное решение', language: 'python', code: lesson.task.solution }} />
            </details>
          </section>

          <button type="button" onClick={() => toggle(`lesson:${lesson.slug}`)} className={`flex min-h-12 w-full cursor-pointer items-center justify-center gap-2 rounded-lg border px-5 text-sm font-semibold transition focus-visible:outline-2 focus-visible:outline-offset-4 focus-visible:outline-primary ${done ? 'border-success bg-note-green-bg text-success' : 'border-primary bg-primary text-primary-foreground hover:opacity-90'}`}>
            <CheckCircle2 className="size-5" />{done ? 'Урок пройден — отменить отметку' : 'Отметить урок пройденным'}
          </button>

          <section className="mt-10 border-t border-border pt-8">
            <h2 className="text-sm font-semibold">Первоисточники для углубления</h2>
            <p className="mt-2 text-sm leading-6 text-muted-foreground">Ссылки ведут на официальную документацию и открываются в новой вкладке.</p>
            <div className="mt-4 flex flex-col items-start gap-3">{lesson.docs.map(doc => <a key={doc.url} href={doc.url} target="_blank" rel="noreferrer" className="inline-flex min-h-11 items-center gap-2 rounded-md text-sm text-muted-foreground transition hover:text-primary focus-visible:outline-2 focus-visible:outline-primary">{doc.label}<ExternalLink className="size-3.5" /></a>)}</div>
          </section>

          <nav className="mt-12 grid gap-4 border-t border-border pt-8 sm:grid-cols-2" aria-label="Соседние уроки">
            {previous ? <Link to={`/lesson/${previous.slug}`} className="rounded-xl border border-border p-5 transition hover:border-border-strong hover:bg-surface"><span className="flex items-center gap-2 text-xs text-muted-foreground"><ArrowLeft className="size-3.5" /> Предыдущий урок</span><span className="mt-2 block text-sm font-semibold">{previous.title}</span></Link> : <span />}
            {next && <Link to={`/lesson/${next.slug}`} className="rounded-xl border border-border p-5 text-right transition hover:border-border-strong hover:bg-surface sm:col-start-2"><span className="flex items-center justify-end gap-2 text-xs text-muted-foreground">Следующий урок <ArrowRight className="size-3.5" /></span><span className="mt-2 block text-sm font-semibold">{next.title}</span></Link>}
          </nav>
        </article>
      </div>
    </div>
  )
}
