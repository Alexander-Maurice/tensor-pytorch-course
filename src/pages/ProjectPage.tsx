import { Link, useParams } from 'react-router'
import { ArrowLeft, ArrowRight, Check, CheckCircle2, ChevronRight, Clock3, Download, ExternalLink, Flag, Layers3, Map as MapIcon, TriangleAlert } from 'lucide-react'
import { getProject, projects } from '@/data/course'
import { projectGuides } from '@/data/guidance'
import { projectDeepDives } from '@/data/deepDives'
import { CodeBlock } from '@/components/CodeBlock'
import { GuideDetails } from '@/components/GuideDetails'
import { useProgress } from '@/hooks/useProgress'
import { usePageTitle } from '@/hooks/usePageTitle'
import NotFound from './NotFound'

export default function ProjectPage() {
  const { slug } = useParams()
  const project = getProject(slug)
  const { isComplete, toggle } = useProgress()
  usePageTitle(project?.title || 'Проект не найден')

  if (!project) return <NotFound />

  const done = isComplete(`project:${project.slug}`)
  const index = projects.findIndex(item => item.slug === project.slug)
  const next = projects[(index + 1) % projects.length]
  const guide = projectGuides[project.slug]

  const stepsNavigation = (
    <nav className="space-y-1" aria-label="Шаги проекта">
      {project.steps.map((step, stepIndex) => (
        <button
          key={step.title}
          type="button"
          onClick={() => document.getElementById(`step-${stepIndex + 1}`)?.scrollIntoView({ behavior: 'smooth', block: 'start' })}
          className="flex min-h-11 w-full cursor-pointer items-start gap-3 rounded-lg px-3 py-2.5 text-left text-sm leading-5 text-muted-foreground transition hover:bg-surface-hover hover:text-foreground focus-visible:outline-2 focus-visible:outline-primary"
        >
          <span className="mt-0.5 font-mono text-xs text-primary">{String(stepIndex + 1).padStart(2, '0')}</span>
          <span>{step.title}</span>
        </button>
      ))}
    </nav>
  )

  return (
    <div className="page-shell py-8 sm:py-12">
      <nav className="mb-8 flex items-center gap-2 text-xs text-muted-foreground" aria-label="Хлебные крошки"><Link to="/projects" className="hover:text-primary">Проекты</Link><ChevronRight className="size-3" /><span className="truncate text-foreground">{project.shortTitle}</span></nav>

      <header className="overflow-hidden rounded-2xl border border-border bg-surface">
        <div className="grid lg:grid-cols-[1.35fr_0.65fr]">
          <div className="p-7 sm:p-10 lg:p-12">
            <div className="flex flex-wrap items-center gap-2 text-xs"><span className="rounded-full bg-accent px-3 py-1 font-semibold text-accent-foreground">{project.modality}</span><span className="rounded-full border border-border px-3 py-1 text-muted-foreground">{project.mode}</span><span className="rounded-full border border-border px-3 py-1 text-muted-foreground">{project.level}</span>{done && <span className="inline-flex items-center gap-1 text-success"><CheckCircle2 className="size-4" /> Пройден</span>}</div>
            <h1 className="mt-6 text-balance text-3xl font-extrabold leading-tight tracking-[-0.035em] sm:text-5xl">{project.title}</h1>
            <p className="mt-5 max-w-2xl text-lg leading-8 text-muted-foreground">{project.tagline}</p>
            <div className="mt-8 flex flex-wrap gap-2">{project.stack.map(item => <span key={item} className="rounded-md border border-border bg-card px-2.5 py-1 font-mono text-xs text-muted-foreground">{item}</span>)}</div>
          </div>
          <div className="border-t border-border bg-card p-7 sm:p-10 lg:border-l lg:border-t-0">
            <Flag className="size-6 text-primary" />
            <p className="mt-4 text-xs font-semibold uppercase tracking-wider text-muted-foreground">Что получится</p>
            <p className="mt-3 text-sm leading-7">{project.result}</p>
            <p className="mt-6 inline-flex items-center gap-2 text-sm text-muted-foreground"><Clock3 className="size-4" />{project.duration}</p>
            <p className="mt-2 text-sm text-muted-foreground">{project.steps.length} проверяемых шагов</p>
          </div>
        </div>
      </header>

      <section className="mt-8 grid gap-5 border-y border-border py-7 md:grid-cols-[auto_1fr]">
        <p className="flex items-center gap-2 text-sm font-semibold"><Layers3 className="size-4 text-primary" /> Перед стартом</p>
        <div className="flex flex-wrap gap-2">{project.prerequisites.map(item => <span key={item} className="rounded-full bg-surface px-3 py-1.5 text-xs text-muted-foreground">{item}</span>)}</div>
      </section>

      <details className="mt-8 rounded-xl border border-border bg-card p-3 lg:hidden"><summary className="px-2 py-2 text-sm font-semibold">Содержание проекта</summary><div className="mt-3 border-t border-border pt-3">{stepsNavigation}</div></details>

      <div className="mt-12 grid gap-12 lg:grid-cols-[15rem_minmax(0,1fr)] xl:gap-20">
        <aside className="hidden lg:block"><div className="sticky top-28"><p className="mb-4 px-3 text-sm font-bold">Маршрут проекта</p>{stepsNavigation}<Link to="/projects" className="mt-6 flex items-center gap-2 px-3 text-xs font-semibold text-muted-foreground hover:text-primary"><ArrowLeft className="size-3.5" /> Все проекты</Link></div></aside>

        <article className="min-w-0 max-w-4xl">
          <p className="max-w-2xl text-lg leading-8 text-muted-foreground">{project.description}</p>

          <section className="mt-8 rounded-2xl border border-border bg-card p-6 sm:p-8" aria-labelledby="project-roadmap" data-project-guide>
            <h2 id="project-roadmap" className="flex items-center gap-2 text-xl font-bold"><MapIcon className="size-5 text-primary" aria-hidden="true" />Сначала — маршрут целиком</h2>
            <p className="mt-4 text-sm leading-7 text-muted-foreground">{guide.idea}</p>
            <ol className="mt-6 grid gap-4 sm:grid-cols-2">
              {guide.route.map((item, routeIndex) => <li key={item} className="flex items-start gap-3 text-sm leading-6"><span className="grid size-6 shrink-0 place-items-center rounded-full bg-accent font-mono text-[11px] font-semibold text-accent-foreground">{routeIndex + 1}</span><span>{item}</span></li>)}
            </ol>
            <p className="mt-6 border-t border-border pt-5 text-sm leading-7 text-muted-foreground"><span className="font-semibold text-foreground">Признак готового проекта: </span>{guide.finish}</p>
          </section>

          <div className="mt-8 flex flex-col items-start justify-between gap-5 rounded-xl border border-primary/30 bg-accent/50 p-5 sm:flex-row sm:items-center">
            <p className="max-w-xl text-sm leading-6 text-muted-foreground">На странице — ключевые фрагменты и пояснения. В ZIP — целые файлы с импортами, зависимостями и командами запуска. Датасеты и обученные веса в архив не входят.</p>
            <a href={`${import.meta.env.BASE_URL}starters/${project.slug}.zip`} download className="inline-flex min-h-11 shrink-0 items-center gap-2 rounded-lg bg-primary px-4 text-sm font-semibold text-primary-foreground transition hover:opacity-90 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary"><Download className="size-4" />Скачать полный код</a>
          </div>
          {project.steps.map((step, stepIndex) => {
            const stepGuide = guide.steps[stepIndex]
            return (
              <section key={step.title} id={`step-${stepIndex + 1}`} className="scroll-mt-24 border-b border-border py-12" data-project-step={stepIndex + 1}>
                <div className="flex items-start gap-4 sm:gap-6">
                  <span className="grid size-10 shrink-0 place-items-center rounded-full bg-primary font-mono text-sm font-bold text-primary-foreground">{stepIndex + 1}</span>
                  <div><p className="text-xs font-semibold uppercase tracking-wider text-primary">Шаг {stepIndex + 1} из {project.steps.length}</p><h2 className="mt-2 text-2xl font-bold tracking-tight sm:text-3xl">{step.title}</h2></div>
                </div>
                <p className="mt-6 font-medium leading-7">{step.goal}</p>
                {step.body.map(paragraph => <p key={paragraph} className="mt-4 max-w-[72ch] leading-8 text-muted-foreground">{paragraph}</p>)}
                {step.code && <CodeBlock block={step.code} />}
                <GuideDetails
                  plain={projectDeepDives[project.slug][stepIndex]}
                  why={stepGuide.why}
                  steps={stepGuide.actions}
                  fix={stepGuide.fix}
                  stepsLabel="Порядок действий"
                />
                <div className="mt-6 flex items-start gap-3 rounded-xl border border-note-green bg-note-green-bg p-4"><Check className="mt-0.5 size-5 shrink-0 text-success" /><p className="text-sm leading-6"><span className="font-semibold">Проверка: </span><span className="text-muted-foreground">{step.check}</span></p></div>
              </section>
            )
          })}

          <section className="py-12">
            <div className="flex items-center gap-3"><TriangleAlert className="size-5 text-note-amber" /><h2 className="text-2xl font-bold">Если что-то пошло не так</h2></div>
            <div className="mt-6 space-y-3">{project.pitfalls.map(pitfall => <details key={pitfall.title} className="rounded-xl border border-border bg-card p-5"><summary className="text-sm font-semibold focus-visible:outline-2 focus-visible:outline-primary">{pitfall.title}</summary><p className="mt-3 text-sm leading-6 text-muted-foreground">{pitfall.text}</p></details>)}</div>
          </section>

          <button type="button" onClick={() => toggle(`project:${project.slug}`)} className={`flex min-h-12 w-full cursor-pointer items-center justify-center gap-2 rounded-lg border px-5 text-sm font-semibold transition focus-visible:outline-2 focus-visible:outline-offset-4 focus-visible:outline-primary ${done ? 'border-success bg-note-green-bg text-success' : 'border-primary bg-primary text-primary-foreground hover:opacity-90'}`}><CheckCircle2 className="size-5" />{done ? 'Проект пройден — отменить отметку' : 'Отметить проект завершённым'}</button>

          <section className="mt-10 border-t border-border pt-8"><h2 className="text-sm font-semibold">Документация проекта</h2><p className="mt-2 text-sm leading-6 text-muted-foreground">Ссылки ведут на официальную документацию и открываются в новой вкладке.</p><div className="mt-4 flex flex-col items-start gap-3">{project.docs.map(doc => <a key={doc.url} href={doc.url} target="_blank" rel="noreferrer" className="inline-flex min-h-11 items-center gap-2 rounded-md text-sm text-muted-foreground transition hover:text-primary focus-visible:outline-2 focus-visible:outline-primary">{doc.label}<ExternalLink className="size-3.5" /></a>)}</div></section>

          <Link to={`/project/${next.slug}`} className="group mt-12 flex items-center justify-between gap-4 rounded-2xl bg-foreground p-6 text-background sm:p-8"><div><p className="text-xs opacity-65">Следующий проект</p><p className="mt-2 font-bold sm:text-lg">{next.title}</p></div><ArrowRight className="size-5 shrink-0 transition group-hover:translate-x-1" /></Link>
        </article>
      </div>
    </div>
  )
}
