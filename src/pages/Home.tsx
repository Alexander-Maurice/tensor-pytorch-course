import { Link } from 'react-router'
import {
  ArrowRight,
  AudioLines,
  BookOpenCheck,
  BrainCircuit,
  Check,
  Clock3,
  Code2,
  FileText,
  Film,
  Image,
  Layers3,
  Rocket,
  Sparkles,
} from 'lucide-react'
import { lessons, projects } from '@/data/course'
import { modules } from '@/data/modules'
import { bookSources } from '@/data/bookCoverage'

const modalityIcons = {
  'Изображения': Image,
  'Текст': FileText,
  'Аудио': AudioLines,
  'Видео': Film,
  'Генерация': Sparkles,
}

export default function Home() {
  return (
    <>
      <section className="relative overflow-hidden border-b border-border">
        <div className="hero-grid pointer-events-none absolute inset-0 opacity-70" aria-hidden="true" />
        <div className="page-shell relative grid min-h-[calc(100dvh-4rem)] items-center gap-14 py-16 lg:grid-cols-[1.1fr_0.9fr] lg:py-20">
          <div className="max-w-3xl">
            <div className="mb-7 inline-flex items-center gap-2 rounded-full border border-border bg-card px-3 py-1.5 text-xs font-semibold text-muted-foreground">
              <span className="size-2 rounded-full bg-primary" />
              Практический курс · на русском
            </div>
            <h1 className="text-balance text-4xl font-extrabold leading-[1.04] tracking-[-0.045em] sm:text-6xl lg:text-7xl">
              PyTorch.<br />Понятно.<br /><span className="text-primary">На практике.</span>
            </h1>
            <p className="mt-7 max-w-xl text-lg leading-8 text-muted-foreground">
              От первого тензора до собственной нейросети на Hugging Face Spaces. Короткие объяснения, настоящий код и {projects.length} проектов, которые не боятся пользователя.
            </p>
            <div className="mt-9 flex flex-col gap-3 sm:flex-row">
              <Link to="/lesson/start" className="inline-flex min-h-12 items-center justify-center gap-2 rounded-lg bg-primary px-6 text-sm font-semibold text-primary-foreground shadow-sm transition hover:-translate-y-0.5 hover:opacity-92 focus-visible:outline-2 focus-visible:outline-offset-4 focus-visible:outline-primary">
                Начать с первого урока <ArrowRight className="size-4" />
              </Link>
              <Link to="/projects" className="inline-flex min-h-12 items-center justify-center gap-2 rounded-lg border border-border bg-card px-6 text-sm font-semibold transition hover:border-border-strong hover:bg-surface focus-visible:outline-2 focus-visible:outline-offset-4 focus-visible:outline-primary">
                <Code2 className="size-4" /> Сначала посмотреть проекты
              </Link>
            </div>
            <div className="mt-10 flex flex-wrap gap-x-7 gap-y-3 text-sm text-muted-foreground">
              <span className="inline-flex items-center gap-2"><Check className="size-4 text-success" /> Нужен базовый Python</span>
              <span className="inline-flex items-center gap-2"><Check className="size-4 text-success" /> Первые проекты — на CPU</span>
              <span className="inline-flex items-center gap-2"><Check className="size-4 text-success" /> Для Wan нужна отдельная GPU</span>
            </div>
          </div>

          <div className="relative mx-auto w-full max-w-lg lg:mx-0">
            <div className="absolute -inset-8 -z-10 rounded-full bg-primary/8 blur-3xl" aria-hidden="true" />
            <div className="rotate-1 rounded-2xl border border-border bg-card p-4 shadow-modal sm:p-6">
              <div className="flex items-center justify-between border-b border-border pb-4">
                <div className="flex items-center gap-2 font-mono text-xs text-muted-foreground"><BrainCircuit className="size-4 text-primary" /> learning_loop.py</div>
                <span className="rounded-full bg-note-green-bg px-2.5 py-1 text-[10px] font-semibold text-note-green">работает</span>
              </div>
              <div className="grid grid-cols-[1fr_auto_0.8fr] items-center gap-4 py-7">
                <div className="grid grid-cols-4 gap-2" aria-label="Схематичный тензор 4 на 4">
                  {[0.2, 0.8, 0.4, 0.9, 0.6, 0.1, 0.7, 0.3, 0.9, 0.5, 0.2, 0.8, 0.3, 0.7, 0.6, 0.4].map((value, index) => (
                    <div key={index} className="tensor-cell grid aspect-square place-items-center rounded-md border border-border bg-surface font-mono text-[10px] text-muted-foreground">{value.toFixed(1)}</div>
                  ))}
                </div>
                <ArrowRight className="size-5 text-primary" aria-hidden="true" />
                <div className="rounded-xl bg-foreground p-4 font-mono text-xs leading-7 text-background">
                  <p><span className="opacity-60">loss</span> = 0.42</p>
                  <p><span className="opacity-60">epoch</span> = 04</p>
                  <p className="mt-2 text-[11px]">accuracy ↑</p>
                </div>
              </div>
              <div className="rounded-xl border border-border bg-surface p-4 font-mono text-xs leading-6 text-muted-foreground">
                <p><span className="text-primary">for</span> images, labels <span className="text-primary">in</span> loader:</p>
                <p className="pl-4">prediction = model(images)</p>
                <p className="pl-4">loss = loss_fn(prediction, labels)</p>
                <p className="pl-4">loss.backward()</p>
                <p className="pl-4">optimizer.step()</p>
              </div>
              <p className="mt-4 text-center text-xs text-muted-foreground">Один цикл, который повторяется во всех проектах</p>
            </div>
          </div>
        </div>
      </section>

      <section className="border-b border-border bg-surface">
        <div className="page-shell grid grid-cols-3 divide-x divide-border py-8 text-center">
          <div><p className="text-2xl font-bold tracking-tight sm:text-3xl">{lessons.length}</p><p className="mt-1 text-xs text-muted-foreground sm:text-sm">подробных уроков</p></div>
          <div><p className="text-2xl font-bold tracking-tight sm:text-3xl">{projects.length}</p><p className="mt-1 text-xs text-muted-foreground sm:text-sm">сквозных проектов</p></div>
          <div><p className="text-2xl font-bold tracking-tight sm:text-3xl">8 + 1</p><p className="mt-1 text-xs text-muted-foreground sm:text-sm">основных + дополнительный</p></div>
        </div>
      </section>

      <section className="border-b border-border py-16">
        <div className="page-shell grid gap-8 lg:grid-cols-[0.65fr_1.35fr] lg:items-start">
          <div><div className="mb-4 flex items-center gap-2 text-sm font-semibold text-primary"><BookOpenCheck className="size-4" /> Основа курса</div><h2 className="text-3xl font-bold tracking-tight">35 глав собраны в одну систему</h2><p className="mt-4 leading-7 text-muted-foreground">Не конспект и не механическая склейка: повторы убраны, а между темами добавлены недостающие объяснения и проверки.</p><Link to="/course#sources" className="mt-6 inline-flex min-h-11 items-center gap-2 text-sm font-semibold text-primary hover:underline">Открыть карту глав <ArrowRight className="size-4" /></Link></div>
          <div className="grid gap-5 sm:grid-cols-2">{bookSources.map(book => <article key={book.id} className="border-t-2 border-border pt-5"><p className="text-sm font-semibold text-primary">{book.author}</p><h3 className="mt-3 text-lg font-bold leading-7">{book.title}</h3><p className="mt-3 text-sm leading-6 text-muted-foreground">{book.role}</p><p className="mt-4 font-mono text-xs text-muted-foreground">{book.chapters.length} глав · все связаны с уроками</p></article>)}</div>
        </div>
      </section>

      <section className="page-shell py-20 sm:py-24">
        <div className="grid gap-10 lg:grid-cols-[0.7fr_1.3fr]">
          <div>
            <div className="mb-4 flex items-center gap-2 text-sm font-semibold text-primary"><Layers3 className="size-4" /> Маршрут</div>
            <h2 className="text-3xl font-bold tracking-tight sm:text-4xl">От «что это?»<br />до «я опубликовал»</h2>
            <p className="mt-5 max-w-md leading-7 text-muted-foreground">Каждый модуль опирается на предыдущий. Новый термин появляется только тогда, когда для него уже есть задача.</p>
            <Link to="/course" className="mt-7 inline-flex items-center gap-2 text-sm font-semibold text-primary hover:underline">Открыть всю программу <ArrowRight className="size-4" /></Link>
          </div>
          <div className="divide-y divide-border border-y border-border">
            {modules.map(module => {
              const count = lessons.filter(lesson => lesson.module === module.id).length
              return (
                <Link key={module.id} to={`/course#module-${module.id}`} className="group grid gap-3 py-6 sm:grid-cols-[3rem_1fr_auto] sm:items-center">
                  <span className="font-mono text-sm text-primary">0{module.id}</span>
                  <span><span className="block text-lg font-semibold transition group-hover:text-primary">{module.title}</span><span className="mt-1 block text-sm text-muted-foreground">{module.subtitle}</span></span>
                  <span className="inline-flex items-center gap-3 text-xs text-muted-foreground"><span>{count} урока</span><ArrowRight className="size-4 transition group-hover:translate-x-1 group-hover:text-primary" /></span>
                </Link>
              )
            })}
          </div>
        </div>
      </section>

      <section className="border-y border-border bg-surface py-20 sm:py-24">
        <div className="page-shell">
          <div className="flex flex-col justify-between gap-5 sm:flex-row sm:items-end">
            <div><div className="mb-4 flex items-center gap-2 text-sm font-semibold text-primary"><Rocket className="size-4" /> Не просто примеры</div><h2 className="text-3xl font-bold tracking-tight sm:text-4xl">{projects.length} проектов до деплоя</h2></div>
            <p className="max-w-md text-sm leading-6 text-muted-foreground">В каждом есть данные или предобученная модель, запуск, проверка, интерфейс или API и архив полного кода. Способ публикации и ограничения указаны заранее.</p>
          </div>
          <div className="mt-12 grid gap-6 md:grid-cols-2 lg:grid-cols-3">
            {projects.map(project => {
              const Icon = modalityIcons[project.modality as keyof typeof modalityIcons] || Code2
              return (
                <Link key={project.slug} to={`/project/${project.slug}`} className="group flex min-h-72 flex-col rounded-2xl border border-border bg-card p-6 transition hover:border-border-strong hover:bg-surface-hover focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary">
                  <div className="flex items-center justify-between"><span className="grid size-11 place-items-center rounded-xl bg-surface text-foreground transition group-hover:text-primary"><Icon className="size-5" /></span><span className="text-xs text-muted-foreground">{project.mode} · {project.level}</span></div>
                  <h3 className="mt-6 text-xl font-bold leading-7 transition group-hover:text-primary">{project.shortTitle}</h3>
                  <p className="mt-3 text-sm leading-6 text-muted-foreground">{project.tagline}</p>
                  <div className="mt-auto flex items-center justify-between pt-6 text-xs text-muted-foreground"><span className="inline-flex items-center gap-1.5"><Clock3 className="size-3.5" />{project.duration}</span><ArrowRight className="size-4 transition group-hover:translate-x-1 group-hover:text-primary" /></div>
                </Link>
              )
            })}
          </div>
        </div>
      </section>

      <section className="page-shell py-20 sm:py-24">
        <div className="grid gap-12 lg:grid-cols-[0.8fr_1.2fr] lg:items-center">
          <div>
            <div className="mb-4 flex items-center gap-2 text-sm font-semibold text-primary"><BookOpenCheck className="size-4" /> Как устроен курс</div>
            <h2 className="text-3xl font-bold tracking-tight sm:text-4xl">Сложно — не значит непонятно</h2>
            <p className="mt-5 max-w-lg leading-7 text-muted-foreground">Мы не выбрасываем важные вещи. Мы подаём их маленькими порциями и сразу связываем с работающим кодом.</p>
          </div>
          <div className="grid gap-8 sm:grid-cols-3">
            {[
              { icon: BrainCircuit, title: 'Сначала картинка', text: 'Аналогия объясняет идею до формул и названий.' },
              { icon: Code2, title: 'Потом запуск', text: 'Код короткий, вывод проверяем, ошибки разбираем.' },
              { icon: Rocket, title: 'Затем результат', text: 'Задание закрепляет урок, проект превращает знания в навык.' },
            ].map(item => <div key={item.title} className="border-t-2 border-border pt-5"><item.icon className="size-5 text-primary" /><h3 className="mt-4 font-semibold">{item.title}</h3><p className="mt-2 text-sm leading-6 text-muted-foreground">{item.text}</p></div>)}
          </div>
        </div>
        <div className="mt-16 flex flex-col items-start justify-between gap-6 rounded-2xl bg-foreground p-7 text-background sm:p-10 md:flex-row md:items-center">
          <div><h2 className="text-2xl font-bold">Первый результат — через 20 минут</h2><p className="mt-2 text-sm opacity-75">Установи PyTorch, запусти тензор и докажи, что всё работает.</p></div>
          <Link to="/lesson/start" className="inline-flex min-h-12 shrink-0 items-center gap-2 rounded-lg bg-primary px-6 text-sm font-semibold text-primary-foreground transition hover:opacity-90 focus-visible:outline-2 focus-visible:outline-offset-4 focus-visible:outline-primary">Поехали <ArrowRight className="size-4" /></Link>
        </div>
      </section>
    </>
  )
}
