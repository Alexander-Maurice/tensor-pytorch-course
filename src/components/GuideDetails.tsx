import { BookOpen, ChevronDown, CircleHelp, ListOrdered, Target, Wrench } from 'lucide-react'
import type { BookReference } from '@/data/deepDives'

type GuideDetailsProps = {
  plain: string
  why: string
  steps: string[]
  expected?: string
  fix: string
  bookReferences?: BookReference[]
  stepsLabel?: 'Разбираем код по шагам' | 'Разбираем идею по шагам' | 'Порядок действий'
}

function actionCountLabel(count: number) {
  const lastTwo = count % 100
  const last = count % 10
  if (lastTwo >= 11 && lastTwo <= 14) return 'действий'
  if (last === 1) return 'действие'
  if (last >= 2 && last <= 4) return 'действия'
  return 'действий'
}

export function GuideDetails({ plain, why, steps, expected, fix, bookReferences = [], stepsLabel = 'Разбираем код по шагам' }: GuideDetailsProps) {
  return (
    <details className="group mt-6 overflow-hidden rounded-xl border border-border bg-surface" data-guide-details>
      <summary className="flex min-h-16 cursor-pointer list-none items-center gap-3 p-4 transition hover:bg-surface-hover focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-primary sm:p-5 [&::-webkit-details-marker]:hidden">
        <span className="grid size-9 shrink-0 place-items-center rounded-full bg-accent text-primary">
          <CircleHelp className="size-5" aria-hidden="true" />
        </span>
        <span className="min-w-0 flex-1">
          <span className="flex flex-wrap items-center gap-2">
            <span className="text-sm font-semibold">Подробный разбор шага</span>
            <span className="rounded-full bg-accent px-2.5 py-0.5 font-mono text-[10px] font-semibold uppercase tracking-wide text-accent-foreground">По желанию</span>
          </span>
          <span className="mt-1 block text-xs leading-5 text-muted-foreground">
            Простое объяснение, {steps.length} {actionCountLabel(steps.length)} и проверка результата
          </span>
        </span>
        <ChevronDown className="size-5 shrink-0 text-muted-foreground transition-transform group-open:rotate-180" aria-hidden="true" />
      </summary>

      <div className="border-t border-border">
        <div className="p-4 sm:p-5">
          <h3 className="text-sm font-semibold text-primary">Сначала простыми словами</h3>
          <p className="mt-3 max-w-[72ch] text-sm leading-7 text-muted-foreground">{plain}</p>
        </div>

        {bookReferences.length > 0 && (
          <div className="border-t border-border p-4 sm:p-5">
            <h3 className="flex items-center gap-2 text-sm font-semibold">
              <BookOpen className="size-4 text-primary" aria-hidden="true" />
              Где это раскрыто в книгах
            </h3>
            <ul className="mt-4 space-y-4">
              {bookReferences.map(reference => (
                <li key={reference.label}>
                  <p className="text-sm font-medium leading-6">{reference.label}</p>
                  <ul className="mt-2 flex flex-wrap gap-x-2 gap-y-1" aria-label={`Темы: ${reference.label}`}>
                    {reference.topics.map(topic => (
                      <li key={topic} className="rounded-md bg-accent/65 px-2 py-1 text-xs leading-4 text-muted-foreground">{topic}</li>
                    ))}
                  </ul>
                </li>
              ))}
            </ul>
          </div>
        )}

        <div className="border-t border-border p-4 sm:p-5">
          <h3 className="text-sm font-semibold">Зачем мы это делаем</h3>
          <p className="mt-2 max-w-[72ch] text-sm leading-7 text-muted-foreground">{why}</p>
        </div>

        <div className="border-t border-border p-4 sm:p-5">
          <h3 className="flex items-center gap-2 text-sm font-semibold"><ListOrdered className="size-4 text-primary" aria-hidden="true" />{stepsLabel}</h3>
          <ol className="mt-4 space-y-3">
            {steps.map((step, index) => (
              <li key={step} className="flex items-start gap-3 text-sm leading-7 text-muted-foreground">
                <span className="mt-0.5 grid size-6 shrink-0 place-items-center rounded-full border border-border bg-card font-mono text-[11px] font-semibold text-foreground">{index + 1}</span>
                <span className="max-w-[70ch]">{step}</span>
              </li>
            ))}
          </ol>
        </div>

        {expected && (
          <div className="flex items-start gap-3 border-t border-border bg-note-green-bg p-4 sm:p-5">
            <Target className="mt-0.5 size-5 shrink-0 text-success" aria-hidden="true" />
            <div>
              <h3 className="text-sm font-semibold">Что должно получиться</h3>
              <p className="mt-2 max-w-[72ch] text-sm leading-7 text-muted-foreground">{expected}</p>
            </div>
          </div>
        )}

        <div className="flex items-start gap-3 border-t border-border bg-note-amber-bg p-4 sm:p-5">
          <Wrench className="mt-0.5 size-5 shrink-0 text-note-amber" aria-hidden="true" />
          <div>
            <h3 className="text-sm font-semibold">Если получилось не так</h3>
            <p className="mt-2 max-w-[72ch] text-sm leading-7 text-muted-foreground">{fix}</p>
          </div>
        </div>
      </div>
    </details>
  )
}
