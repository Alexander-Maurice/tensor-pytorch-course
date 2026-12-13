import { CircleHelp, ListOrdered, Target, Wrench } from 'lucide-react'

type GuideDetailsProps = {
  why: string
  steps: string[]
  expected?: string
  fix: string
  stepsLabel?: 'Разбираем код по шагам' | 'Разбираем идею по шагам' | 'Порядок действий'
}

export function GuideDetails({ why, steps, expected, fix, stepsLabel = 'Разбираем код по шагам' }: GuideDetailsProps) {
  return (
    <div className="mt-6 overflow-hidden rounded-xl border border-border bg-surface" data-guide-details>
      <div className="flex items-start gap-3 p-5">
        <CircleHelp className="mt-0.5 size-5 shrink-0 text-primary" aria-hidden="true" />
        <div>
          <h3 className="text-sm font-semibold">Зачем мы это делаем</h3>
          <p className="mt-2 max-w-[72ch] text-sm leading-7 text-muted-foreground">{why}</p>
        </div>
      </div>
      <div className="border-t border-border p-5">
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
        <div className="flex items-start gap-3 border-t border-border bg-note-green-bg p-5">
          <Target className="mt-0.5 size-5 shrink-0 text-success" aria-hidden="true" />
          <div>
            <h3 className="text-sm font-semibold">Что должно получиться</h3>
            <p className="mt-2 max-w-[72ch] text-sm leading-7 text-muted-foreground">{expected}</p>
          </div>
        </div>
      )}
      <div className="flex items-start gap-3 border-t border-border bg-note-amber-bg p-5">
        <Wrench className="mt-0.5 size-5 shrink-0 text-note-amber" aria-hidden="true" />
        <div>
          <h3 className="text-sm font-semibold">Если получилось не так</h3>
          <p className="mt-2 max-w-[72ch] text-sm leading-7 text-muted-foreground">{fix}</p>
        </div>
      </div>
    </div>
  )
}
