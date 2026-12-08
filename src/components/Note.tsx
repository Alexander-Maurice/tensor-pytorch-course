import { AlertTriangle, Lightbulb, Sparkles } from 'lucide-react'
import type { LessonSection } from '@/types/course'

type NoteData = NonNullable<LessonSection['note']>

const config = {
  idea: { icon: Lightbulb, className: 'border-note-blue bg-note-blue-bg', iconClass: 'text-note-blue' },
  warning: { icon: AlertTriangle, className: 'border-note-amber bg-note-amber-bg', iconClass: 'text-note-amber' },
  tip: { icon: Sparkles, className: 'border-note-green bg-note-green-bg', iconClass: 'text-note-green' },
}

export function Note({ note }: { note: NoteData }) {
  const { icon: Icon, className, iconClass } = config[note.tone]
  return (
    <aside className={`my-6 rounded-xl border p-5 ${className}`}>
      <div className="flex items-start gap-3">
        <Icon className={`mt-0.5 size-5 shrink-0 ${iconClass}`} aria-hidden="true" />
        <div>
          <p className="mb-1 text-sm font-semibold text-foreground">{note.title}</p>
          <p className="text-sm leading-6 text-muted-foreground">{note.text}</p>
        </div>
      </div>
    </aside>
  )
}
