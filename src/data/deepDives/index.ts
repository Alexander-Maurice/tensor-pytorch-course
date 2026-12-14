import { bookSources } from '@/data/bookCoverage'
import { coreLessonDeepDives } from './lessonsCore'
import { advancedLessonDeepDives } from './lessonsAdvanced'
import { generativeLessonDeepDives } from './lessonsGenerative'
import { projectDeepDives as projectExplanations } from './projects'

export const lessonDeepDives: Record<string, string[]> = {
  ...coreLessonDeepDives,
  ...advancedLessonDeepDives,
  ...generativeLessonDeepDives,
}

export const projectDeepDives = projectExplanations

export type BookReference = {
  label: string
  topics: string[]
}

export function getLessonBookReferences(slug: string): BookReference[] {
  return bookSources.flatMap(source =>
    source.chapters
      .filter(chapter => chapter.lessonSlugs.includes(slug))
      .map(chapter => ({
        label: `${source.author} · глава ${chapter.number}. «${chapter.title}»`,
        topics: chapter.topics,
      })),
  )
}
