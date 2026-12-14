import type { Lesson, LessonGuide, LessonSection, LessonSectionGuide } from '@/types/course'

type ExpandedSection = LessonSection & { guide: LessonSectionGuide }
type ExpandedLesson = Omit<Lesson, 'sections'> & {
  sections: ExpandedSection[]
  guide: Omit<LessonGuide, 'sections'>
}

/** Хранит объяснение рядом с кодом, а на страницу отдаёт привычные Lesson и LessonGuide. */
export function defineExpandedLessons(items: ExpandedLesson[]) {
  const lessons: Lesson[] = items.map(item => ({
    slug: item.slug, title: item.title, eyebrow: item.eyebrow, description: item.description,
    duration: item.duration, module: item.module, outcomes: item.outcomes, task: item.task, docs: item.docs,
    sections: item.sections.map(section => {
      const { guide, ...content } = section
      void guide
      return content
    }),
  }))
  const guides: Record<string, LessonGuide> = Object.fromEntries(items.map(item => [
    item.slug,
    { ...item.guide, sections: item.sections.map(section => section.guide) },
  ]))
  return { lessons, guides }
}
