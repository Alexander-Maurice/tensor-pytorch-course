import type { Lesson, Project } from '@/types/course'
import { module1Lessons } from './lessons/module1'
import { module2Lessons } from './lessons/module2'
import { module3Lessons } from './lessons/module3'
import { module4Lessons } from './lessons/module4'
import { coreProjects } from './projects/core'
import { mediaProjects } from './projects/media'

export const lessons: Lesson[] = [
  ...module1Lessons,
  ...module2Lessons,
  ...module3Lessons,
  ...module4Lessons,
]

export const projects: Project[] = [...coreProjects, ...mediaProjects]

export function getLesson(slug?: string) {
  return lessons.find((lesson) => lesson.slug === slug)
}

export function getProject(slug?: string) {
  return projects.find((project) => project.slug === slug)
}

export function getAdjacentLesson(slug: string) {
  const index = lessons.findIndex((lesson) => lesson.slug === slug)
  return {
    previous: index > 0 ? lessons[index - 1] : undefined,
    next: index >= 0 && index < lessons.length - 1 ? lessons[index + 1] : undefined,
  }
}
