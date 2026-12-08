import type { Lesson, Project } from '@/types/course'
import { module1Lessons } from './lessons/module1'
import { module2Lessons } from './lessons/module2'
import { module2CnnLessons } from './lessons/module2Cnn'
import { module3Lessons } from './lessons/module3'
import { module4Lessons } from './lessons/module4'
import { module5Lessons } from './lessons/module5'
import { coreProjects } from './projects/core'
import { mediaProjects } from './projects/media'
import { fastaiProjects } from './projects/fastai'
import { generativeProjects } from './projects/generative'

export const lessons: Lesson[] = [
  ...module1Lessons,
  ...module2Lessons,
  ...module2CnnLessons,
  ...module3Lessons,
  ...module4Lessons,
  ...module5Lessons,
]

export const projects: Project[] = [
  ...coreProjects,
  ...mediaProjects,
  ...fastaiProjects,
  ...generativeProjects,
]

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
