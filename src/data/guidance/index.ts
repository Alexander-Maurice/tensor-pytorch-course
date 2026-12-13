import type { LessonGuide, ProjectGuide } from '@/types/course'
import { module1Guides } from './module1'
import { module2Guides } from './module2'
import { module2CnnGuides } from './module2Cnn'
import { module3Guides } from './module3'
import { module4Guides } from './module4'
import { module5Guides } from './module5'
import { coreProjectGuides } from './projectsCore'
import { mediaProjectGuides } from './projectsMedia'
import { fastaiProjectGuides } from './projectsFastai'
import { generativeProjectGuides } from './projectsGenerative'

export const lessonGuides: Record<string, LessonGuide> = {
  ...module1Guides,
  ...module2Guides,
  ...module2CnnGuides,
  ...module3Guides,
  ...module4Guides,
  ...module5Guides,
}

export const projectGuides: Record<string, ProjectGuide> = {
  ...coreProjectGuides,
  ...mediaProjectGuides,
  ...fastaiProjectGuides,
  ...generativeProjectGuides,
}
