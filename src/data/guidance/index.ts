import type { LessonGuide, ProjectGuide } from '@/types/course'
import { module1Guides } from './module1'
import { module2Guides } from './module2'
import { module2CnnGuides } from './module2Cnn'
import { module3Guides } from './module3'
import { module4Guides } from './module4'
import { module5Guides } from './module5'
import { foundationsExpanded } from '../lessons/foundationsExpanded'
import { trainingExpanded } from '../lessons/trainingExpanded'
import { visionSequenceExpanded } from '../lessons/visionSequenceExpanded'
import { sequenceAdvancedExpanded } from '../lessons/sequenceAdvancedExpanded'
import { llmExpanded } from '../lessons/llmExpanded'
import { generativeProductionExpanded } from '../lessons/generativeProductionExpanded'
import { coreProjectGuides } from './projectsCore'
import { mediaProjectGuides } from './projectsMedia'
import { fastaiProjectGuides } from './projectsFastai'
import { generativeProjectGuides } from './projectsGenerative'
import { bookProjectGuides } from '../projects/books'

export const lessonGuides: Record<string, LessonGuide> = {
  ...module1Guides, ...module2Guides, ...module2CnnGuides, ...module3Guides, ...module4Guides, ...module5Guides,
  ...foundationsExpanded.guides, ...trainingExpanded.guides, ...visionSequenceExpanded.guides,
  ...sequenceAdvancedExpanded.guides, ...llmExpanded.guides, ...generativeProductionExpanded.guides,
}

export const projectGuides: Record<string, ProjectGuide> = {
  ...coreProjectGuides, ...mediaProjectGuides, ...fastaiProjectGuides, ...generativeProjectGuides, ...bookProjectGuides,
}
