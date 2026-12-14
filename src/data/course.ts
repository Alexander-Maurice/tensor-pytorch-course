import type { Lesson, Project } from '@/types/course'
import { module1Lessons } from './lessons/module1'
import { module2Lessons } from './lessons/module2'
import { module2CnnLessons } from './lessons/module2Cnn'
import { module3Lessons } from './lessons/module3'
import { module4Lessons } from './lessons/module4'
import { module5Lessons } from './lessons/module5'
import { foundationsExpanded } from './lessons/foundationsExpanded'
import { trainingExpanded } from './lessons/trainingExpanded'
import { visionSequenceExpanded } from './lessons/visionSequenceExpanded'
import { sequenceAdvancedExpanded } from './lessons/sequenceAdvancedExpanded'
import { llmExpanded } from './lessons/llmExpanded'
import { generativeProductionExpanded } from './lessons/generativeProductionExpanded'
import { coreProjects } from './projects/core'
import { mediaProjects } from './projects/media'
import { fastaiProjects } from './projects/fastai'
import { generativeProjects } from './projects/generative'
import { bookProjects } from './projects/books'

const lessonPool: Lesson[] = [
  ...module1Lessons,
  ...module2Lessons,
  ...module2CnnLessons,
  ...module3Lessons,
  ...module4Lessons,
  ...module5Lessons,
  ...foundationsExpanded.lessons,
  ...trainingExpanded.lessons,
  ...visionSequenceExpanded.lessons,
  ...sequenceAdvancedExpanded.lessons,
  ...llmExpanded.lessons,
  ...generativeProductionExpanded.lessons,
]

const route = [
  ['start', 'tensors', 'tensor-memory', 'autograd', 'first-training'],
  ['data-representations', 'datasets', 'validation', 'project-design'],
  ['nn-module', 'classification', 'save-debug', 'regularization', 'metrics'],
  ['pretrained', 'cnn-basics', 'transfer-learning', 'segmentation', 'vision-pipeline'],
  ['text-preparation', 'text', 'rnn', 'text-generation', 'time-series', 'sequence-models'],
  ['transformers', 'tokenizers', 'huggingface', 'llm-finetune', 'parameter-efficient', 'local-llm', 'rag'],
  ['generative', 'diffusion', 'diffusion-lora'],
  ['inference-serving', 'export-production', 'gradio', 'deployment'],
  ['audio', 'video', 'fastai-intro', 'fastai-data', 'fastai-training', 'fastai-deploy'],
]

const lessonBySlug = new Map(lessonPool.map(lesson => [lesson.slug, lesson]))
if (lessonBySlug.size !== lessonPool.length) throw new Error('Дублируются slug уроков')

export const lessons: Lesson[] = route.flatMap((slugs, moduleIndex) => slugs.map(slug => {
  const lesson = lessonBySlug.get(slug)
  if (!lesson) throw new Error(`Не найден урок ${slug}`)
  return { ...lesson, module: moduleIndex + 1 }
}))
if (lessons.length !== lessonPool.length) throw new Error('Маршрут курса не включает все уроки')

export const projects: Project[] = [
  ...coreProjects,
  ...bookProjects,
  ...mediaProjects,
  ...generativeProjects,
  ...fastaiProjects,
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
