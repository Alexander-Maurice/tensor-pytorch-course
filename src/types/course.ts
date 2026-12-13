export type DocLink = {
  label: string
  url: string
}

export type CodeBlock = {
  title: string
  language: string
  code: string
}

export type LessonSection = {
  heading: string
  body: string[]
  bullets?: string[]
  code?: CodeBlock
  note?: {
    tone: 'idea' | 'warning' | 'tip'
    title: string
    text: string
  }
}

export type Lesson = {
  slug: string
  title: string
  eyebrow: string
  description: string
  duration: number
  module: number
  outcomes: string[]
  sections: LessonSection[]
  task: {
    title: string
    instructions: string
    hint: string
    solution: string
  }
  docs: DocLink[]
}

export type ProjectStep = {
  title: string
  goal: string
  body: string[]
  code?: CodeBlock
  check: string
}

export type Project = {
  slug: string
  title: string
  shortTitle: string
  tagline: string
  description: string
  level: 'Старт' | 'Уверенно' | 'Погружение'
  mode: 'С нуля' | 'Дообучение' | 'Готовая модель'
  duration: string
  modality: string
  stack: string[]
  result: string
  prerequisites: string[]
  steps: ProjectStep[]
  pitfalls: { title: string; text: string }[]
  docs: DocLink[]
}

export type Module = {
  id: number
  title: string
  subtitle: string
  description: string
}

export type LessonSectionGuide = {
  why: string
  steps: string[]
  expected: string
  fix: string
}

export type LessonGuide = {
  problem: string
  analogy: string
  connection: string
  result: string
  practiceCheck: string
  sections: LessonSectionGuide[]
}

export type ProjectStepGuide = {
  why: string
  actions: string[]
  fix: string
}

export type ProjectGuide = {
  idea: string
  route: string[]
  finish: string
  steps: ProjectStepGuide[]
}
