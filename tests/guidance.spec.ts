import { expect, test } from '@playwright/test'
import { lessons, projects } from '../src/data/course'
import { lessonGuides, projectGuides } from '../src/data/guidance'
import { getLessonBookReferences, lessonDeepDives, projectDeepDives } from '../src/data/deepDives'

function expectText(value: string, label: string) {
  expect(value.trim(), label).not.toBe('')
}

test('every lesson has a complete guide for every section', () => {
  expect(Object.keys(lessonGuides)).toHaveLength(lessons.length)

  for (const lesson of lessons) {
    const guide = lessonGuides[lesson.slug]
    expect(guide, `Guide for ${lesson.slug}`).toBeDefined()
    expectText(guide.problem, `${lesson.slug}: problem`)
    expectText(guide.analogy, `${lesson.slug}: analogy`)
    expectText(guide.connection, `${lesson.slug}: connection`)
    expectText(guide.result, `${lesson.slug}: result`)
    expectText(guide.practiceCheck, `${lesson.slug}: practice check`)
    expect(guide.sections, `${lesson.slug}: section count`).toHaveLength(lesson.sections.length)

    guide.sections.forEach((section, index) => {
      const label = `${lesson.slug}: section ${index + 1}`
      expectText(section.why, `${label}: why`)
      expect(section.steps.length, `${label}: step count`).toBeGreaterThanOrEqual(4)
      section.steps.forEach((step, stepIndex) => expectText(step, `${label}: step ${stepIndex + 1}`))
      expectText(section.expected, `${label}: expected result`)
      expectText(section.fix, `${label}: troubleshooting`)
    })
  }
})

test('every project has a complete route and guide for every step', () => {
  expect(Object.keys(projectGuides)).toHaveLength(projects.length)

  for (const project of projects) {
    const guide = projectGuides[project.slug]
    expect(guide, `Guide for ${project.slug}`).toBeDefined()
    expectText(guide.idea, `${project.slug}: idea`)
    expectText(guide.finish, `${project.slug}: finish`)
    expect(guide.route.length, `${project.slug}: route length`).toBeGreaterThanOrEqual(4)
    guide.route.forEach((item, index) => expectText(item, `${project.slug}: route item ${index + 1}`))
    expect(guide.steps, `${project.slug}: step count`).toHaveLength(project.steps.length)
    expect(guide.steps, `${project.slug}: six documented steps`).toHaveLength(6)

    guide.steps.forEach((step, index) => {
      const label = `${project.slug}: step ${index + 1}`
      expectText(step.why, `${label}: why`)
      expect(step.actions.length, `${label}: action count`).toBeGreaterThanOrEqual(2)
      step.actions.forEach((action, actionIndex) => expectText(action, `${label}: action ${actionIndex + 1}`))
      expectText(step.fix, `${label}: troubleshooting`)
    })
  }
})

test('all 135 lesson sections have substantial plain-language deep dives', () => {
  expect(Object.keys(lessonDeepDives).sort()).toEqual(lessons.map(lesson => lesson.slug).sort())

  for (const lesson of lessons) {
    const deepDives = lessonDeepDives[lesson.slug]
    expect(deepDives, `Deep dives for ${lesson.slug}`).toBeDefined()
    expect(deepDives, `${lesson.slug}: three explanations`).toHaveLength(3)
    expect(deepDives, `${lesson.slug}: section count`).toHaveLength(lesson.sections.length)
    deepDives.forEach((text, index) => {
      expectText(text, `${lesson.slug}: deep dive ${index + 1}`)
      expect(text.trim().length, `${lesson.slug}: substantial explanation ${index + 1}`).toBeGreaterThanOrEqual(120)
    })
  }
})

test('all 90 project steps have substantial plain-language deep dives', () => {
  expect(Object.keys(projectDeepDives).sort()).toEqual(projects.map(project => project.slug).sort())

  for (const project of projects) {
    const deepDives = projectDeepDives[project.slug]
    expect(deepDives, `Deep dives for ${project.slug}`).toBeDefined()
    expect(deepDives, `${project.slug}: six explanations`).toHaveLength(6)
    expect(deepDives, `${project.slug}: step count`).toHaveLength(project.steps.length)
    deepDives.forEach((text, index) => {
      expectText(text, `${project.slug}: deep dive ${index + 1}`)
      expect(text.trim().length, `${project.slug}: substantial explanation ${index + 1}`).toBeGreaterThanOrEqual(120)
    })
  }
})

test('lesson book references contain real mapped chapters and topics', () => {
  for (const lesson of lessons) {
    const references = getLessonBookReferences(lesson.slug)
    for (const reference of references) {
      expectText(reference.label, `${lesson.slug}: book chapter label`)
      expect(reference.label, `${lesson.slug}: numbered chapter`).toMatch(/глава \d+\./)
      expect(reference.topics.length, `${lesson.slug}: chapter topics`).toBeGreaterThan(0)
      reference.topics.forEach(topic => expectText(topic, `${lesson.slug}: book topic`))
    }
  }

  expect(getLessonBookReferences('first-training')).toHaveLength(2)
  expect(getLessonBookReferences('diffusion')).toHaveLength(1)
})
