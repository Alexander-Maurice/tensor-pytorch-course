import { expect, test } from '@playwright/test'
import { spawnSync } from 'node:child_process'
import { lessons, projects } from '../src/data/course'

test('all lesson and project Python snippets parse successfully', () => {
  const blocks = [
    ...lessons.flatMap(lesson => [
      ...lesson.sections.filter(section => section.code?.language === 'python').map(section => ({ name: `${lesson.slug}: ${section.code!.title}`, code: section.code!.code })),
      { name: `${lesson.slug}: task`, code: lesson.task.solution },
    ]),
    ...projects.flatMap(project => project.steps.filter(step => step.code?.language === 'python').map(step => ({ name: `${project.slug}: ${step.code!.title}`, code: step.code!.code }))),
  ]
  const checker = `import ast, json, sys
blocks = json.load(sys.stdin)
errors = []
for block in blocks:
    try:
        ast.parse(block['code'])
    except SyntaxError as error:
        errors.append(f"{block['name']}: {error.msg} at line {error.lineno}")
print('\\n'.join(errors))
sys.exit(bool(errors))`
  const result = spawnSync('python3', ['-c', checker], { input: JSON.stringify(blocks), encoding: 'utf-8' })
  expect(result.status, result.stdout + result.stderr).toBe(0)
})

test('content structure and documentation links stay complete', () => {
  for (const lesson of lessons) {
    expect(lesson.sections.length, lesson.slug).toBe(3)
    expect(lesson.outcomes.length, lesson.slug).toBeGreaterThanOrEqual(3)
    expect(lesson.docs.length, lesson.slug).toBeGreaterThan(0)
    lesson.docs.forEach(doc => expect(doc.url).toMatch(/^https:\/\//))
  }
  for (const project of projects) {
    expect(project.steps.length, project.slug).toBe(6)
    expect(project.pitfalls.length, project.slug).toBeGreaterThanOrEqual(3)
    expect(project.docs.length, project.slug).toBeGreaterThan(0)
  }
})
