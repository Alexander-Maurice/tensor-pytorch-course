import { expect, test } from '@playwright/test'
import { lessons, projects } from '../src/data/course'
import { modules } from '../src/data/modules'
import { bookSources } from '../src/data/bookCoverage'

test('compiled course contains the complete route and all source chapters', () => {
  expect(lessons).toHaveLength(45)
  expect(projects).toHaveLength(15)
  expect(modules).toHaveLength(9)
  expect(new Set(lessons.map(lesson => lesson.slug)).size).toBe(lessons.length)
  expect(new Set(projects.map(project => project.slug)).size).toBe(projects.length)
  expect(bookSources.map(book => book.chapters.length)).toEqual([20, 15])

  const slugs = new Set(lessons.map(lesson => lesson.slug))
  for (const book of bookSources) {
    book.chapters.forEach((chapter, index) => {
      expect(chapter.number, `${book.id} chapter numbering`).toBe(index + 1)
      expect(chapter.title.trim()).not.toBe('')
      expect(chapter.topics.length).toBeGreaterThan(0)
      expect(chapter.lessonSlugs.length).toBeGreaterThan(0)
      chapter.lessonSlugs.forEach(slug => expect(slugs.has(slug), `${book.id} ${chapter.number}: ${slug}`).toBe(true))
    })
  }
})

test('source map is navigable and every chapter has lesson links', async ({ page }) => {
  await page.goto('/#/course')
  await expect(page.getByRole('heading', { name: 'Две книги. Один понятный маршрут.' })).toBeVisible()
  for (const book of bookSources) {
    await page.getByText(`Показать карту: ${book.chapters.length} глав → уроки`, { exact: true }).click()
    for (const chapter of book.chapters) {
      const section = page.locator(`[data-book-chapter="${book.id}-${chapter.number}"]`)
      await expect(section).toBeVisible()
      await expect(section.getByRole('link')).toHaveCount(chapter.lessonSlugs.length)
    }
  }
})
