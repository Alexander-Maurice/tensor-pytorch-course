import { test, expect } from '@playwright/test'
import { lessons, projects } from '../src/data/course'

const routes = [
  '/',
  '/course',
  '/projects',
  '/cheatsheet',
  ...lessons.map(lesson => `/lesson/${lesson.slug}`),
  ...projects.map(project => `/project/${project.slug}`),
]

function safeName(route: string) {
  return route === '/' ? 'home' : route.slice(1).replaceAll('/', '-')
}

test('all course pages render without console errors, 404s or horizontal overflow', async ({ page }) => {
  const errors: string[] = []
  page.on('pageerror', error => errors.push(error.message))
  page.on('console', message => {
    if (message.type() === 'error') errors.push(message.text())
  })
  page.on('response', response => {
    if (response.status() === 404) errors.push(`404 ${response.url()}`)
  })

  for (const route of routes) {
    await page.setViewportSize({ width: 1440, height: 1000 })
    await page.goto(`/#${route}`)
    await page.waitForLoadState('networkidle')
    await expect(page.locator('h1')).toBeVisible()
    await page.screenshot({ path: `test-results/desktop-${safeName(route)}.png`, fullPage: true })

    await page.setViewportSize({ width: 375, height: 812 })
    await page.waitForTimeout(100)
    const overflow = await page.evaluate(() => document.documentElement.scrollWidth > document.documentElement.clientWidth)
    expect(overflow, `Horizontal overflow at ${route}`).toBe(false)
    await page.screenshot({ path: `test-results/mobile-${safeName(route)}.png`, fullPage: true })
  }
  expect(errors).toEqual([])
})

test('navigation, search, filters, code copy, tasks and progress work', async ({ page, context }) => {
  await context.grantPermissions(['clipboard-read', 'clipboard-write'])
  await page.goto('/#/')
  await page.getByRole('link', { name: 'Начать с первого урока' }).click()
  await expect(page).toHaveURL(/#\/lesson\/start$/)
  await expect(page.getByRole('heading', { name: 'Подготовка и первый запуск', exact: true })).toBeVisible()

  await page.getByRole('button', { name: 'Скопировать код' }).first().click()
  await expect(page.getByRole('button', { name: 'Код скопирован' })).toBeVisible()

  await page.getByText('Показать решение', { exact: true }).click()
  await expect(page.getByText('Возможное решение', { exact: true })).toBeVisible()
  await page.getByRole('button', { name: 'Отметить урок пройденным' }).click()
  await expect(page.getByRole('button', { name: 'Урок пройден — отменить отметку' })).toBeVisible()
  await page.reload()
  await expect(page.getByRole('button', { name: 'Урок пройден — отменить отметку' })).toBeVisible()

  await page.keyboard.press('ControlOrMeta+k')
  await page.getByPlaceholder('Например: тензоры, видео или Gradio').fill('GAN')
  await page.getByRole('link', { name: /Генеративная сеть/ }).first().click()
  await expect(page).toHaveURL(/#\/lesson\/generative$/)

  await page.keyboard.press('ControlOrMeta+k')
  await page.getByPlaceholder('Например: тензоры, видео или Gradio').fill('fastai')
  await page.getByRole('link', { name: /fastai: сначала результат/ }).click()
  await expect(page).toHaveURL(/#\/lesson\/fastai-intro$/)
  await expect(page.getByRole('heading', { name: 'fastai: сначала результат, потом детали', exact: true })).toBeVisible()

  await page.keyboard.press('ControlOrMeta+k')
  await page.getByPlaceholder('Например: тензоры, видео или Gradio').fill('MusicGen')
  await page.getByRole('link', { name: /Генератор музыки по описанию/ }).click()
  await expect(page).toHaveURL(/#\/project\/musicgen-audio$/)
  await expect(page.getByRole('heading', { name: 'Генератор музыки по описанию', exact: true })).toBeVisible()

  await page.getByRole('link', { name: 'Программа', exact: true }).first().click()
  await expect(page.getByRole('heading', { name: 'Дополнительные маршруты', exact: true })).toBeVisible()
  await page.getByRole('link', { name: 'Проекты', exact: true }).first().click()
  await page.getByRole('button', { name: 'Текст', exact: true }).click()
  await expect(page.locator('article')).toHaveCount(3)
  await expect(page.getByRole('heading', { name: 'Анализ тональности русского текста' })).toBeVisible()
  await expect(page.getByRole('heading', { name: 'Генератор текста на своём корпусе' })).toBeVisible()
  const sentimentProject = page.locator('article').filter({ has: page.getByRole('heading', { name: 'Анализ тональности русского текста' }) })
  await sentimentProject.getByRole('link', { name: 'Открыть проект' }).click()
  await expect(page).toHaveURL(/#\/project\/text-sentiment$/)
  await page.getByText('Модель отвечает LABEL_0', { exact: true }).click()
  await expect(page.getByText(/Проверь id2label/)).toBeVisible()

  await page.getByRole('button', { name: 'Включить тёмную тему' }).click()
  await expect(page.locator('html')).toHaveClass(/dark/)
  await page.screenshot({ path: 'test-results/dark-project.png', fullPage: false })
})

test('mobile menu is operable', async ({ page }) => {
  await page.setViewportSize({ width: 375, height: 812 })
  await page.goto('/#/')
  await page.getByRole('button', { name: 'Открыть меню' }).click()
  await expect(page.getByRole('dialog')).toBeVisible()
  await page.getByRole('link', { name: 'Шпаргалка', exact: true }).last().click()
  await expect(page).toHaveURL(/#\/cheatsheet$/)
  await expect(page.getByRole('heading', { name: 'Шпаргалка PyTorch' })).toBeVisible()
})


test('every project exposes its complete source archive and download action', async ({ page }) => {
  for (const project of projects) {
    const response = await page.request.get(`/starters/${project.slug}.zip`)
    expect(response.ok(), `ZIP request for ${project.slug}`).toBe(true)
    const body = await response.body()
    expect(body.byteLength, `ZIP size for ${project.slug}`).toBeGreaterThan(1000)
    expect(body.subarray(0, 2).toString(), `ZIP signature for ${project.slug}`).toBe('PK')

    await page.goto(`/#/project/${project.slug}`)
    const download = page.getByRole('link', { name: 'Скачать полный код', exact: true })
    await expect(download).toBeVisible()
    await expect(download).toHaveAttribute('href', `./starters/${project.slug}.zip`)
    await expect(download).toHaveAttribute('download', '')
  }
})


test('expanded lesson guides stay collapsed and open by mouse and keyboard', async ({ page }) => {
  for (const slug of ['first-training', 'text', 'fastai-training']) {
    const lesson = lessons.find(item => item.slug === slug)!
    await page.goto(`/#/lesson/${slug}`)
    await expect(page.locator('[data-lesson-guide]')).toBeVisible()
    await expect(page.getByRole('heading', { name: 'Сначала — вся идея урока', exact: true })).toBeVisible()
    await expect(page.locator('[data-guide-section]')).toHaveCount(lesson.sections.length)
    await expect(page.locator('[data-guide-details]')).toHaveCount(lesson.sections.length)

    const firstSection = page.locator('[data-guide-section]').first()
    const details = firstSection.locator('[data-guide-details]')
    const summary = details.locator('summary')
    const purpose = firstSection.getByRole('heading', { name: 'Зачем мы это делаем', exact: true })
    await expect(details).not.toHaveAttribute('open', '')
    await expect(purpose).toBeHidden()
    await summary.click()
    await expect(details).toHaveAttribute('open', '')
    await expect(firstSection.getByRole('heading', { name: 'Сначала простыми словами', exact: true })).toBeVisible()
    await expect(purpose).toBeVisible()
    await expect(firstSection.getByRole('heading', { name: 'Что должно получиться', exact: true })).toBeVisible()
    await expect(firstSection.getByRole('heading', { name: 'Если получилось не так', exact: true })).toBeVisible()
    await expect(details.locator('ol')).toBeVisible()

    if (slug === 'first-training') {
      await expect(firstSection.getByRole('heading', { name: 'Где это раскрыто в книгах', exact: true })).toBeVisible()
      await expect(details.getByText(/Лоуренс Морони · глава 1\./)).toBeVisible()
      await expect(details.getByText(/Эли Стивенс, Лука Антига, Томас Виман · глава 5\./)).toBeVisible()
    }

    await summary.press('Enter')
    await expect(purpose).toBeHidden()
    await summary.press('Enter')
    await expect(purpose).toBeVisible()
    await expect(page.getByText('Как проверить себя:', { exact: true })).toBeVisible()
    await page.getByText('Показать решение', { exact: true }).click()
    await expect(page.getByText('Возможное решение', { exact: true })).toBeVisible()
  }
})

test('expanded project guides and mobile step navigation work without changing routes', async ({ page }) => {
  for (const slug of ['fashion-classifier', 'fastai-pets', 'text-char-generator']) {
    const project = projects.find(item => item.slug === slug)!
    await page.goto(`/#/project/${slug}`)
    await expect(page.locator('[data-project-guide]')).toBeVisible()
    await expect(page.getByRole('heading', { name: 'Сначала — маршрут целиком', exact: true })).toBeVisible()
    await expect(page.locator('[data-project-step]')).toHaveCount(project.steps.length)
    await expect(page.locator('[data-guide-details]')).toHaveCount(project.steps.length)

    const firstStep = page.locator('[data-project-step]').first()
    const details = firstStep.locator('[data-guide-details]')
    await expect(details).not.toHaveAttribute('open', '')
    await expect(firstStep.getByRole('heading', { name: 'Зачем мы это делаем', exact: true })).toBeHidden()
    await details.locator('summary').click()
    await expect(firstStep.getByRole('heading', { name: 'Сначала простыми словами', exact: true })).toBeVisible()
    await expect(firstStep.getByRole('heading', { name: 'Зачем мы это делаем', exact: true })).toBeVisible()
    await expect(firstStep.getByRole('heading', { name: 'Порядок действий', exact: true })).toBeVisible()
    await expect(firstStep.getByRole('heading', { name: 'Если получилось не так', exact: true })).toBeVisible()
    await expect(details.locator('ol')).toBeVisible()
  }

  await page.setViewportSize({ width: 375, height: 812 })
  await page.goto('/#/project/fastai-pets')
  const contents = page.locator('details').filter({ hasText: 'Содержание проекта' })
  await contents.getByText('Содержание проекта', { exact: true }).click()
  await contents.getByRole('button').first().click()
  await expect(page).toHaveURL(/#\/project\/fastai-pets$/)
  await expect(page.locator('#step-1')).toBeInViewport()

  await page.getByRole('button', { name: 'Включить тёмную тему' }).click()
  await expect(page.locator('html')).toHaveClass(/dark/)
  await expect(page.locator('[data-project-guide]')).toBeVisible()
  await page.getByRole('button', { name: 'Включить светлую тему' }).click()
  await expect(page.locator('html')).not.toHaveClass(/dark/)
})
