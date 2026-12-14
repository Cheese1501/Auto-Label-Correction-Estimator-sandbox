// Responsive layout: every page at every size and theme has no horizontal overflow, keeps the three
// navigation entries on screen, and the image overlay stays aligned with the photo.
import { expect, test, type Page } from '@playwright/test'
import { BATCH_ID, MANUAL_IMAGE, mockApi, settle } from './mock'
import { PAGES, openPage, overflow } from './pages'

const THEMES = ['dark', 'light'] as const

const SIZES: [number, number][] = [
  [360, 740], [390, 844], [412, 915], [844, 390], [932, 430],
  [600, 960], [768, 1024], [820, 1180], [1024, 768], [1180, 820],
  [1280, 800], [1366, 768], [1440, 900], [1920, 1080], [2560, 1440],
  [599, 900], [899, 900], [900, 900], [1199, 900], [1200, 900],
]
for (const theme of THEMES) for (const [width, height] of SIZES) {
  test(`no overflow, navigation reachable: ${width}x${height} ${theme}`, async ({ page }) => {
    await mockApi(page)
    await page.addInitScript(value => localStorage.setItem('alce-studio-theme', value), theme)
    await page.setViewportSize({ width, height })
    for (const path of PAGES) {
      await openPage(page, path)
      expect(await overflow(page), `${path} overflows`).toEqual([])
      await expect(page.locator('html')).toHaveAttribute('data-theme', theme)
      for (const name of ['Phân tích', 'Công việc', 'Nghiên cứu']) {
        const link = page.locator('.nav-links a', { hasText: name })
        await expect(link, `${path}: ${name}`).toBeInViewport()
      }
    }
  })
}

for (const [width, height] of [[320, 667], [360, 740], [820, 1180], [1366, 768], [1920, 1080]]) {
  test(`research panels fit ${width}x${height}`, async ({ page }) => {
    await mockApi(page)
    await page.setViewportSize({ width, height })
    await openPage(page, '/research')
    for (const tab of await page.getByRole('tab').all()) {
      await tab.click()
      await expect(tab).toHaveAttribute('aria-selected', 'true')
      const panel = page.getByRole('tabpanel')
      await expect(panel).toBeVisible()
      expect(await overflow(page)).toEqual([])
      expect(await panel.locator('.research-kpis .figure').evaluateAll(figures =>
        figures.every(figure => figure.scrollWidth <= figure.clientWidth + 1))).toBe(true)
      if (width >= 1366) {
        const bounds = (await panel.boundingBox())!
        expect(bounds.y + bounds.height).toBeLessThan(height)
      }
    }
  })
}

test('batch verdict has room on tablet and all viewer layers are visible on phone', async ({ page }) => {
  await mockApi(page)
  await page.setViewportSize({ width: 820, height: 1180 })
  await openPage(page, `/analysis/${BATCH_ID}`)
  const verdict = await page.locator('.verdict').boundingBox()
  const result = await page.locator('.verdict-main').boundingBox()
  expect(result!.width / verdict!.width).toBeGreaterThan(0.4)

  await page.setViewportSize({ width: 360, height: 740 })
  await openPage(page, `/analysis/${BATCH_ID}/image/${MANUAL_IMAGE}`)
  const layers = page.locator('.layer-group button')
  await expect(layers).toHaveCount(4)
  for (const layer of await layers.all()) {
    await expect(layer).toBeInViewport({ ratio: 0.99 })
    expect((await layer.boundingBox())!.height).toBeGreaterThanOrEqual(44)
  }
})

/** Overlay and photo boxes on screen; they must coincide within one pixel. */
async function overlayOffset(page: Page) {
  return page.evaluate(() => {
    const image = document.querySelector('.stage img')!.getBoundingClientRect(), svg = document.querySelector('svg.overlay')!.getBoundingClientRect()
    return Math.max(Math.abs(image.left - svg.left), Math.abs(image.top - svg.top), Math.abs(image.width - svg.width), Math.abs(image.height - svg.height))
  })
}

for (const [width, height] of [[390, 844], [844, 390], [820, 1180], [1440, 900], [2560, 1440]] as [number, number][]) {
  test(`overlay stays on the photo: ${width}x${height}`, async ({ page }) => {
    await mockApi(page)
    await page.setViewportSize({ width, height })
    await openPage(page, `/analysis/${BATCH_ID}/image/${MANUAL_IMAGE}`)
    await expect(page.locator('svg.overlay rect.box').first()).toBeAttached()
    expect(await overlayOffset(page)).toBeLessThanOrEqual(1)
    const zoom = page.getByRole('button', { name: 'Phóng to' })
    await zoom.click(); await zoom.click()
    await settle(page)
    expect(await overlayOffset(page)).toBeLessThanOrEqual(1)
    // Box strokes keep a visible on-screen width at any scale.
    const stroke = await page.evaluate(() => {
      const rect = document.querySelector<SVGRectElement>('svg.overlay rect.box')!
      return Number(rect.getAttribute('stroke-width')) * (rect.ownerSVGElement!.getBoundingClientRect().width / 1280)
    })
    expect(stroke).toBeGreaterThanOrEqual(1)
    await page.setViewportSize({ width: height, height: width })
    await settle(page)
    expect(await overlayOffset(page)).toBeLessThanOrEqual(1)
  })
}
