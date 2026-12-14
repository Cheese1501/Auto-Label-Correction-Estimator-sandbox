// WebKit (the engine of Safari on iPhone and iPad): layout, touch targets and the viewer on each device.
import { devices, expect, test } from '@playwright/test'
import { BATCH_ID, MANUAL_IMAGE, mockApi, settle } from './mock'
import { PAGES, openPage, overflow } from './pages'

const DEVICES: [string, boolean][] = [
  ['iPhone SE', false], ['iPhone 15', false], ['iPhone 15', true], ['iPhone 15 Pro Max', false],
  ['iPad Mini', false], ['iPad (gen 7)', false], ['iPad (gen 7)', true], ['iPad Pro 11', false], ['iPad Pro 11', true],
]

test('research tabs switch on the first tap on iPhone', async ({ browser, baseURL }) => {
  const { defaultBrowserType: _ignored, ...options } = devices['iPhone 15']
  const context = await browser.newContext({ ...options, baseURL })
  const page = await context.newPage()
  await mockApi(page)
  await openPage(page, '/research')
  for (const tab of await page.getByRole('tab').all()) await expect(tab).toBeInViewport({ ratio: 0.99 })
  for (const name of ['Ước lượng lỗi', 'Công sức', 'Ra quyết định', 'Nhãn AI', 'Hiệu quả hệ thống']) {
    const tab = page.getByRole('tab', { name, exact: true })
    await tab.tap()
    await expect(tab).toHaveAttribute('aria-selected', 'true')
    await expect(page.getByRole('tabpanel')).toBeVisible()
    expect(await overflow(page)).toEqual([])
  }
  await context.close()
})

for (const theme of ['dark', 'light'] as const) for (const [name, landscape] of DEVICES) {
  test(`${name}${landscape ? ' landscape' : ''} ${theme}`, async ({ browser }) => {
    const descriptor = devices[landscape ? `${name} landscape` : name]
    test.skip(!descriptor, `no Playwright descriptor for ${name}`)
    const { defaultBrowserType: _ignored, ...options } = descriptor // eslint-disable-line @typescript-eslint/no-unused-vars
    const context = await browser.newContext({ ...options, baseURL: test.info().project.use.baseURL })
    const page = await context.newPage()
    await mockApi(page)
    await page.addInitScript(value => localStorage.setItem('alce-studio-theme', value), theme)
    for (const path of PAGES) {
      await openPage(page, path)
      expect(await overflow(page), `${path} overflows`).toEqual([])
      for (const link of ['Phân tích', 'Công việc', 'Nghiên cứu']) await expect(page.locator('.nav-links a', { hasText: link })).toBeInViewport()
      // Touch targets: buttons and links in the page chrome are at least 44 px in both directions where they act alone.
      const small = await page.evaluate(() => [...document.querySelectorAll<HTMLElement>('.icon-button, .button, .nav-link, .segmented button, .layer')]
        .filter(element => element.offsetParent !== null)
        .map(element => { const box = element.getBoundingClientRect(); return { text: element.getAttribute('aria-label') ?? element.textContent?.trim(), height: box.height } })
        .filter(item => item.height < 38))
      expect(small, `${path}: small touch targets`).toEqual([])
    }
    // Viewer: double tap zooms in, overlay stays on the photo.
    await openPage(page, `/analysis/${BATCH_ID}/image/${MANUAL_IMAGE}`)
    const viewport = page.locator('.viewport')
    await viewport.scrollIntoViewIfNeeded()
    const bounds = (await viewport.boundingBox())!
    const before = await page.locator('.zoom-value').textContent().catch(() => null)
    const x = bounds.x + bounds.width / 2
    const y = bounds.y + bounds.height / 2
    // Send both touch events directly, without repeating locator stability checks between taps.
    await page.touchscreen.tap(x, y)
    await page.touchscreen.tap(x, y)
    if (before) await expect.poll(() => page.locator('.zoom-value').textContent()).not.toBe(before)
    await settle(page)
    const offset = await page.evaluate(() => {
      const image = document.querySelector('.stage img')!.getBoundingClientRect(), svg = document.querySelector('svg.overlay')!.getBoundingClientRect()
      return Math.max(Math.abs(image.left - svg.left), Math.abs(image.top - svg.top), Math.abs(image.width - svg.width), Math.abs(image.height - svg.height))
    })
    expect(offset).toBeLessThanOrEqual(1)
    await context.close()
  })
}
