// Shared page helpers of the layout and device tests.
import { expect, type Page } from '@playwright/test'
import { BATCH_ID, MANUAL_IMAGE, settle } from './mock'

export const PAGES = ['/analysis', `/analysis/${BATCH_ID}`, `/analysis/${BATCH_ID}/image/${MANUAL_IMAGE}`, '/work', '/research']

export async function openPage(page: Page, path: string) {
  await page.goto(path)
  await expect(page.locator('main')).toBeVisible()
  await expect(page.locator('[aria-busy="true"]')).toHaveCount(0)
  // Scroll through once so charts that grow on first sight are drawn, then measure at rest.
  await page.evaluate(async () => {
    for (let y = 0; y < document.documentElement.scrollHeight; y += 500) { scrollTo(0, y); await new Promise(resolve => setTimeout(resolve, 30)) }
    scrollTo(0, 0)
  })
  await settle(page)
}

/** Horizontal overflow of the document and of any element that is not an intended scroller. */
export async function overflow(page: Page) {
  return page.evaluate(() => {
    const result: string[] = []
    const root = document.documentElement
    if (root.scrollWidth > root.clientWidth + 1) result.push(`document ${root.scrollWidth} > ${root.clientWidth}`)
    for (const element of document.querySelectorAll<HTMLElement>('main *')) {
      const style = getComputedStyle(element)
      const scroller = ['auto', 'scroll'].includes(style.overflowX)
      if (scroller || style.display === 'none' || style.position === 'fixed') continue
      const box = element.getBoundingClientRect()
      if (box.width && box.right > root.clientWidth + 1 && !element.closest('.scroll-x, .viewport, .filmstrip, .layer-group, .tabs, .research-tablist, .column-scroll')) {
        result.push(`${element.tagName.toLowerCase()}.${element.className} right ${Math.round(box.right)}`)
      }
    }
    return result.slice(0, 5)
  })
}
