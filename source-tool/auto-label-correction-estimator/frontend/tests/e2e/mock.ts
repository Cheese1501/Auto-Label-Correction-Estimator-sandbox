// Serves the recorded API responses in ./fixtures to the studio, so the end-to-end tests run without
// the ALCE server, model weights, BDD100K images or CVAT. CVAT write calls are always mocked here.
import { readFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import type { Page, Route } from '@playwright/test'

const folder = join(dirname(fileURLToPath(import.meta.url)), 'fixtures')
// eslint-disable-next-line @typescript-eslint/no-explicit-any
export const fixture = (name: string): any => JSON.parse(readFileSync(join(folder, `${name}.json`), 'utf-8'))

export const BATCH_ID = 'batch-6b4c9961ff8c'
export const MANUAL_IMAGE = 'bcd02ab4-27b39461'
export const CORRECTION_IMAGE = 'b3e72283-595c3576'
export const TARGETS = ['0.1', '0.05', '0.02'] as const

/** Neutral stand-in for every image file: a 1280×720 gradient, no photo content. */
const PLACEHOLDER_IMAGE = `<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="720" viewBox="0 0 1280 720">
<defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#2b3550"/><stop offset="1" stop-color="#6b7591"/></linearGradient></defs>
<rect width="1280" height="720" fill="url(#g)"/></svg>`

export type MockOptions = { cvatConnected?: boolean; cvatWritable?: boolean }

const json = (route: Route, body: unknown, status = 200) => route.fulfill({ status, contentType: 'application/json', body: JSON.stringify(body) })

export async function mockApi(page: Page, options: MockOptions = {}) {
  const { cvatConnected = true, cvatWritable = true } = options
  const created: string[] = []
  await page.route('**/api/v5/**', async route => {
    const request = route.request()
    const url = new URL(request.url())
    const path = url.pathname.replace(/^.*\/api/, '')
    const target = url.searchParams.get('target') ?? '0.05'
    const method = request.method()

    if (path === '/v5/health') return json(route, fixture('health'))
    if (path === '/v5/research') return json(route, fixture('research'))
    if (path === '/v5/cases') return json(route, fixture('cases'))
    if (path === '/v5/batches' && method === 'GET') return json(route, fixture('batches'))
    if (path === '/v5/cvat/status') return json(route, cvatConnected
      ? { connected: true, writes_enabled: cvatWritable, sandbox_project: 'alce-sandbox-SIMULATED', sandbox_id: 1, schema_ready: true }
      : { connected: false, writes_enabled: false, error: 'CVAT is not reachable (test)' })
    if (path === '/v5/cvat/group-tasks') return cvatConnected ? json(route, fixture('cvat_group_tasks')) : json(route, { detail: 'CVAT is not reachable (test)' }, 503)

    const image = path.match(/^\/v5\/images\/([^/]+)(\/file)?$/)
    if (image) {
      if (image[2]) return route.fulfill({ status: 200, contentType: 'image/svg+xml', body: PLACEHOLDER_IMAGE })
      const id = decodeURIComponent(image[1])
      return [MANUAL_IMAGE, CORRECTION_IMAGE].includes(id) ? json(route, fixture(`image__${id}`)) : json(route, { detail: 'image not in the test fixtures' }, 404)
    }
    if (method === 'POST' && path === `/v5/batches/${BATCH_ID}/cvat/export`) {
      if (!cvatWritable) return json(route, { detail: 'administrator access required' }, 403)
      const plan = fixture(`cvat_plan__${BATCH_ID}__0.05`)
      return json(route, {
        tasks: plan.tasks.map((task: { task_name: string; decision: string }) => ({
          task_name: task.task_name, decision: task.decision, boxes: 12,
          final_file: 'cvat/exports/labels.final.xml', alce_metadata_removed: true,
        })),
      })
    }
    const batch = path.match(/^\/v5\/batches\/([^/]+)(\/cvat)?$/)
    if (batch && batch[1] !== 'sample') {
      if (!batch[2]) return json(route, fixture(`batch__${BATCH_ID}__${target}`))
      if (method === 'POST') {
        // Mocked creation: echoes the recorded plan's task names; nothing reaches a CVAT server.
        const plan = fixture(`cvat_plan__${BATCH_ID}__0.05`)
        created.push(target)
        return json(route, { tasks: plan.tasks.map((task: { task_name: string; decision: string; images: unknown[] }, index: number) => ({
          task_name: task.task_name, task_id: 1000 + index, decision: task.decision, created: true, frames: task.images.length,
          shapes_imported: 0, guidance_tags_imported: 0, url: `https://cvat.example.invalid/tasks/${1000 + index}` })) })
      }
      // The recorded plan (target 0.05) already has its tasks; other targets start unsent until the mocked POST.
      const plan = fixture(`cvat_plan__${BATCH_ID}__0.05`)
      const sent = target === '0.05' || created.includes(target)
      return json(route, { ...plan, writes_enabled: cvatWritable,
        tasks: plan.tasks.map((task: { status: object }, index: number) => ({ ...task, status: sent ? (target === '0.05' ? task.status
          : { exists: true, task_id: 1000 + index, url: `https://cvat.example.invalid/tasks/${1000 + index}`, jobs: [] }) : { exists: false } })) })
    }
    if (path === '/v5/batches' && method === 'POST') {
      // Upload stub: the recorded sample batch stands in for the analysed upload (navigation tests only).
      const view = fixture(`batch__${BATCH_ID}__${target}`)
      const files = (request.postDataBuffer()?.toString('latin1') ?? '').split('name="images"').length - 1
      if (files === 1) view.batch.image_ids = [view.images[0].image_id]
      return json(route, view)
    }
    return json(route, { detail: `no fixture for ${method} ${path}` }, 404)
  })
  return { created }
}

/** Wait until running animations (bars, fades) have finished, so measured values are final. */
export async function settle(page: Page) {
  await page.evaluate(async () => {
    await Promise.all(document.getAnimations().filter(animation => animation.effect?.getTiming().iterations !== Infinity).map(animation => animation.finished.catch(() => undefined)))
  })
  await page.waitForTimeout(150)
}
