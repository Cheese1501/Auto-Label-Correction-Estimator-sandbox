// Public demo build (VITE_ALCE_PUBLIC_DEMO=true): visitors only see the batches their own browser
// created, never the server's batch list, the BDD100K samples or ground-truth evaluation.
import { expect, test } from '@playwright/test'
import { BATCH_ID, MANUAL_IMAGE, mockApi } from './mock'

test('public demo hides samples and other visitors\' batches', async ({ page }) => {
  await mockApi(page, { cvatWritable: false })
  const calls: string[] = []
  page.on('request', request => { if (request.url().includes('/api/')) calls.push(`${request.method()} ${new URL(request.url()).pathname}`) })
  await page.goto('/analysis')
  await expect(page.getByRole('heading', { name: 'Phân tích' })).toBeVisible()
  await expect(page.locator('main')).not.toContainText('ảnh mẫu')
  await expect(page.locator('main')).not.toContainText('Ảnh mẫu BDD100K')
  // Nothing created in this browser yet: no batch list request, no sample cases request.
  expect(calls.filter(call => call === 'GET /api/v5/batches' || call.startsWith('GET /api/v5/cases'))).toEqual([])

  // Work page: the recorded CVAT tasks belong to batches this browser did not create, so none show.
  await page.goto('/work')
  await expect(page.locator('main')).toContainText('Chưa có lô nào')
  await expect(page.locator('.work-item')).toHaveCount(0)

  // After creating a batch here, only that batch and its tasks appear.
  await page.evaluate(id => localStorage.setItem('alce-own-batches', JSON.stringify([id])), BATCH_ID)
  await page.reload()
  await expect(page.locator('.work-item')).toHaveCount(1)
  await expect(page.locator('.work-item')).toContainText('Lô mẫu BDD100K')
  expect(calls).not.toContain('GET /api/v5/batches')

  await page.goto(`/analysis/${BATCH_ID}?target=0.05`)
  await page.getByRole('button', { name: 'Duyệt kế hoạch' }).click()
  const review = page.getByRole('dialog')
  await expect(review.getByText('Bản demo công khai:', { exact: false })).toBeVisible()
  await expect(review.getByRole('button', { name: 'Xuất nhãn cuối' })).toHaveCount(0)
  await expect(review.getByRole('button', { name: 'Đã gửi sang CVAT' })).toBeDisabled()

  // No ground-truth switch on the image page.
  await page.goto(`/analysis/${BATCH_ID}/image/${MANUAL_IMAGE}`)
  await expect(page.locator('svg.overlay')).toBeAttached()
  await expect(page.getByRole('button', { name: /Nhãn chuẩn/ })).toHaveCount(0)
})
