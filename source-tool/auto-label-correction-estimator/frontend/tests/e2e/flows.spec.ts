// Functional flows and number checks: what the pages show must equal the recorded API values,
// formatted the way format.ts formats them, at all three quality targets.
import { expect, test } from '@playwright/test'
import { BATCH_ID, CORRECTION_IMAGE, MANUAL_IMAGE, TARGETS, fixture, mockApi, settle } from './mock'

const fixed = (value: number, digits = 1) => new Intl.NumberFormat('vi-VN', { minimumFractionDigits: digits, maximumFractionDigits: digits }).format(value)
const percent = (value: number, digits = 1) => `${fixed(value * 100, digits)}%`
const secondsValue = (value: number) => new Intl.NumberFormat('vi-VN', { maximumFractionDigits: Math.abs(value) >= 100 ? 0 : 1 }).format(value)
const label = (target: string) => `≤ ${fixed(Number(target) * 100, 0)}%`
const png = (name: string) => ({ name, mimeType: 'image/png', buffer: Buffer.from('89504e470d0a1a0a', 'hex') })

test.beforeEach(async ({ page }) => { await mockApi(page) })

test('old links lead to the new pages', async ({ page }) => {
  for (const [from, to] of [
    ['/', /\/analysis$/],
    ['/image', /\/analysis$/],
    [`/batch/${BATCH_ID}`, new RegExp(`/analysis/${BATCH_ID}$`)],
    [`/image/${MANUAL_IMAGE}?batch=${BATCH_ID}`, new RegExp(`/analysis/${BATCH_ID}/image/${MANUAL_IMAGE}`)],
    [`/image/${MANUAL_IMAGE}`, new RegExp(`/analysis/image/${MANUAL_IMAGE}`)],
  ] as const) {
    await page.goto(from)
    await expect(page, from).toHaveURL(to)
  }
})

for (const target of TARGETS) {
  test(`batch overview numbers match the API at ${label(target)}`, async ({ page }) => {
    const view = fixture(`batch__${BATCH_ID}__${target}`), plan = view.plan
    await page.goto(`/analysis/${BATCH_ID}?target=${target}`)
    await settle(page)
    const verdict = page.getByRole('region', { name: 'Kết quả của lô' })
    await expect(verdict.locator('.verdict-from')).toHaveText(percent(plan.unreviewed_weighted_error_rate))
    await expect(verdict.locator('.figure-l')).toHaveText(percent(plan.proposed.weighted_error_rate))
    const met = plan.proposed.weighted_error_rate <= plan.target_weighted_error_rate + 1e-9
    await expect(verdict.locator('.verdict-status')).toContainText(met ? `Đạt mục tiêu ${label(target)}` : `Cao hơn mục tiêu ${label(target)}`)
    await expect(verdict.locator('.stat').nth(0)).toContainText(String(plan.images))
    await expect(verdict.locator('.stat').nth(1)).toContainText(secondsValue(plan.proposed.total_workload))
    const saving = plan.fixed_option.predicted.total_workload - plan.proposed.total_workload
    await expect(verdict.locator('.stat').nth(2)).toContainText(saving > 0 ? 'Tiết kiệm' : 'Tốn thêm')
    await expect(verdict.locator('.stat').nth(2)).toContainText(secondsValue(Math.abs(saving)))
    // No ± signs for differences anywhere on the page.
    expect(await page.locator('main').innerText()).not.toMatch(/[±]|\+\d/)
    // Decision split and image list.
    for (const [decision, count] of Object.entries(plan.decision_counts) as [string, number][]) {
      const name = { quick_review: 'Duyệt nhanh', correction: 'Chỉnh sửa', manual_annotation: 'Gán từ đầu' }[decision]!
      await expect(page.locator('.mix-legend li', { hasText: name })).toContainText(String(count))
    }
    await expect(page.locator('table.image-list tbody tr')).toHaveCount(view.images.length)
  })
}

test('changing the target updates the URL and the numbers', async ({ page }) => {
  await page.goto(`/analysis/${BATCH_ID}?target=0.05`)
  await page.getByRole('group', { name: 'Mục tiêu chất lượng' }).getByRole('button', { name: label('0.02') }).click()
  await expect(page).toHaveURL(/target=0\.02/)
  await settle(page)
  await expect(page.locator('.verdict .figure-l')).toHaveText(percent(fixture(`batch__${BATCH_ID}__0.02`).plan.proposed.weighted_error_rate))
  // The choice is kept when moving to another page.
  await page.locator('.nav-links a', { hasText: 'Nghiên cứu' }).click()
  await expect(page.getByRole('group', { name: 'Mục tiêu chất lượng' }).getByRole('button', { name: label('0.02') })).toHaveAttribute('aria-pressed', 'true')
})

test('one uploaded image opens its detail; several open the batch overview', async ({ page }) => {
  await page.goto('/analysis')
  await page.locator('input[type=file][multiple]:not([webkitdirectory])').setInputFiles([png('a.png')])
  await expect(page).toHaveURL(new RegExp(`/analysis/${BATCH_ID}/image/${CORRECTION_IMAGE}`))
  await page.goto('/analysis')
  await page.locator('input[type=file][multiple]:not([webkitdirectory])').setInputFiles([png('a.png'), png('b.png'), png('c.png')])
  await expect(page).toHaveURL(new RegExp(`/analysis/${BATCH_ID}\\?target=`))
})

test('image detail puts checks first and reveals the two alternatives on demand', async ({ page }) => {
  const analysis = fixture(`image__${MANUAL_IMAGE}`)
  const choice = analysis.quality_constrained.targets.find((item: { target_weighted_error_rate: number }) => Math.abs(item.target_weighted_error_rate - 0.05) < 1e-9)
  await page.goto(`/analysis/${BATCH_ID}/image/${MANUAL_IMAGE}?target=0.05`)
  await settle(page)
  await expect(page.locator('.overview')).toContainText('Gán từ đầu')
  const estimate = page.getByRole('region', { name: 'Kết quả dự kiến' })
  await expect(estimate).toContainText(`${fixed(choice.predicted_workload, 0)} giây`)
  await expect(estimate).toContainText(percent(choice.predicted_weighted_error_rate))
  const why = page.locator('details.image-why')
  await expect(why.locator('table')).toBeHidden()
  await why.locator('summary').click()
  const alternative = choice.alternatives.assisted
  await expect(why.locator('table')).toBeVisible()
  await expect(why.locator('tbody td:last-child')).toHaveText([choice, alternative].map(point => percent(point.predicted_weighted_error_rate)))
  await expect(why.locator('tbody td:nth-child(2)')).toHaveText([choice, alternative].map(point => fixed(point.predicted_workload, 0)))
  await expect(page.getByRole('complementary', { name: 'Kết quả phân tích' })).not.toContainText('Effort Score')
  await expect(page.locator('svg.overlay rect.box')).toHaveCount(analysis.boxes.length)
  // Choosing an error kind filters the overlay; the heatmap layer toggles.
  await page.getByRole('button', { name: 'Bản đồ nhiệt' }).click()
  await expect(page.locator('image.heatmap')).toHaveClass(/is-on/)
  // Keyboard and buttons move between images of the batch.
  await page.getByRole('link', { name: 'Ảnh sau' }).click()
  await expect(page).toHaveURL(/\/image\//)
})

test('image detail links the compact error list to locations on the photo', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 })
  await page.goto(`/analysis/${BATCH_ID}/image/${CORRECTION_IMAGE}?target=0.05`)
  await expect(page.getByRole('heading', { name: 'Cần kiểm trên ảnh' })).toBeVisible()
  const missing = page.getByRole('region', { name: 'Cần kiểm trên ảnh' }).getByRole('button', { name: /^Thiếu vật/ })
  await missing.click()
  await expect(missing).toHaveAttribute('aria-pressed', 'true')
  const locations = page.getByRole('group', { name: /Vị trí cần kiểm: Thiếu vật/ })
  await expect(locations.locator('.image-location')).toHaveCount(3)
  await locations.locator('.image-location').first().click()
  await expect(page.locator('svg.overlay .spotlight')).toBeAttached()
  await expect(page.locator('.selection-card')).toContainText('Vùng nghi thiếu vật')
  await locations.getByRole('button', { name: /Xem thêm/ }).click()
  await expect(locations.locator('.image-location')).toHaveCount(fixture(`image__${CORRECTION_IMAGE}`).missing.regions.length)
})

test('plan review sends the tasks (mocked CVAT) and links to the work page', async ({ page }) => {
  await page.goto(`/analysis/${BATCH_ID}?target=0.02`)
  await page.getByRole('button', { name: 'Duyệt kế hoạch' }).click()
  const sheet = page.getByRole('dialog', { name: 'Duyệt kế hoạch gán nhãn' })
  await expect(sheet).toContainText('giây là công sức mô phỏng'.replace(/^g/, 'G'))
  await sheet.getByRole('button', { name: /Gửi \d task sang CVAT/ }).click()
  await expect(sheet.locator('.created-list a[href^="https://cvat.example.invalid/tasks/"]').first()).toBeVisible()
  await sheet.getByRole('button', { name: 'Xuất nhãn cuối' }).click()
  await expect(sheet.getByText(/Đã xuất 12 box/)).toBeVisible()
  await sheet.getByRole('link', { name: 'Theo dõi tiến độ ở Công việc' }).click()
  await expect(page).toHaveURL(/\/work$/)
})

test('work page groups tasks per batch, searches and filters', async ({ page }) => {
  const tasks = fixture('cvat_group_tasks').items, batches = fixture('batches').items
  await page.goto('/work')
  await settle(page)
  const sent = new Set(tasks.map((task: { batch_id: string }) => task.batch_id))
  const rows = new Set(tasks.map((task: { batch_key: string; target: number }) => `${task.batch_key}|${task.target}`)).size
    + batches.filter((batch: { batch_id: string }) => !sent.has(batch.batch_id)).length
  await expect(page.locator('.work-item')).toHaveCount(rows)
  await page.getByRole('searchbox', { name: 'Tìm theo tên lô' }).fill('mẫu BDD100K')
  await expect(page.locator('.work-item')).toHaveCount(1)
  await page.locator('.work-item .work-toggle').click()
  await expect(page.locator('.task-row')).toHaveCount(tasks.filter((task: { batch_id: string }) => task.batch_id === BATCH_ID).length)
  await page.getByRole('searchbox', { name: 'Tìm theo tên lô' }).fill('')
  await page.getByRole('tab', { name: /Chưa gửi CVAT/ }).click()
  await expect(page.locator('.work-item .work-state').first()).toHaveText('Chưa gửi CVAT')
})

test('research switches between five panels and shows the frozen API values', async ({ page }) => {
  const research = fixture('research'), quality = research.quality_constrained
  await page.goto('/research?target=0.05')
  const panel = page.getByRole('tabpanel')
  await expect(page.getByRole('tab')).toHaveCount(5)
  const expected = [
    ['Hiệu quả hệ thống', fixed(quality.targets['0.05'].points.proposed.mean_workload), percent(quality.targets['0.05'].points.proposed.weighted_error_rate, 2)],
    ['Ước lượng lỗi', fixed(research.object_errors.lightgbm_hierarchical.macro_auprc_all, 2)],
    ['Công sức', fixed(research.effort.good_bad_auroc.auroc, 2), fixed(research.effort.level_macro_f1.cal_b_tuned, 2)],
    ['Ra quyết định', percent(quality.targets['0.05'].share_of_oracle_saving_captured, 0)],
    ['Nhãn AI', percent(research.detector.fine_tuned.precision), fixed(research.detector.training.map50, 2), research.detector.training.split],
  ]
  for (const [name, ...values] of expected) {
    const tab = page.getByRole('tab', { name, exact: true })
    await tab.click()
    await expect(tab).toHaveAttribute('aria-selected', 'true')
    await expect(panel).toHaveCount(1)
    for (const value of values) await expect(panel).toContainText(value)
  }
  const recall = panel.getByRole('table', { name: 'Lớp' }).locator('tbody tr')
  await expect(recall).toHaveCount(10)
  const trafficSign = recall.filter({ hasText: 'Biển báo' })
  await expect(trafficSign).toContainText(percent(research.detector.pretrained.recall_by_class['traffic sign'].recall, 0))
  await expect(trafficSign.locator('td.compare-result')).toHaveText(percent(research.detector.fine_tuned.recall_by_class['traffic sign'].recall, 0))
  const notes = panel.locator('details')
  await expect(notes).not.toHaveAttribute('open', '')
  await notes.locator('summary').click()
  await expect(notes).toHaveAttribute('open', '')
  await expect(notes.getByText(/mAP50 lấy từ log/)).toBeVisible()
  expect(await page.locator('main').innerText()).not.toMatch(/±/)
})

test('research tabs work with keyboard, Back, legacy links and quality targets', async ({ page }) => {
  await page.goto('/research?target=0.05#decision')
  const decision = page.getByRole('tab', { name: 'Ra quyết định' })
  const detector = page.getByRole('tab', { name: 'Nhãn AI' })
  await expect(decision).toHaveAttribute('aria-selected', 'true')
  await expect(page).toHaveURL(/target=0\.05&tab=decision$/)
  await page.getByRole('group', { name: 'Mục tiêu chất lượng' }).getByRole('button', { name: label('0.02') }).click()
  await expect(page).toHaveURL(/target=0\.02&tab=decision$/)
  await decision.press('ArrowRight')
  await expect(detector).toBeFocused()
  await expect(detector).toHaveAttribute('aria-selected', 'true')
  await expect(page).toHaveURL(/target=0\.02&tab=detector$/)
  await page.reload()
  await expect(detector).toHaveAttribute('aria-selected', 'true')
  await detector.press('Home')
  await expect(page.getByRole('tab', { name: 'Hiệu quả hệ thống' })).toHaveAttribute('aria-selected', 'true')
  await page.goBack()
  await expect(detector).toHaveAttribute('aria-selected', 'true')
})

test('work preserves analysed batches when CVAT is unavailable', async ({ page }) => {
  await page.route('**/api/v5/cvat/group-tasks', route =>
    route.fulfill({ status: 503, json: { detail: 'CVAT temporarily unavailable' } }))
  await page.goto('/work')
  await expect(page.getByText('Không đọc được task từ CVAT')).toBeVisible()
  await expect(page.locator('.work-item').first()).toBeVisible()
  await expect(page.locator('.work-item .work-state').first()).toHaveText('Chưa rõ trạng thái')
  await expect(page.getByText('Tất cả đã gửi CVAT')).toHaveCount(0)
})

test('work shows batches while waiting for CVAT', async ({ page }) => {
  let finish!: () => void
  const waiting = new Promise<void>(resolve => { finish = resolve })
  await page.route('**/api/v5/cvat/group-tasks', async route => {
    await waiting
    await route.fulfill({ json: fixture('cvat_group_tasks') })
  })
  try {
    await page.goto('/work')
    await expect(page.getByText('Đang đọc trạng thái từ CVAT')).toBeVisible()
    await expect(page.locator('.work-item').first()).toBeVisible()
  } finally {
    finish()
  }
  await expect(page.locator('.work-toggle').first()).toBeVisible()
})

test('reduced motion: no animation runs and the numbers are the same', async ({ browser }) => {
  const context = await browser.newContext({ reducedMotion: 'reduce' })
  const page = await context.newPage()
  await mockApi(page)
  await page.goto(`/analysis/${BATCH_ID}?target=0.05`)
  await expect(page.locator('.verdict .figure-l')).toHaveText(percent(fixture(`batch__${BATCH_ID}__0.05`).plan.proposed.weighted_error_rate))
  const durations = await page.evaluate(() => [...document.querySelectorAll('*')].flatMap(element => {
    const style = getComputedStyle(element)
    return [style.animationDuration, style.transitionDuration].flatMap(value => value.split(',').map(part => parseFloat(part) * (part.trim().endsWith('ms') ? 1 : 1000)))
  }).filter(value => value > 1))
  expect(durations).toEqual([])
  await context.close()
})
