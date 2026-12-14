// End-to-end tests of the studio UI against recorded API fixtures (tests/e2e/fixtures); no ALCE
// server, CVAT or BDD100K image is needed. Run: npm run test:e2e
import { defineConfig, devices } from '@playwright/test'

const PORT = 5174
const PUBLIC_DEMO_PORT = 5175

export default defineConfig({
  testDir: 'tests/e2e',
  timeout: 60_000,
  expect: { timeout: 10_000 },
  fullyParallel: true,
  workers: process.env.CI ? 2 : 4,
  reporter: [['list']],
  use: { trace: 'retain-on-failure' },
  projects: [
    { name: 'chromium', testIgnore: [/devices\.spec/, /public-demo\.spec/], use: { ...devices['Desktop Chrome'], baseURL: `http://localhost:${PORT}` } },
    { name: 'webkit', testMatch: /devices\.spec/, use: { browserName: 'webkit', baseURL: `http://localhost:${PORT}` } },
    { name: 'public-demo', testMatch: /public-demo\.spec/, use: { ...devices['Desktop Chrome'], baseURL: `http://localhost:${PUBLIC_DEMO_PORT}` } },
  ],
  webServer: [
    { command: `npx vite --port ${PORT} --strictPort`, url: `http://localhost:${PORT}`, reuseExistingServer: !process.env.CI, timeout: 60_000 },
    { command: `npx vite --port ${PUBLIC_DEMO_PORT} --strictPort`, url: `http://localhost:${PUBLIC_DEMO_PORT}`, reuseExistingServer: !process.env.CI, timeout: 60_000,
      env: { VITE_ALCE_PUBLIC_DEMO: 'true' } },
  ],
})
