import { defineConfig, devices } from '@playwright/test';
// @ts-ignore Node is supplied by the Playwright runtime.
import { existsSync } from 'node:fs';

declare const process: { env: Record<string, string | undefined> };

/**
 * End-to-end journeys against a real API and the built web app.
 *
 * `scripts/e2e_server.py` starts a throwaway Django API (fresh SQLite database,
 * `bootstrap_dev` workspace, fake OpenAI-compatible chat provider). The web app is
 * built and served with `vite preview`, which proxies /api to that API.
 * GPU training is stubbed in the browser; see e2e/fixtures.ts.
 */
const apiPort = Number(process.env.E2E_API_PORT || 8765);
const webPort = Number(process.env.E2E_WEB_PORT || 4173);
const python = process.env.E2E_PYTHON || (existsSync('../.venv/bin/python') ? '../.venv/bin/python' : 'python3');
const executablePath = process.env.E2E_CHROMIUM_PATH || undefined;
// Render in the pinned CI container from any machine, for visual baselines:
//   docker run --rm --network host --init mcr.microsoft.com/playwright:v1.64.1-noble \
//     npx -y playwright@1.64.1 run-server --port 3000 --host 127.0.0.1
//   E2E_WS_ENDPOINT=ws://127.0.0.1:3000/ npx playwright test e2e/visual.spec.ts --update-snapshots
const wsEndpoint = process.env.E2E_WS_ENDPOINT || undefined;

export default defineConfig({
  testDir: './e2e',
  outputDir: './test-results/e2e',
  snapshotPathTemplate: '{testDir}/__screenshots__/{testFilePath}/{arg}{ext}',
  fullyParallel: true,
  forbidOnly: !!process.env.CI,
  retries: process.env.CI ? 1 : 0,
  workers: process.env.CI ? 3 : undefined,
  timeout: 60_000,
  expect: {
    timeout: 10_000,
    toHaveScreenshot: { maxDiffPixelRatio: 0.01, animations: 'disabled', caret: 'hide', scale: 'css', stylePath: './e2e/screenshot.css' },
  },
  reporter: process.env.CI ? [['github'], ['html', { open: 'never', outputFolder: 'playwright-report' }]] : [['list']],
  use: {
    baseURL: `http://127.0.0.1:${webPort}`,
    trace: 'retain-on-failure',
    screenshot: 'only-on-failure',
    timezoneId: 'UTC',
    locale: 'en-US',
    colorScheme: 'light',
    launchOptions: executablePath ? { executablePath } : {},
    connectOptions: wsEndpoint ? { wsEndpoint } : undefined,
  },
  projects: [{ name: 'chromium', use: { ...devices['Desktop Chrome'], viewport: { width: 1440, height: 900 } } }],
  webServer: [
    {
      command: `${python} ../scripts/e2e_server.py --port ${apiPort}`,
      url: `http://127.0.0.1:${apiPort}/api/v1/health/`,
      reuseExistingServer: !process.env.CI,
      timeout: 180_000,
      stdout: 'pipe',
      stderr: 'pipe',
    },
    {
      command: `npx vite build --logLevel warn && npx vite preview --host 127.0.0.1 --port ${webPort} --strictPort`,
      url: `http://127.0.0.1:${webPort}/`,
      reuseExistingServer: !process.env.CI,
      timeout: 180_000,
      env: { VITE_API_URL: `http://127.0.0.1:${apiPort}`, VITE_LIVE_URL: `http://127.0.0.1:${apiPort + 2}` },
    },
  ],
});
