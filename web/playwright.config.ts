/**
 * End-to-end tests (e2e/*.spec.ts): the dashboard against a real API.
 *
 * `npm run e2e` starts its own servers on other ports than `make api` / `make web`:
 * the SYNTHETIC demo API (needs `make demo` first) on a fresh database in
 * data/demo/e2e/, and a production build of the dashboard pointed at it. Nothing real
 * is read or written; `make demo-clean` removes it all.
 */
import { defineConfig, devices } from "@playwright/test"

const API_PORT = 8101
const WEB_PORT = 3101
const API_URL = `http://localhost:${API_PORT}`
const WEB_URL = `http://localhost:${WEB_PORT}`
const E2E_DIR = "data/demo/e2e"

export default defineConfig({
  testDir: "./e2e",
  fullyParallel: false,
  forbidOnly: !!process.env.CI,
  retries: process.env.CI ? 1 : 0,
  workers: 1,
  reporter: process.env.CI ? "list" : [["list"], ["html", { open: "never" }]],
  use: { baseURL: WEB_URL, trace: "retain-on-failure" },
  projects: [{ name: "chromium", use: { ...devices["Desktop Chrome"] } }],
  webServer: [
    {
      // From the repo root; a fresh test database each run.
      command:
        `cd .. && rm -rf ${E2E_DIR} && mkdir -p ${E2E_DIR} && ` +
        `LUNGRISK_SERVING_CONFIG=configs/serving_demo.yaml ` +
        `LUNGRISK_DATABASE_URL=sqlite:///${E2E_DIR}/api.db ` +
        `LUNGRISK_CT_JOBS_DIR=${E2E_DIR}/ct_jobs ` +
        `LUNGRISK_CORS_ORIGINS=${WEB_URL} ` +
        `$([ -x .venv/bin/python ] && echo .venv/bin/python || echo python) ` +
        `-m uvicorn api.main:app --port ${API_PORT}`,
      url: `${API_URL}/health`,
      reuseExistingServer: false,
      timeout: 120_000,
    },
    {
      command: `npm run build && npx next start --port ${WEB_PORT}`,
      env: { NEXT_DIST_DIR: ".next-e2e", NEXT_PUBLIC_API_URL: API_URL },
      url: `${WEB_URL}/about`,
      reuseExistingServer: false,
      timeout: 300_000,
    },
  ],
})
