/**
 * Create an assessment through the form, then find it on the dashboard and the
 * patients page. Runs against the synthetic demo only (playwright.config.ts).
 */
import { expect, test, type Page } from "@playwright/test"

/** A made-up pseudonymous code, new each run. */
const code = `E2E-${Date.now().toString(36).toUpperCase()}`

async function next(page: Page) {
  await page.getByRole("button", { name: /^next/i }).click()
}

test("an assessment created in the form shows on the dashboard", async ({ page }) => {
  await page.goto("/assessments/new")
  await expect(page.getByText(/not for clinical use/i).first()).toBeVisible()

  // Demographics
  await expect(page.getByRole("heading", { name: "Demographics" })).toBeVisible()
  await page.getByLabel("Patient code").fill(code)
  await page.getByLabel("Age", { exact: true }).fill("62")
  await page.getByRole("radio", { name: "Female" }).click()
  await next(page)

  // Smoking history
  await expect(page.getByRole("heading", { name: "Smoking history" })).toBeVisible()
  await page.getByRole("radio", { name: /Former smoker/ }).click()
  await page.getByLabel("Cigarettes per day").fill("20")
  await page.getByLabel("Years smoked").fill("30")
  await page.getByLabel("Years since quitting").fill("5")
  await next(page)

  // Medical history (and the demo model's own inputs, when it asks for them)
  await expect(page.getByRole("heading", { name: "Medical history" })).toBeVisible()
  for (const question of [
    "COPD (chronic bronchitis or emphysema)",
    "Personal history of cancer",
    "Lung cancer in a first-degree relative",
  ]) {
    await page
      .getByRole("radiogroup", { name: question })
      .getByRole("radio", { name: "No", exact: true })
      .click()
  }
  const assess = page.getByRole("button", { name: /assess risk/i })
  if (!(await assess.isVisible())) {
    await next(page)
    await expect(page.getByRole("heading", { name: "Other model inputs" })).toBeVisible()
  }
  await assess.click()

  // The saved assessment's own page
  await expect(page).toHaveURL(/\/assessments\/\d+$/, { timeout: 30_000 })
  await expect(page.getByRole("heading", { name: /^Assessment #\d+$/ })).toBeVisible()
  await expect(page.getByRole("link", { name: code })).toBeVisible()

  // The dashboard lists it among the recent assessments
  await page.goto("/")
  await expect(page.getByRole("heading", { name: "Dashboard" })).toBeVisible()
  const recent = page.getByRole("table")
  await expect(recent.getByRole("link", { name: code })).toBeVisible()
  await expect(page.getByText("Total assessments")).toBeVisible()

  // And the patients page finds the patient by code
  await page.goto("/patients")
  await page.getByLabel("Search patient codes").fill(code.toLowerCase())
  await expect(page.getByRole("row")).toHaveCount(2) // header + the patient
  await expect(page.getByRole("link", { name: code })).toBeVisible()
})
