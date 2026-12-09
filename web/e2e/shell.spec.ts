/**
 * The shell's navigation and the hospital sign-in screens. Runs against the synthetic
 * demo only (playwright.config.ts). Sign-in is not implemented in the API, so the login
 * screen must say so and stay on the page.
 */
import { expect, test } from "@playwright/test"

const NAV: [string, RegExp][] = [
  ["New assessment", /New assessment/],
  ["CT analysis", /CT analysis/],
  ["Patients", /Patients/],
  ["Model performance", /Model performance/],
  ["About", /About/],
  ["Dashboard", /Dashboard/],
]

test("every sidebar link opens its page, with the notices shown", async ({ page }) => {
  await page.goto("/")
  for (const [name, heading] of NAV) {
    await page
      .getByRole("link", { name: new RegExp(`^${name}`) })
      .first()
      .click()
    await expect(page.getByRole("heading", { level: 1, name: heading })).toBeVisible()
    await expect(page.getByText("Research prototype, not for clinical use.")).toBeVisible()
  }
})

test("choosing a hospital leads to its login, which says sign-in is unavailable", async ({
  page,
}) => {
  await page.goto("/login")
  await expect(page.getByText(/not for clinical use/i).first()).toBeVisible()
  await page.getByLabel("Search hospitals").fill("chest")
  await page.getByRole("radio", { name: /Demo Chest Institute/ }).click()
  await page.getByRole("button", { name: /Continue/ }).click()
  await expect(page).toHaveURL(/\/login\/demo-chest-institute$/)

  await page.getByLabel("Email or user ID").fill("e2e-user")
  await page.getByLabel("Password", { exact: true }).fill("not-a-real-password")
  await page.getByRole("button", { name: "Show password" }).click()
  await expect(page.getByLabel("Password", { exact: true })).toHaveAttribute("type", "text")
  await page.getByRole("button", { name: "Sign in" }).click()
  await expect(page.getByText("Sign-in is not available yet")).toBeVisible()
  await expect(page).toHaveURL(/\/login\/demo-chest-institute$/)

  await page.goto("/")
  await expect(page.getByRole("link", { name: /Demo Chest Institute/ }).first()).toBeVisible()
})
