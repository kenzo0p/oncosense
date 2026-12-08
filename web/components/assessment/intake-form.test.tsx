import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { render, screen, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { beforeEach, describe, expect, it, vi } from "vitest"

import type { ClinicalInput, ClinicalModel } from "@/lib/api/endpoints"
import { keys } from "@/lib/api/queries"

import { IntakeForm } from "./intake-form"

const router = vi.hoisted(() => ({ push: vi.fn() }))
vi.mock("next/navigation", () => ({ useRouter: () => router }))

const num = (name: string): ClinicalInput => ({ name, kind: "numeric", categories: [] })

/** A served model on the schema fields (synthetic; no real run behind it). */
const MODEL: ClinicalModel = {
  available: true,
  run: "20261201-000000_clinical_test",
  model_type: "LogisticRegression",
  inputs: [
    num("age"),
    num("education"),
    num("bmi"),
    num("copd"),
    num("personal_cancer_history"),
    num("family_history_lung_cancer"),
    num("cigarettes_per_day"),
    num("smoking_duration"),
    num("years_since_quitting"),
    { name: "sex", kind: "categorical", categories: ["female", "male"] },
    { name: "smoking_status", kind: "categorical", categories: ["current", "former"] },
  ],
  reference_inputs: [],
  reference_model: null,
}

const SAVED = {
  assessment: { id: 7, patient_code: "T-1" },
  risk_basis: "clinical_risk",
  top_shap: [],
  warnings: [],
}

function json(body: unknown, status = 200) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  })
}

let fetchMock: ReturnType<typeof vi.fn>
let client: QueryClient

beforeEach(() => {
  router.push.mockReset()
  fetchMock = vi.fn(async (url: string) => {
    const path = new URL(url).pathname
    if (path === "/api/patients")
      return json({ items: [], total: 0, limit: 500, offset: 0, notice: null, disclaimer: "x" })
    if (path === "/api/predict/clinical") return json(SAVED)
    return json({ detail: "Not found", code: "not_found" }, 404)
  })
  vi.stubGlobal("fetch", fetchMock)
  client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
})

function renderForm(model: ClinicalModel = MODEL) {
  const user = userEvent.setup()
  render(
    <QueryClientProvider client={client}>
      <IntakeForm model={model} />
    </QueryClientProvider>
  )
  return user
}

const heading = () => screen.getByRole("heading", { level: 2 })
const next = (user: ReturnType<typeof userEvent.setup>) =>
  user.click(screen.getByRole("button", { name: /next/i }))

async function fillDemographics(user: ReturnType<typeof userEvent.setup>, age = "62") {
  await user.type(screen.getByLabelText("Patient code"), "T-1")
  await user.type(screen.getByLabelText("Age"), age)
  await user.click(screen.getByRole("radio", { name: "Female" }))
  await user.type(screen.getByLabelText("BMI"), "27.5")
  await next(user)
}

describe("IntakeForm validation", () => {
  it("shows inline messages and stays on the step when required fields are empty", async () => {
    const user = renderForm()
    expect(heading()).toHaveTextContent("Demographics")
    await next(user)
    expect(await screen.findByText("Enter the patient's code")).toBeInTheDocument()
    expect(screen.getByText("Enter the age in years")).toBeInTheDocument()
    expect(screen.getByText("Choose the sex")).toBeInTheDocument()
    expect(screen.getByLabelText("Age")).toHaveAttribute("aria-invalid", "true")
    expect(heading()).toHaveTextContent("Demographics")
  })

  it.each(["39", "91"])("refuses an age of %s (40 to 90)", async (age) => {
    const user = renderForm()
    await user.type(screen.getByLabelText("Age"), age)
    await next(user)
    expect(await screen.findByText("Age must be from 40 to 90 years")).toBeInTheDocument()
  })

  it("clears a message once the value is fixed", async () => {
    const user = renderForm()
    const age = screen.getByLabelText("Age")
    await user.type(age, "95")
    await next(user)
    expect(await screen.findByText("Age must be from 40 to 90 years")).toBeInTheDocument()
    await user.clear(age)
    await user.type(age, "90")
    expect(screen.queryByText("Age must be from 40 to 90 years")).not.toBeInTheDocument()
  })

  it("refuses a name as the patient code", async () => {
    const user = renderForm()
    await user.type(screen.getByLabelText("Patient code"), "Jane Doe")
    await next(user)
    expect(await screen.findByText(/pseudonymous code/)).toBeInTheDocument()
  })

  it("asks years since quitting of former smokers only", async () => {
    const user = renderForm()
    await fillDemographics(user)
    expect(heading()).toHaveTextContent("Smoking history")

    await user.click(screen.getByRole("radio", { name: /Current smoker/ }))
    expect(screen.getByLabelText("Cigarettes per day")).toBeInTheDocument()
    expect(screen.queryByLabelText("Years since quitting")).not.toBeInTheDocument()

    await user.click(screen.getByRole("radio", { name: /Former smoker/ }))
    expect(screen.getByLabelText("Years since quitting")).toBeInTheDocument()

    await user.click(screen.getByRole("radio", { name: /Never smoked/ }))
    expect(screen.queryByLabelText("Cigarettes per day")).not.toBeInTheDocument()
    expect(screen.queryByLabelText("Years since quitting")).not.toBeInTheDocument()
    expect(screen.getByTestId("pack-years")).toHaveTextContent("0.0")
  })

  it("needs the smoking amounts of a former smoker, within the age", async () => {
    const user = renderForm()
    await fillDemographics(user, "50")
    await user.click(screen.getByRole("radio", { name: /Former smoker/ }))
    await next(user)
    expect(await screen.findByText("Enter the cigarettes smoked per day")).toBeInTheDocument()
    expect(screen.getByText("Enter the years smoked")).toBeInTheDocument()
    expect(screen.getByText(/Enter the years since quitting/)).toBeInTheDocument()

    await user.type(screen.getByLabelText("Cigarettes per day"), "20")
    await user.type(screen.getByLabelText("Years smoked"), "40")
    await user.type(screen.getByLabelText("Years since quitting"), "11")
    await next(user)
    expect(
      await screen.findByText("Years smoked plus years since quitting cannot be more than the age")
    ).toBeInTheDocument()
    expect(heading()).toHaveTextContent("Smoking history")
  })

  it("shows pack-years as the amounts are typed", async () => {
    const user = renderForm()
    await fillDemographics(user)
    await user.click(screen.getByRole("radio", { name: /Current smoker/ }))
    expect(screen.getByTestId("pack-years")).toHaveTextContent("—")
    await user.type(screen.getByLabelText("Cigarettes per day"), "30")
    await user.type(screen.getByLabelText("Years smoked"), "20")
    expect(screen.getByTestId("pack-years")).toHaveTextContent("30.0")
    await user.clear(screen.getByLabelText("Cigarettes per day"))
    await user.type(screen.getByLabelText("Cigarettes per day"), "10")
    expect(screen.getByTestId("pack-years")).toHaveTextContent("10.0")
  })
})

describe("IntakeForm submit", () => {
  it("asks for each medical-history answer, then saves and opens the result", async () => {
    const user = renderForm()
    await fillDemographics(user)
    await user.click(screen.getByRole("radio", { name: /Former smoker/ }))
    await user.type(screen.getByLabelText("Cigarettes per day"), "20")
    await user.type(screen.getByLabelText("Years smoked"), "30")
    await user.type(screen.getByLabelText("Years since quitting"), "5")
    await next(user)
    expect(heading()).toHaveTextContent("Medical history")

    await user.click(screen.getByRole("button", { name: /assess risk/i }))
    expect(await screen.findAllByText("Choose yes, no or unknown")).toHaveLength(3)
    expect(fetchMock).not.toHaveBeenCalledWith(
      expect.stringContaining("/api/predict/clinical"),
      expect.anything()
    )

    const groups = screen.getAllByRole("radiogroup")
    await user.click(within(groups[0]).getByRole("radio", { name: "Yes" }))
    await user.click(within(groups[1]).getByRole("radio", { name: "No" }))
    await user.click(within(groups[2]).getByRole("radio", { name: "Unknown" }))
    await user.click(screen.getByRole("button", { name: /assess risk/i }))

    await vi.waitFor(() => expect(router.push).toHaveBeenCalledWith("/assessments/7"))
    const call = fetchMock.mock.calls.find(([url]) => String(url).endsWith("/predict/clinical"))
    expect(call?.[1]?.method).toBe("POST")
    expect(JSON.parse(String(call?.[1]?.body))).toEqual({
      patient: { code: "T-1", age: 62, sex: "female" },
      features: {
        age: 62,
        education: null,
        bmi: 27.5,
        copd: 1,
        personal_cancer_history: 0,
        family_history_lung_cancer: null,
        cigarettes_per_day: 20,
        smoking_duration: 30,
        years_since_quitting: 5,
        sex: "female",
        smoking_status: "former",
      },
      ct_job_id: null,
    })
    // The result page opens from the cache, without asking the API again.
    expect(client.getQueryData(keys.assessment(7))).toEqual(SAVED)
  })

  it("shows the API's error and stays on the form", async () => {
    fetchMock.mockImplementation(async (url: string) => {
      const path = new URL(url).pathname
      if (path === "/api/patients")
        return json({ items: [], total: 0, limit: 500, offset: 0, notice: null, disclaimer: "x" })
      return json({ detail: "1 value(s) of 'age' outside [55, 74]", code: "invalid_input" }, 422)
    })
    const user = renderForm()
    await fillDemographics(user)
    await user.click(screen.getByRole("radio", { name: /Never smoked/ }))
    await next(user)
    for (const group of screen.getAllByRole("radiogroup"))
      await user.click(within(group).getByRole("radio", { name: "No" }))
    await user.click(screen.getByRole("button", { name: /assess risk/i }))
    expect(await screen.findByText("The assessment was not saved")).toBeInTheDocument()
    expect(screen.getByText(/outside \[55, 74\]/)).toBeInTheDocument()
    expect(router.push).not.toHaveBeenCalled()
  })

  it("adds a step for the served model's other inputs", async () => {
    const demo: ClinicalModel = {
      ...MODEL,
      inputs: [num("demo_marker_a")],
    }
    const user = renderForm(demo)
    expect(screen.getByText(/does not take any of these fields/)).toBeInTheDocument()
    expect(screen.getAllByText("Not sent: the served model does not take it.").length).toBe(2)
    expect(screen.getByRole("button", { name: /Other model inputs/ })).toBeDisabled()
    await fillDemographics(user)
    await user.click(screen.getByRole("radio", { name: /Never smoked/ }))
    await next(user)
    for (const group of screen.getAllByRole("radiogroup"))
      await user.click(within(group).getByRole("radio", { name: "Unknown" }))
    await next(user)
    expect(heading()).toHaveTextContent("Other model inputs")
    await user.type(screen.getByLabelText("Demo marker a"), "x")
    await user.click(screen.getByRole("button", { name: /assess risk/i }))
    expect(await screen.findByText(/Enter a number/)).toBeInTheDocument()
  })
})
