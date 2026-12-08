import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { render, screen } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"

import type { ClinicalAssessmentResponse } from "@/lib/api/endpoints"
import { keys } from "@/lib/api/queries"

import { AssessmentResultView } from "./assessment-result-view"

// A made-up assessment (no real patient or run behind it).
const RESULT: ClinicalAssessmentResponse = {
  notice: null,
  disclaimer: "Research prototype, not for clinical use.",
  assessment: {
    id: 7,
    patient_id: 3,
    patient_code: "T-1",
    created_at: "2026-12-01T10:00:00Z",
    inputs: {
      features: {
        age: 62,
        sex: "female",
        smoking_status: "former",
        cigarettes_per_day: 20,
        smoking_duration: 30,
        years_since_quitting: 5,
        copd: 1,
      },
      ct_job_id: null,
    },
    clinical_risk: 0.012,
    plco_risk: 0.031,
    ct_score: null,
    fused_risk: null,
    risk: 0.012,
    risk_band: "low",
    model_version: "clinical=20261201-000000_clinical_test",
  },
  risk_basis: "clinical_risk",
  risk_band_note: null,
  risk_band_cutoffs: { low_below: 0.25, high_from: 0.75, source: "TEST ONLY" },
  plco_note: null,
  plco_horizon_years: 6,
  plco_source: "Tammemägi et al. 2013",
  top_shap: [
    {
      feature: "copd",
      value: "1.0",
      shap: -0.2,
      direction: "lower",
      text: "copd = 1.0: associated with lower predicted risk",
    },
    {
      feature: "smoking_duration",
      value: "30.0",
      shap: 0.6,
      direction: "higher",
      text: "smoking_duration = 30.0: associated with higher predicted risk",
    },
  ],
  shap_unit: "log-odds",
  shap_note: null,
  interpretation:
    "Positive SHAP values are associated with higher predicted risk, negative values associated with lower predicted risk. They describe the model, not biology.",
  runs: { clinical: "20261201-000000_clinical_test" },
  warnings: ["'smoking_status' = 'never' was not seen in training"],
}

function renderView(id: number, seed?: ClinicalAssessmentResponse) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  if (seed) client.setQueryData(keys.assessment(id), seed)
  return render(
    <QueryClientProvider client={client}>
      <AssessmentResultView id={id} />
    </QueryClientProvider>
  )
}

describe("AssessmentResultView", () => {
  it("shows the gauge, the comparison, the SHAP values and the inputs", () => {
    const { container } = renderView(7, RESULT)
    expect(screen.getByRole("heading", { name: "Assessment #7" })).toBeInTheDocument()
    expect(screen.getByRole("meter", { name: "Clinical model risk" })).toHaveAttribute(
      "data-band",
      "low"
    )
    expect(screen.getByRole("note")).toHaveTextContent("PLCOm2012's estimate is 2.6×")
    // SHAP labels name the input and the patient's value, largest |SHAP| first.
    const labels = screen.getAllByRole("row").map((r) => r.textContent ?? "")
    const shapRows = labels.filter((t) => t.includes(" = "))
    expect(shapRows[0]).toMatch(/^Years smoked = 30 years\+0\.60/)
    expect(shapRows[1]).toMatch(/^COPD = Yes−0\.20/)
    expect(screen.getByText("Former smoker")).toBeInTheDocument()
    expect(screen.getByText("Pack-years (derived)").nextSibling).toHaveTextContent("30.0")
    expect(screen.getByText(/was not seen in training/)).toBeInTheDocument()
    expect(container.textContent).not.toMatch(/\bcaus/i)
  })

  it("links Add CT scan to CT analysis with the patient chosen", () => {
    renderView(7, RESULT)
    expect(screen.getByRole("link", { name: /add ct scan/i })).toHaveAttribute(
      "href",
      "/ct?patient=T-1"
    )
    expect(screen.getByRole("link", { name: /assess again/i })).toHaveAttribute(
      "href",
      "/assessments/new?patient=T-1"
    )
  })

  it("says when there is no such assessment", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(
        async () =>
          new Response(JSON.stringify({ detail: "No assessment", code: "assessment_not_found" }), {
            status: 404,
            headers: { "Content-Type": "application/json" },
          })
      )
    )
    renderView(9)
    expect(screen.getByLabelText("Loading the assessment")).toBeInTheDocument()
    expect(await screen.findByText("No assessment #9")).toBeInTheDocument()
    expect(screen.getByRole("link", { name: /new assessment/i })).toHaveAttribute(
      "href",
      "/assessments/new"
    )
  })
})
