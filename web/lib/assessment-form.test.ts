import { describe, expect, it } from "vitest"

import type { ClinicalInput } from "@/lib/api/endpoints"

import {
  asksPatientField,
  buildAssessmentSchema,
  defaultValues,
  NO_CT,
  toAssessmentRequest,
  UNKNOWN,
} from "./assessment-form"

const inputs: ClinicalInput[] = [
  { name: "marker", kind: "numeric", categories: [] },
  { name: "group", kind: "categorical", categories: ["g1", "g2"] },
]
const JOB = "0123456789abcdef0123456789abcdef"

function values(overrides: Partial<ReturnType<typeof defaultValues>> = {}) {
  return { ...defaultValues(inputs), patientCode: "P-1", ...overrides }
}

describe("buildAssessmentSchema", () => {
  const schema = buildAssessmentSchema(inputs)

  it("accepts blanks as unknown", () => {
    expect(schema.safeParse(values()).success).toBe(true)
  })

  it.each(["", "Jane Doe", "a".repeat(33), "-P1"])("rejects the patient code %j", (code) => {
    expect(schema.safeParse(values({ patientCode: code })).success).toBe(false)
  })

  it("checks numbers, categories, age and the CT job", () => {
    expect(schema.safeParse(values({ features: { marker: "abc", group: UNKNOWN } })).success).toBe(
      false
    )
    expect(
      schema.safeParse(values({ features: { marker: "1e400", group: UNKNOWN } })).success
    ).toBe(false)
    expect(schema.safeParse(values({ features: { marker: "", group: "g3" } })).success).toBe(false)
    expect(schema.safeParse(values({ age: "61.5" })).success).toBe(false)
    expect(schema.safeParse(values({ age: "131" })).success).toBe(false)
    expect(schema.safeParse(values({ ctJobId: "not-a-job" })).success).toBe(false)
    expect(schema.safeParse(values({ age: "61", ctJobId: JOB })).success).toBe(true)
  })
})

describe("toAssessmentRequest", () => {
  it("sends unknowns as null and numbers as numbers", () => {
    const form = values({ features: { marker: " 1.5 ", group: UNKNOWN } })
    expect(toAssessmentRequest(form, inputs)).toEqual({
      patient: { code: "P-1", age: null, sex: null },
      features: { marker: 1.5, group: null },
      ct_job_id: null,
    })
  })

  it("passes the patient details, category and CT job", () => {
    const form = values({
      age: "61",
      sex: "female",
      ctJobId: JOB,
      features: { marker: "", group: "g2" },
    })
    expect(toAssessmentRequest(form, inputs)).toEqual({
      patient: { code: "P-1", age: 61, sex: "female" },
      features: { marker: null, group: "g2" },
      ct_job_id: JOB,
    })
  })

  it("does not modify the form values", () => {
    const form = values({ features: { marker: "2", group: "g1" } })
    const copy = structuredClone(form)
    toAssessmentRequest(form, inputs)
    expect(form).toEqual(copy)
  })
})

describe("defaultValues and asksPatientField", () => {
  it("prefills a valid CT job only", () => {
    expect(defaultValues(inputs, { ctJobId: JOB }).ctJobId).toBe(JOB)
    expect(defaultValues(inputs, { ctJobId: "../x" }).ctJobId).toBe(NO_CT)
  })
  it("asks for age only when the model does not take it", () => {
    expect(asksPatientField(inputs, "age")).toBe(true)
    expect(
      asksPatientField([...inputs, { name: "age", kind: "numeric", categories: [] }], "age")
    ).toBe(false)
  })
})
