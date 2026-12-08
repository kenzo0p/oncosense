import { describe, expect, it } from "vitest"

import { parseServedModels } from "./endpoints"

const base = { notice: null, disclaimer: "Not for clinical use." }

describe("parseServedModels", () => {
  it("reads the clinical inputs and the CT upload settings", () => {
    const models = parseServedModels({
      ...base,
      models: {
        clinical: {
          available: true,
          run: "run-a",
          inputs: [
            { name: "marker", kind: "numeric", categories: [] },
            { name: "group", kind: "categorical", categories: ["g1", "g2"] },
          ],
        },
        ct: { available: false, reason: "serving.ct_run is null" },
        ctnodule: {
          available: true,
          run: "run-b",
          upload: { formats: [".nii.gz"], max_upload_mb: 64 },
        },
      },
    })
    expect(models.clinical?.inputs.map((i) => i.name)).toEqual(["marker", "group"])
    expect(models.clinicalReason).toBeNull()
    expect(models.ctnodule?.upload?.max_upload_mb).toBe(64)
    expect(models.wholeScan).toBe(false)
    expect(models.ctReason).toBeNull()
  })

  it("reads PLCOm2012's extra inputs as the API lists them (name, kind, categories)", () => {
    const models = parseServedModels({
      ...base,
      models: {
        clinical: {
          available: true,
          run: "run-a",
          inputs: [{ name: "age", kind: "numeric", categories: [] }],
          reference_inputs: [
            { name: "bmi", kind: "numeric", categories: [] },
            { name: "race_ethnicity", kind: "categorical", categories: ["white", "other"] },
          ],
        },
      },
    })
    expect(models.clinicalReason).toBeNull()
    expect(models.clinical?.reference_inputs.map((i) => i.name)).toEqual(["bmi", "race_ethnicity"])
  })

  it("explains why a model is missing", () => {
    const models = parseServedModels({
      ...base,
      models: {
        clinical: { available: false, reason: "serving.clinical_run is null" },
        ct: { available: false, reason: "serving.ct_run is null" },
      },
    })
    expect(models.clinical).toBeNull()
    expect(models.clinicalReason).toBe("serving.clinical_run is null")
    expect(models.ctReason).toBe("serving.ct_run is null")
  })

  it("rejects a clinical model in an unexpected form with a message", () => {
    const models = parseServedModels({
      ...base,
      models: { clinical: { available: true, run: "r", inputs: [{ name: "x", kind: "image" }] } },
    })
    expect(models.clinical).toBeNull()
    expect(models.clinicalReason).toMatch(/unexpected form/)
  })
})
