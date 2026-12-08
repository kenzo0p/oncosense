import { describe, expect, it } from "vitest"

import { acceptAttribute, buildCtSchema, ctUploadForm, EMPTY_NODULE, nodulesJson } from "./ct-form"

describe("nodulesJson", () => {
  it("is null without nodules", () => {
    expect(nodulesJson([])).toBeNull()
  })
  it("converts rows and leaves out a blank diameter", () => {
    const rows = [
      { x: "-70", y: "-20.5", z: "30", diameter: "12" },
      { x: "1", y: "2", z: "3", diameter: " " },
    ]
    expect(JSON.parse(nodulesJson(rows) ?? "null")).toEqual([
      { x: -70, y: -20.5, z: 30, diameter_mm: 12 },
      { x: 1, y: 2, z: 3 },
    ])
  })
})

describe("buildCtSchema", () => {
  const row = { x: "1", y: "2", z: "3", diameter: "" }
  it("needs a nodule only without a whole-scan model", () => {
    expect(
      buildCtSchema({ maxNodules: 3, nodulesRequired: true }).safeParse({
        patientCode: "P-1",
        nodules: [],
      }).success
    ).toBe(false)
    expect(
      buildCtSchema({ maxNodules: 3, nodulesRequired: false }).safeParse({
        patientCode: "P-1",
        nodules: [],
      }).success
    ).toBe(true)
  })
  it("checks coordinates, diameter and the nodule count", () => {
    const schema = buildCtSchema({ maxNodules: 2, nodulesRequired: false })
    expect(schema.safeParse({ patientCode: "P-1", nodules: [{ ...EMPTY_NODULE }] }).success).toBe(
      false
    )
    expect(
      schema.safeParse({ patientCode: "P-1", nodules: [{ ...row, diameter: "-1" }] }).success
    ).toBe(false)
    expect(schema.safeParse({ patientCode: "P-1", nodules: [row, row, row] }).success).toBe(false)
    expect(schema.safeParse({ patientCode: "P-1", nodules: [row, row] }).success).toBe(true)
  })
})

describe("ctUploadForm", () => {
  it("holds every file, the trimmed code and the nodules", () => {
    const files = [new File(["a"], "scan.mhd"), new File(["b"], "scan.raw")]
    const rows = [{ x: "1", y: "2", z: "3", diameter: "" }]
    const form = ctUploadForm({ patientCode: " P-1 ", nodules: rows }, files)
    expect(form.getAll("files")).toHaveLength(2)
    expect(form.get("patient_code")).toBe("P-1")
    expect(JSON.parse(String(form.get("nodules")))).toEqual([{ x: 1, y: 2, z: 3 }])
  })
  it("sends no nodules field without nodules", () => {
    const form = ctUploadForm({ patientCode: "P-1", nodules: [] }, [new File(["a"], "scan.nii.gz")])
    expect(form.has("nodules")).toBe(false)
  })
})

describe("acceptAttribute", () => {
  it("lists every extension, splitting pairs", () => {
    expect(acceptAttribute([".nii.gz", ".zip", ".mhd + .raw"])).toBe(".nii.gz,.zip,.mhd,.raw")
  })
})
