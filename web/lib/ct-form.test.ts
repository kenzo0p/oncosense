import { describe, expect, it } from "vitest"

import {
  acceptAttribute,
  buildCtSchema,
  checkScanFiles,
  ctUploadForm,
  EMPTY_NODULE,
  mergeScanFiles,
  nodulesJson,
  scanSuffix,
  singleFileFormats,
} from "./ct-form"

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

// Made-up files: names and sizes only, no scan data.
const file = (name: string, bytes = 1024) => new File([new Uint8Array(bytes)], name)
const FORMATS = [".nii.gz", ".nii", ".nrrd", ".mha", ".zip", ".mhd + .raw"]
const opts = { formats: FORMATS, maxMb: null }

describe("scanSuffix and singleFileFormats", () => {
  it("lower-cases and keeps .nii.gz whole", () => {
    expect(scanSuffix("Scan.MHD")).toBe(".mhd")
    expect(scanSuffix("a.b.nii.gz")).toBe(".nii.gz")
    expect(scanSuffix("README")).toBe("")
    expect(scanSuffix(".hidden")).toBe("")
  })
  it("leaves out the .mhd + .raw pair", () => {
    expect(singleFileFormats(FORMATS)).toEqual([".nii.gz", ".nii", ".nrrd", ".mha", ".zip"])
  })
})

describe("checkScanFiles", () => {
  it("takes a .mhd + .raw pair under any names, in any order", () => {
    expect(checkScanFiles([file("x.raw"), file("y.MHD")], opts)).toMatchObject({
      ok: true,
      kind: "metaimage",
    })
    expect(checkScanFiles([file("a.mhd"), file("a.zraw")], opts).ok).toBe(true)
  })
  it("takes one zip or one single-file format", () => {
    expect(checkScanFiles([file("series.zip")], opts)).toMatchObject({ ok: true, kind: "zip" })
    expect(checkScanFiles([file("ct.nii.gz")], opts)).toMatchObject({ ok: true, kind: "single" })
  })
  it("asks for the missing half of a pair", () => {
    expect(checkScanFiles([file("a.mhd")], opts)).toMatchObject({
      ok: false,
      message: expect.stringMatching(/\.raw/),
    })
    expect(checkScanFiles([file("a.raw")], opts)).toMatchObject({
      ok: false,
      message: expect.stringMatching(/\.mhd header/),
    })
  })
  it("refuses other files, pairs and counts", () => {
    expect(checkScanFiles([], opts).ok).toBe(false)
    expect(checkScanFiles([file("notes.txt")], opts)).toMatchObject({
      ok: false,
      message: expect.stringMatching(/\.txt/),
    })
    expect(checkScanFiles([file("a.mhd"), file("b.mhd")], opts).ok).toBe(false)
    expect(checkScanFiles([file("a.zip"), file("b.raw")], opts).ok).toBe(false)
    expect(checkScanFiles([file("a.mhd"), file("a.raw"), file("b.zip")], opts)).toMatchObject({
      ok: false,
      message: expect.stringMatching(/One scan at a time/),
    })
  })
  it("refuses a format the API does not list", () => {
    expect(
      checkScanFiles([file("ct.nrrd")], { formats: [".zip", ".mhd + .raw"], maxMb: null }).ok
    ).toBe(false)
  })
  it("checks the size limit over all files", () => {
    const mb = 1024 * 1024
    const pair = [file("a.mhd", 1024), file("a.raw", 2 * mb)]
    expect(checkScanFiles(pair, { formats: FORMATS, maxMb: 2 })).toMatchObject({
      ok: false,
      message: expect.stringMatching(/at most 2 MB/),
    })
    expect(checkScanFiles(pair, { formats: FORMATS, maxMb: 3 }).ok).toBe(true)
  })
})

describe("mergeScanFiles", () => {
  it("adds the second half of a pair dropped separately", () => {
    const merged = mergeScanFiles([file("a.mhd")], [file("a.raw")], opts)
    expect(merged.map((f) => f.name)).toEqual(["a.mhd", "a.raw"])
  })
  it("replaces the selection with a whole new scan", () => {
    const merged = mergeScanFiles([file("a.mhd"), file("a.raw")], [file("b.zip")], opts)
    expect(merged.map((f) => f.name)).toEqual(["b.zip"])
  })
  it("does not add the same file twice, nor change its inputs", () => {
    const current = [file("a.mhd")]
    const merged = mergeScanFiles(current, [file("a.mhd")], opts)
    expect(merged).toHaveLength(1)
    expect(current).toHaveLength(1)
    expect(merged).not.toBe(current)
  })
})
