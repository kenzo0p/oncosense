/**
 * The CT upload form: nodule rows (world coordinates in mm, as in the LUNA16 / LUNA25
 * annotations) and their conversion to the API's `nodules` JSON field.
 */
import { z } from "zod"

import { CODE_RULE, PATIENT_CODE } from "@/lib/intake"

export interface NoduleRow {
  x: string
  y: string
  z: string
  diameter: string
}

export interface CtFormValues {
  patientCode: string
  nodules: NoduleRow[]
}

export const EMPTY_NODULE: NoduleRow = { x: "", y: "", z: "", diameter: "" }

const coordinate = z
  .string()
  .refine((v) => v.trim() !== "" && Number.isFinite(Number(v)), "Enter a number (mm)")
const diameter = z
  .string()
  .refine(
    (v) => v.trim() === "" || (Number.isFinite(Number(v)) && Number(v) > 0),
    "A positive number (mm), or blank"
  )

export function buildCtSchema({
  maxNodules,
  nodulesRequired,
}: {
  maxNodules: number
  nodulesRequired: boolean
}) {
  return z.object({
    patientCode: z
      .string()
      .trim()
      .min(1, "Enter the patient's code")
      .regex(PATIENT_CODE, CODE_RULE),
    nodules: z
      .array(z.object({ x: coordinate, y: coordinate, z: coordinate, diameter }))
      .max(maxNodules, `At most ${maxNodules} nodules per scan`)
      .refine(
        (rows) => !nodulesRequired || rows.length > 0,
        "Add at least one nodule: no whole-scan model is served"
      ),
  })
}

/** The `nodules` form field: JSON `[{x, y, z, diameter_mm?}]`, or `null` for none. */
export function nodulesJson(rows: readonly NoduleRow[]): string | null {
  if (rows.length === 0) return null
  return JSON.stringify(
    rows.map((r) => {
      const point: { x: number; y: number; z: number; diameter_mm?: number } = {
        x: Number(r.x),
        y: Number(r.y),
        z: Number(r.z),
      }
      if (r.diameter.trim() !== "") point.diameter_mm = Number(r.diameter)
      return point
    })
  )
}

/** The multipart body of `POST /api/ct/upload`. */
export function ctUploadForm(values: CtFormValues, files: readonly File[]): FormData {
  const form = new FormData()
  for (const file of files) form.append("files", file)
  form.append("patient_code", values.patientCode.trim())
  const nodules = nodulesJson(values.nodules)
  if (nodules !== null) form.append("nodules", nodules)
  return form
}

/** File input `accept` value for the API's scan formats (".mhd + .raw" → both). */
export function acceptAttribute(formats: readonly string[]): string {
  return formats
    .flatMap((f) => f.split("+"))
    .map((f) => f.trim())
    .filter((f) => f.startsWith("."))
    .join(",")
}

export function totalMegabytes(files: readonly File[]): number {
  return files.reduce((sum, f) => sum + f.size, 0) / (1024 * 1024)
}

// ------------------------------------------------------------------ scan files

/** The lower-case suffix of a file name, with `.nii.gz` kept whole: `"A.MHD"` → `".mhd"`. */
export function scanSuffix(name: string): string {
  const lower = name.toLowerCase()
  if (lower.endsWith(".nii.gz")) return ".nii.gz"
  const dot = lower.lastIndexOf(".")
  return dot > 0 ? lower.slice(dot) : ""
}

const HEADER = ".mhd"
const DATA = new Set([".raw", ".zraw"])

/** The one-file formats among the API's (`".mhd + .raw"` is a pair, not one file). */
export function singleFileFormats(formats: readonly string[]): string[] {
  return formats.filter((f) => !f.includes("+")).map((f) => f.trim().toLowerCase())
}

export type ScanCheck =
  | { ok: true; kind: "metaimage" | "zip" | "single"; megabytes: number }
  | { ok: false; message: string }

/**
 * Whether `files` are one scan the API takes (`lungrisk.serving.ct_service.save_uploads`):
 * a `.mhd` header with its `.raw` / `.zraw` data (any names), or one file of a format
 * the API lists (a `.zip` holds one DICOM series), within `maxMb` in all.
 */
export function checkScanFiles(
  files: readonly File[],
  { formats, maxMb }: { formats: readonly string[]; maxMb: number | null }
): ScanCheck {
  if (files.length === 0) return { ok: false, message: "Drop or choose the scan file(s)" }
  const suffixes = files.map((f) => scanSuffix(f.name))
  let kind: "metaimage" | "zip" | "single"
  if (files.length === 1) {
    const [suffix] = suffixes
    if (suffix === HEADER)
      return { ok: false, message: "Add the .raw file that goes with the .mhd" }
    if (DATA.has(suffix)) return { ok: false, message: "Add the .mhd header of this .raw file" }
    if (!singleFileFormats(formats).includes(suffix)) {
      return {
        ok: false,
        message: `${suffix || "A file without an extension"} is not a scan format the API takes`,
      }
    }
    kind = suffix === ".zip" ? "zip" : "single"
  } else if (files.length === 2) {
    const headers = suffixes.filter((s) => s === HEADER).length
    const data = suffixes.filter((s) => DATA.has(s)).length
    if (headers !== 1 || data !== 1) {
      return { ok: false, message: "Two files must be a .mhd header and its .raw data" }
    }
    kind = "metaimage"
  } else {
    return {
      ok: false,
      message: "One scan at a time: a .mhd + .raw pair, or one file (a .zip of one DICOM series)",
    }
  }
  const megabytes = totalMegabytes(files)
  if (maxMb !== null && megabytes > maxMb) {
    return {
      ok: false,
      message: `The files add up to ${megabytes.toFixed(0)} MB; the API takes at most ${maxMb} MB`,
    }
  }
  return { ok: true, kind, megabytes }
}

/**
 * The selection after dropping `added` on `current`: `added` alone when it is a whole
 * scan (or the selection was empty), otherwise both (so a `.mhd` and its `.raw` can be
 * dropped one after the other); a file of the same name and size is not added twice.
 */
export function mergeScanFiles(
  current: readonly File[],
  added: readonly File[],
  options: { formats: readonly string[]; maxMb: number | null }
): File[] {
  if (current.length === 0 || checkScanFiles(added, { ...options, maxMb: null }).ok) {
    return [...added]
  }
  const seen = new Set(current.map((f) => `${f.name}\u0000${f.size}`))
  return [...current, ...added.filter((f) => !seen.has(`${f.name}\u0000${f.size}`))]
}
