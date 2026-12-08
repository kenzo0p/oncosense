/**
 * The CT upload form: nodule rows (world coordinates in mm, as in the LUNA16 / LUNA25
 * annotations) and their conversion to the API's `nodules` JSON field.
 */
import { z } from "zod"

import { CODE_RULE, PATIENT_CODE } from "@/lib/assessment-form"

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
