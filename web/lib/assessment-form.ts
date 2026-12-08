/**
 * The New assessment form: its validation schema, built from the clinical model's
 * inputs as `GET /models` lists them, and its conversion to the API request.
 *
 * Every field is kept as text while editing; an empty field means "unknown" and is
 * sent as `null` (the served model handles missing values as it was trained to).
 */
import { z } from "zod"

import type { ClinicalAssessmentRequest, ClinicalInput } from "@/lib/api/endpoints"

/** As the API's `PATIENT_CODE` (api/schemas.py): a pseudonymous code, never a name. */
export const PATIENT_CODE = /^[A-Za-z0-9][A-Za-z0-9_-]{0,31}$/
export const CODE_RULE =
  "Use a pseudonymous code: 1 to 32 letters, digits, - or _ (no spaces, never a name)"
const JOB_ID = /^[0-9a-f]{32}$/
/** Select value standing for "unknown" (Radix selects cannot hold an empty value). */
export const UNKNOWN = "__unknown__"
/** Select value for "no CT result". */
export const NO_CT = "__none__"

/** Patient fields the API also reads from the clinical inputs when they are there. */
export const PATIENT_FIELDS_IN_FEATURES = ["age", "sex"] as const

export interface AssessmentFormValues {
  patientCode: string
  age: string
  sex: string
  ctJobId: string
  features: Record<string, string>
}

function isNumberText(text: string): boolean {
  const trimmed = text.trim()
  return trimmed !== "" && Number.isFinite(Number(trimmed))
}

export function buildAssessmentSchema(inputs: readonly ClinicalInput[]) {
  const features: Record<string, z.ZodType<string>> = {}
  for (const input of inputs) {
    if (input.kind === "numeric") {
      features[input.name] = z
        .string()
        .refine(
          (v) => v.trim() === "" || isNumberText(v),
          "Enter a number, or leave it blank if unknown"
        )
    } else {
      const allowed = new Set([UNKNOWN, ...input.categories])
      features[input.name] = z
        .string()
        .refine((v) => allowed.has(v), "Choose one of the listed values")
    }
  }
  return z.object({
    patientCode: z
      .string()
      .trim()
      .min(1, "Enter the patient's code")
      .regex(PATIENT_CODE, CODE_RULE),
    age: z.string().refine((v) => {
      if (v.trim() === "") return true
      const n = Number(v)
      return Number.isInteger(n) && n >= 0 && n <= 130
    }, "Age is a whole number of years from 0 to 130, or blank"),
    sex: z.enum([UNKNOWN, "female", "male"]),
    ctJobId: z.string().refine((v) => v === NO_CT || JOB_ID.test(v), "Choose a finished CT job"),
    features: z.object(features),
  })
}

export function defaultValues(
  inputs: readonly ClinicalInput[],
  prefill: { patientCode?: string | null; ctJobId?: string | null } = {}
): AssessmentFormValues {
  return {
    patientCode: prefill.patientCode ?? "",
    age: "",
    sex: UNKNOWN,
    ctJobId: prefill.ctJobId && JOB_ID.test(prefill.ctJobId) ? prefill.ctJobId : NO_CT,
    features: Object.fromEntries(
      inputs.map((input) => [input.name, input.kind === "numeric" ? "" : UNKNOWN])
    ),
  }
}

/** The API request for valid form values (unknowns as `null`). */
export function toAssessmentRequest(
  values: AssessmentFormValues,
  inputs: readonly ClinicalInput[]
): ClinicalAssessmentRequest {
  const features: Record<string, number | string | null> = {}
  for (const input of inputs) {
    const raw = (values.features[input.name] ?? "").trim()
    if (input.kind === "numeric") features[input.name] = raw === "" ? null : Number(raw)
    else features[input.name] = raw === "" || raw === UNKNOWN ? null : raw
  }
  const age = values.age.trim()
  return {
    patient: {
      code: values.patientCode.trim(),
      age: age === "" ? null : Number(age),
      sex: values.sex === "female" || values.sex === "male" ? values.sex : null,
    },
    features,
    ct_job_id: values.ctJobId === NO_CT ? null : values.ctJobId,
  }
}

/** Whether the form should ask for age / sex itself (not already a model input). */
export function asksPatientField(
  inputs: readonly ClinicalInput[],
  field: (typeof PATIENT_FIELDS_IN_FEATURES)[number]
): boolean {
  return !inputs.some((input) => input.name === field)
}
