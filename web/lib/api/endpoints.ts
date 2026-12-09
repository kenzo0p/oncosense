/** One typed function per API endpoint the dashboard uses (see `client.ts`). */
import { z } from "zod"

import { request, uploadWithProgress, type Schemas, type UploadOptions } from "./client"
import type { paths } from "./schema"

export type Health = Schemas["HealthResponse"]
export type Stats = Schemas["StatsResponse"]
export type Assessment = Schemas["AssessmentOut"]
export type AssessmentsPage = Schemas["AssessmentsPage"]
export type PatientsPage = Schemas["PatientsPage"]
export type PatientSummary = Schemas["PatientSummary"]
export type PatientDetail = Schemas["PatientDetail"]
export type ClinicalAssessmentRequest = Schemas["ClinicalAssessmentRequest"]
export type ClinicalAssessmentResponse = Schemas["ClinicalAssessmentResponse"]
export type ShapValue = Schemas["ShapValue"]
export type CTJob = Schemas["CTJobResponse"]
export type CTJobSummary = Schemas["CTJobSummary"]
export type Nodule = Schemas["NoduleOut"]
export type Slices = Schemas["SlicesResponse"]
export type ModelMetrics = Schemas["ModelMetricsResponse"]
export type StageMetrics = Schemas["StageMetrics"]
export type RiskBandCutoffs = Schemas["RiskBandCutoffs"]
export type RiskBand = NonNullable<Assessment["risk_band"]>
export type RiskBandFilter = RiskBand | "unbanded"
export type Plane = Slices["plane"]
export type JobStatus = CTJob["status"]
/** GET /api/patients: a page of patients, searched by code and sorted. */
export type PatientsParams = NonNullable<paths["/api/patients"]["get"]["parameters"]["query"]>
export type PatientSort = NonNullable<PatientsParams["sort"]>

export const PLANES: readonly Plane[] = ["axial", "coronal", "sagittal"]

// `/models` describes each served model as free-form JSON; read the parts the
// dashboard needs and check them, so a changed API fails here with a clear message.
const clinicalInput = z.object({
  name: z.string(),
  kind: z.enum(["numeric", "categorical"]),
  categories: z.array(z.string()).default([]),
})
const referenceModel = z
  .object({
    model: z.string(),
    available: z.boolean(),
    horizon_years: z.number().nullish(),
    note: z.string().nullish(),
    source: z.string().nullish(),
  })
  .nullish()
const clinicalModel = z.object({
  available: z.literal(true),
  run: z.string(),
  model_type: z.string().nullish(),
  inputs: z.array(clinicalInput),
  reference_inputs: z.array(clinicalInput).default([]),
  reference_model: referenceModel,
})
const ctNoduleModel = z.object({
  available: z.literal(true),
  run: z.string(),
  upload: z
    .object({
      formats: z.array(z.string()).default([]),
      max_upload_mb: z.number().nullish(),
      zip: z.string().nullish(),
    })
    .nullish(),
  nodules: z
    .object({
      max_nodules: z.number().nullish(),
      coordinates: z.string().nullish(),
      patient_score: z.string().nullish(),
    })
    .nullish(),
})
const unavailableModel = z.object({
  available: z.literal(false),
  reason: z.string().nullish(),
})

export type ClinicalInput = z.infer<typeof clinicalInput>
export type ClinicalModel = z.infer<typeof clinicalModel>
export type CtNoduleModel = z.infer<typeof ctNoduleModel>

export interface ServedModels {
  notice: string | null
  disclaimer: string
  /** `null` with `clinicalReason` when no clinical model is served. */
  clinical: ClinicalModel | null
  clinicalReason: string | null
  ctnodule: CtNoduleModel | null
  /** Whether the whole-scan CT model is served (an upload without nodules uses it). */
  wholeScan: boolean
  /** Why no CT model can take an upload, or `null` when one can. */
  ctReason: string | null
}

function reasonOf(value: unknown): string | null {
  const parsed = unavailableModel.safeParse(value)
  return parsed.success ? (parsed.data.reason ?? "Not served") : null
}

/** The parts of `GET /models` the dashboard uses, checked. */
export function parseServedModels(body: Schemas["ModelsResponse"]): ServedModels {
  const models = body.models ?? {}
  const clinical = models.clinical
  let clinicalParsed: ClinicalModel | null = null
  let clinicalReason: string | null = reasonOf(clinical) ?? (clinical ? null : "Not served")
  if (clinical && clinicalReason === null) {
    const parsed = clinicalModel.safeParse(clinical)
    if (parsed.success) clinicalParsed = parsed.data
    else
      clinicalReason = `The API described the clinical model in an unexpected form: ${parsed.error.issues[0]?.message ?? "invalid"}`
  }
  const nodule = ctNoduleModel.safeParse(models.ctnodule)
  const wholeScan = (models.ct as { available?: unknown } | undefined)?.available === true
  const ctReason =
    nodule.success || wholeScan
      ? null
      : (reasonOf(models.ctnodule) ?? reasonOf(models.ct) ?? "No CT model is served")
  return {
    notice: body.notice ?? null,
    disclaimer: body.disclaimer,
    clinical: clinicalParsed,
    clinicalReason,
    ctnodule: nodule.success ? nodule.data : null,
    wholeScan,
    ctReason,
  }
}

export const api = {
  health: (signal?: AbortSignal) => request<Health>("/health", { signal }),

  models: async (signal?: AbortSignal) =>
    parseServedModels(await request<Schemas["ModelsResponse"]>("/models", { signal })),

  stats: (weeks = 12, signal?: AbortSignal) =>
    request<Stats>("/api/stats", { query: { weeks }, signal }),

  assessments: (
    q: { limit?: number; offset?: number; risk_band?: RiskBandFilter; patient_id?: number } = {},
    signal?: AbortSignal
  ) => request<AssessmentsPage>("/api/assessments", { query: q, signal }),

  patients: (q: PatientsParams = {}, signal?: AbortSignal) =>
    request<PatientsPage>("/api/patients", { query: q, signal }),

  patient: (id: number, signal?: AbortSignal) =>
    request<PatientDetail>("/api/patients/{patient_id}", { params: { patient_id: id }, signal }),

  /** One assessment as `predictClinical` answered it (risks, notes, SHAP values). */
  assessment: (id: number, signal?: AbortSignal) =>
    request<ClinicalAssessmentResponse>("/api/assessments/{assessment_id}", {
      params: { assessment_id: id },
      signal,
    }),

  predictClinical: (body: ClinicalAssessmentRequest) =>
    request<ClinicalAssessmentResponse>("/api/predict/clinical", { method: "POST", json: body }),

  /** Upload a scan; `onProgress` follows the bytes sent (see `uploadWithProgress`). */
  uploadCT: (form: FormData, options: Omit<UploadOptions, "params"> = {}) =>
    uploadWithProgress<CTJob>("/api/ct/upload", form, options),

  ctJob: (jobId: string, signal?: AbortSignal) =>
    request<CTJob>("/api/ct/jobs/{job_id}", { params: { job_id: jobId }, signal }),

  ctSlices: (
    jobId: string,
    q: { nodule: number; plane?: Plane; scale?: number },
    signal?: AbortSignal
  ) =>
    request<Slices>("/api/ct/jobs/{job_id}/slices", {
      params: { job_id: jobId },
      query: q,
      signal,
    }),

  modelMetrics: (signal?: AbortSignal) => request<ModelMetrics>("/api/model/metrics", { signal }),
}
