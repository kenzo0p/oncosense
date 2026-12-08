/** TanStack Query keys and options for every API read, in one place. */
import { queryOptions } from "@tanstack/react-query"

import { api, type CTJob, type Plane, type RiskBandFilter } from "./endpoints"

export const keys = {
  health: ["health"] as const,
  models: ["models"] as const,
  stats: (weeks: number) => ["stats", weeks] as const,
  assessments: (q: object) => ["assessments", q] as const,
  patients: (q: object) => ["patients", q] as const,
  patient: (id: number) => ["patient", id] as const,
  assessment: (id: number) => ["assessment", id] as const,
  ctJob: (id: string) => ["ct-job", id] as const,
  ctSlices: (id: string, nodule: number, plane: Plane) => ["ct-slices", id, nodule, plane] as const,
  modelMetrics: ["model-metrics"] as const,
}

/** Everything that changes when an assessment or CT job is added. */
export const recordKeys = [["stats"], ["assessments"], ["patients"], ["patient"]] as const

const MINUTE = 60_000
/** CT jobs are polled every 2 s while queued or running. */
export const POLL_MS = 2_000

export const healthQuery = () =>
  queryOptions({
    queryKey: keys.health,
    queryFn: ({ signal }) => api.health(signal),
    staleTime: MINUTE,
  })

export const modelsQuery = () =>
  queryOptions({
    queryKey: keys.models,
    queryFn: ({ signal }) => api.models(signal),
    staleTime: 5 * MINUTE,
  })

export const statsQuery = (weeks = 12) =>
  queryOptions({ queryKey: keys.stats(weeks), queryFn: ({ signal }) => api.stats(weeks, signal) })

export const assessmentsQuery = (
  q: { limit?: number; offset?: number; risk_band?: RiskBandFilter; patient_id?: number } = {}
) =>
  queryOptions({
    queryKey: keys.assessments(q),
    queryFn: ({ signal }) => api.assessments(q, signal),
  })

export const patientsQuery = (q: { limit?: number; offset?: number } = {}) =>
  queryOptions({
    queryKey: keys.patients(q),
    queryFn: ({ signal }) => api.patients(q, signal),
    placeholderData: (previous) => previous, // keep the page while the next loads
  })

export const patientQuery = (id: number) =>
  queryOptions({ queryKey: keys.patient(id), queryFn: ({ signal }) => api.patient(id, signal) })

/** One saved assessment; it never changes, so it is never refetched. */
export const assessmentQuery = (id: number) =>
  queryOptions({
    queryKey: keys.assessment(id),
    queryFn: ({ signal }) => api.assessment(id, signal),
    staleTime: Infinity,
  })

export function isJobFinished(job: Pick<CTJob, "status"> | undefined): boolean {
  return job?.status === "done" || job?.status === "failed"
}

/** How often to poll a CT job: while it is queued or running, and not after an error. */
export function jobPollInterval(state: {
  status: string
  data?: Pick<CTJob, "status">
}): number | false {
  return state.status === "error" || isJobFinished(state.data) ? false : POLL_MS
}

/** A CT job, polled while it is queued or running. */
export const ctJobQuery = (jobId: string) =>
  queryOptions({
    queryKey: keys.ctJob(jobId),
    queryFn: ({ signal }) => api.ctJob(jobId, signal),
    refetchInterval: (query) => jobPollInterval(query.state),
  })

export const ctSlicesQuery = (jobId: string, nodule: number, plane: Plane) =>
  queryOptions({
    queryKey: keys.ctSlices(jobId, nodule, plane),
    queryFn: ({ signal }) => api.ctSlices(jobId, { nodule, plane }, signal),
    staleTime: Infinity, // a finished job's slices never change
    gcTime: 30 * MINUTE, // kept while the page is open, so switching back is instant
  })

export const modelMetricsQuery = () =>
  queryOptions({
    queryKey: keys.modelMetrics,
    queryFn: ({ signal }) => api.modelMetrics(signal),
    staleTime: 5 * MINUTE,
  })
