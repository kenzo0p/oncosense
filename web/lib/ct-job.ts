/**
 * CT job display logic: the progress steps, the nodule probability colour, slice
 * navigation and a small cache. Pure functions, tested in `ct-job.test.ts`.
 */
import type { CTJob } from "@/lib/api/endpoints"

// ------------------------------------------------------------------ progress steps

export const JOB_STEPS = [
  { key: "uploaded", label: "Uploaded" },
  { key: "preprocessing", label: "Preprocessing" },
  { key: "segmentation", label: "Lung segmentation" },
  { key: "scoring", label: "Nodule scoring" },
  { key: "done", label: "Done" },
] as const

export type StepKey = (typeof JOB_STEPS)[number]["key"]
export type StepState = "complete" | "current" | "pending" | "skipped" | "failed"

export interface JobStep {
  key: StepKey
  label: string
  state: StepState
  note?: string
}

/**
 * Overall progress from which the nodule model is scoring. The API maps the worker's
 * fraction f to `STARTED_PROGRESS + MODEL_SHARE * f` = `0.05 + 0.9 f` (`api/ct_jobs.py`),
 * and the worker reports f = 0.3 once it has read the scan and cut the nodule patches
 * (`analyse_nodules` in `lungrisk/serving/ct_worker.py`). Keep the three in step.
 */
export const NODULE_SCORING_FROM = 0.05 + 0.9 * 0.3

const NO_SEGMENTATION =
  "The nodule model scores patches at the given centres; it does not segment the lungs"
const ONE_STEP =
  "The whole-scan model runs preprocessing, lung segmentation and scoring as one step"

/**
 * The five steps of a job as the API reports it (`status`, `progress`, `stage`).
 *
 * Only what the API reports is shown: the nodule model (`ctnodule`) has no lung
 * segmentation, so that step is "skipped"; the whole-scan model (`ct`) reports no
 * progress inside its one step, so its three middle steps are current together.
 */
export function jobSteps(job: Pick<CTJob, "status" | "progress" | "stage">): JobStep[] {
  const nodule = job.stage === "ctnodule"
  const middle: StepKey[] = ["preprocessing", "segmentation", "scoring"]
  const state: Record<StepKey, StepState> = {
    uploaded: "complete",
    preprocessing: "pending",
    segmentation: nodule ? "skipped" : "pending",
    scoring: "pending",
    done: "pending",
  }
  if (job.status === "done") {
    for (const key of middle) if (state[key] !== "skipped") state[key] = "complete"
    state.done = "complete"
  } else if (job.status === "running" || job.status === "failed") {
    let active: StepKey[]
    if (nodule) {
      if (job.progress >= NODULE_SCORING_FROM) {
        state.preprocessing = "complete"
        active = ["scoring"]
      } else {
        active = ["preprocessing"]
      }
    } else {
      active = middle
    }
    for (const key of active) state[key] = job.status === "failed" ? "failed" : "current"
  }
  return JOB_STEPS.map(({ key, label }) => {
    const step: JobStep = { key, label, state: state[key] }
    if (key === "segmentation" && nodule) step.note = NO_SEGMENTATION
    else if (middle.includes(key) && job.stage === "ct") step.note = ONE_STEP
    return step
  })
}

// ------------------------------------------------------------------ nodule colour

/**
 * The badge colour of a malignancy probability: a continuous mix from grey (0) to red
 * (1). There are no categories, because no cited nodule cut-offs are configured
 * (CLAUDE.md), and the percentage is always printed next to it.
 */
export function probabilityColor(p: number | null | undefined): string {
  if (p === null || p === undefined || !Number.isFinite(p)) return "var(--risk-none)"
  const pct = Math.round(Math.min(Math.max(p, 0), 1) * 100)
  return `color-mix(in oklch, var(--risk-high) ${pct}%, var(--risk-none))`
}

// ------------------------------------------------------------------ slice viewer

export function clampSlice(index: number, count: number): number {
  if (count <= 0) return 0
  return Math.min(Math.max(Math.round(index), 0), count - 1)
}

/** The slice change for a key, or `null` for a key the viewer leaves alone. */
export function sliceStepForKey(key: string, count: number): number | null {
  switch (key) {
    case "ArrowUp":
    case "ArrowRight":
      return 1
    case "ArrowDown":
    case "ArrowLeft":
      return -1
    case "PageUp":
      return Math.max(1, Math.round(count / 10))
    case "PageDown":
      return -Math.max(1, Math.round(count / 10))
    default:
      return null
  }
}

/** One slice per wheel notch, whatever the device's delta: scrolling down goes forward. */
export function sliceStepForWheel(deltaY: number): number {
  return deltaY > 0 ? 1 : deltaY < 0 ? -1 : 0
}

export const ZOOM_LEVELS = [1, 1.5, 2, 3, 4] as const

/** The next zoom level up (`+1`) or down (`-1`) from `zoom`, within `ZOOM_LEVELS`. */
export function stepZoom(zoom: number, direction: 1 | -1): number {
  if (direction > 0) return ZOOM_LEVELS.find((z) => z > zoom + 1e-9) ?? ZOOM_LEVELS.at(-1)!
  return [...ZOOM_LEVELS].reverse().find((z) => z < zoom - 1e-9) ?? ZOOM_LEVELS[0]
}

/**
 * Keep a pan offset so the zoomed image still covers the canvas. The offset is a
 * fraction of the canvas size (so it survives resizing): at zoom `z` it can move
 * `(z - 1) / 2` either way.
 */
export function clampPan(pan: { x: number; y: number }, zoom: number): { x: number; y: number } {
  const max = Math.max(0, (zoom - 1) / 2)
  const clamp = (v: number) => {
    const c = Math.abs(v) < 1e-12 ? 0 : Math.min(Math.max(v, -max), max)
    return c === 0 ? 0 : c // never -0
  }
  return { x: clamp(pan.x), y: clamp(pan.y) }
}

// ------------------------------------------------------------------ cache

/** A least-recently-used map that holds at most `limit` entries. */
export class LruCache<K, V> {
  private readonly map = new Map<K, V>()

  constructor(readonly limit: number) {
    if (!(limit >= 1)) throw new Error("limit must be at least 1")
  }

  get size(): number {
    return this.map.size
  }

  get(key: K): V | undefined {
    const value = this.map.get(key)
    if (value !== undefined) {
      this.map.delete(key)
      this.map.set(key, value)
    }
    return value
  }

  /** The value without making it the most recently used. */
  peek(key: K): V | undefined {
    return this.map.get(key)
  }

  delete(key: K): boolean {
    return this.map.delete(key)
  }

  set(key: K, value: V): void {
    this.map.delete(key)
    this.map.set(key, value)
    while (this.map.size > this.limit) {
      const oldest = this.map.keys().next().value as K
      this.map.delete(oldest)
    }
  }
}
