import { describe, expect, it } from "vitest"

import {
  clampPan,
  clampSlice,
  jobSteps,
  LruCache,
  NODULE_SCORING_FROM,
  probabilityColor,
  sliceStepForKey,
  sliceStepForWheel,
  stepZoom,
  ZOOM_LEVELS,
} from "./ct-job"

const states = (job: Parameters<typeof jobSteps>[0]) =>
  Object.fromEntries(jobSteps(job).map((s) => [s.key, s.state]))

describe("jobSteps", () => {
  it("lists the five steps in order", () => {
    expect(jobSteps({ status: "queued", progress: 0, stage: null }).map((s) => s.label)).toEqual([
      "Uploaded",
      "Preprocessing",
      "Lung segmentation",
      "Nodule scoring",
      "Done",
    ])
  })

  it("has only the upload done while queued", () => {
    expect(states({ status: "queued", progress: 0, stage: "ctnodule" })).toEqual({
      uploaded: "complete",
      preprocessing: "pending",
      segmentation: "skipped",
      scoring: "pending",
      done: "pending",
    })
  })

  it("follows the nodule model's checkpoints and skips segmentation", () => {
    const early = states({ status: "running", progress: 0.05, stage: "ctnodule" })
    expect(early).toMatchObject({ preprocessing: "current", scoring: "pending" })
    const late = states({ status: "running", progress: NODULE_SCORING_FROM, stage: "ctnodule" })
    expect(late).toMatchObject({
      preprocessing: "complete",
      segmentation: "skipped",
      scoring: "current",
      done: "pending",
    })
    const note = jobSteps({ status: "running", progress: 0.5, stage: "ctnodule" })[2].note
    expect(note).toMatch(/does not segment/)
  })

  it("matches the API's progress mapping (0.05 + 0.9 x the worker's 0.3)", () => {
    expect(NODULE_SCORING_FROM).toBeCloseTo(0.32)
  })

  it("marks the whole-scan model's three middle steps current together", () => {
    expect(states({ status: "running", progress: 0.05, stage: "ct" })).toMatchObject({
      preprocessing: "current",
      segmentation: "current",
      scoring: "current",
    })
    expect(jobSteps({ status: "running", progress: 0.05, stage: "ct" })[1].note).toMatch(/one step/)
  })

  it("is complete when done, segmentation still skipped for nodules", () => {
    expect(states({ status: "done", progress: 1, stage: "ctnodule" })).toEqual({
      uploaded: "complete",
      preprocessing: "complete",
      segmentation: "skipped",
      scoring: "complete",
      done: "complete",
    })
    expect(Object.values(states({ status: "done", progress: 1, stage: "ct" }))).toEqual(
      Array(5).fill("complete")
    )
  })

  it("marks where a job failed", () => {
    expect(states({ status: "failed", progress: 0.05, stage: "ctnodule" })).toMatchObject({
      preprocessing: "failed",
      scoring: "pending",
      done: "pending",
    })
    expect(states({ status: "failed", progress: 0.6, stage: "ctnodule" })).toMatchObject({
      preprocessing: "complete",
      scoring: "failed",
    })
  })

  it("claims no segmentation skip for a job of unknown model", () => {
    const steps = jobSteps({ status: "running", progress: 0.1, stage: null })
    expect(steps[2].state).toBe("current")
    expect(steps.every((s) => s.note === undefined)).toBe(true)
  })
})

describe("probabilityColor", () => {
  it("mixes continuously by the probability, clamped to [0, 1]", () => {
    expect(probabilityColor(0.42)).toBe(
      "color-mix(in oklch, var(--risk-high) 42%, var(--risk-none))"
    )
    expect(probabilityColor(1.7)).toContain(" 100%")
    expect(probabilityColor(-1)).toContain(" 0%")
  })
  it("is neutral without a probability", () => {
    expect(probabilityColor(null)).toBe("var(--risk-none)")
    expect(probabilityColor(Number.NaN)).toBe("var(--risk-none)")
  })
})

describe("slice navigation", () => {
  it("clamps indices to the stack", () => {
    expect(clampSlice(-3, 10)).toBe(0)
    expect(clampSlice(12, 10)).toBe(9)
    expect(clampSlice(4.6, 10)).toBe(5)
    expect(clampSlice(3, 0)).toBe(0)
  })
  it("maps keys to slice steps", () => {
    expect(sliceStepForKey("ArrowUp", 40)).toBe(1)
    expect(sliceStepForKey("ArrowRight", 40)).toBe(1)
    expect(sliceStepForKey("ArrowDown", 40)).toBe(-1)
    expect(sliceStepForKey("ArrowLeft", 40)).toBe(-1)
    expect(sliceStepForKey("PageUp", 40)).toBe(4)
    expect(sliceStepForKey("PageDown", 5)).toBe(-1)
    expect(sliceStepForKey("a", 40)).toBeNull()
  })
  it("moves one slice per wheel notch", () => {
    expect(sliceStepForWheel(120)).toBe(1)
    expect(sliceStepForWheel(-3)).toBe(-1)
    expect(sliceStepForWheel(0)).toBe(0)
  })
})

describe("zoom and pan", () => {
  it("steps through the zoom levels and stops at the ends", () => {
    expect(stepZoom(1, 1)).toBe(1.5)
    expect(stepZoom(2, -1)).toBe(1.5)
    expect(stepZoom(ZOOM_LEVELS.at(-1)!, 1)).toBe(ZOOM_LEVELS.at(-1))
    expect(stepZoom(1, -1)).toBe(1)
    expect(stepZoom(2.5, 1)).toBe(3)
  })
  it("keeps the zoomed image over the canvas", () => {
    expect(clampPan({ x: 0.3, y: -0.3 }, 1)).toEqual({ x: 0, y: 0 })
    expect(clampPan({ x: 0.9, y: -0.9 }, 2)).toEqual({ x: 0.5, y: -0.5 })
    expect(clampPan({ x: 0.2, y: 0.1 }, 3)).toEqual({ x: 0.2, y: 0.1 })
  })
  it("does not change its input", () => {
    const pan = { x: 2, y: 2 }
    clampPan(pan, 2)
    expect(pan).toEqual({ x: 2, y: 2 })
  })
})

describe("LruCache", () => {
  it("drops the least recently used entry past its limit", () => {
    const cache = new LruCache<string, number>(2)
    cache.set("a", 1)
    cache.set("b", 2)
    expect(cache.get("a")).toBe(1) // a is now the most recent
    cache.set("c", 3)
    expect(cache.get("b")).toBeUndefined()
    expect(cache.get("a")).toBe(1)
    expect(cache.size).toBe(2)
  })
  it("peeks without refreshing and deletes", () => {
    const cache = new LruCache<string, number>(2)
    cache.set("a", 1)
    cache.set("b", 2)
    expect(cache.peek("a")).toBe(1)
    cache.set("c", 3) // a was not refreshed, so it goes
    expect(cache.peek("a")).toBeUndefined()
    expect(cache.delete("b")).toBe(true)
    expect(cache.size).toBe(1)
  })
  it("refuses a limit below 1", () => {
    expect(() => new LruCache(0)).toThrow()
  })
})
