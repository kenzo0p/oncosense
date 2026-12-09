import { describe, expect, it } from "vitest"

import { jobPollInterval, POLL_MS } from "./queries"

describe("jobPollInterval", () => {
  it("polls while a job is queued or running, or not loaded yet", () => {
    expect(jobPollInterval({ status: "pending" })).toBeGreaterThan(0)
    expect(jobPollInterval({ status: "success", data: { status: "queued" } })).toBeGreaterThan(0)
    expect(jobPollInterval({ status: "success", data: { status: "running" } })).toBeGreaterThan(0)
  })
  it("stops when the job is finished or the request failed", () => {
    expect(jobPollInterval({ status: "success", data: { status: "done" } })).toBe(false)
    expect(jobPollInterval({ status: "success", data: { status: "failed" } })).toBe(false)
    expect(jobPollInterval({ status: "error" })).toBe(false)
  })
})

describe("POLL_MS", () => {
  it("polls CT jobs every 2 seconds", () => {
    expect(POLL_MS).toBe(2000)
    expect(jobPollInterval({ status: "success", data: { status: "running" } })).toBe(2000)
  })
})
