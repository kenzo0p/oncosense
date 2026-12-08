import { describe, expect, it } from "vitest"

import { formatMetric, formatPercent, formatSigned, humanize } from "./format"

describe("formatPercent", () => {
  it("formats a probability with one decimal", () => {
    expect(formatPercent(0.1234)).toBe("12.3%")
    expect(formatPercent(0)).toBe("0.0%")
    expect(formatPercent(1)).toBe("100.0%")
  })
  it("never rounds a tiny or near-certain probability to 0% or 100%", () => {
    expect(formatPercent(0.000004)).toBe("<0.1%")
    expect(formatPercent(0.99996)).toBe(">99.9%")
  })
  it("shows a dash for missing values", () => {
    expect(formatPercent(null)).toBe("—")
    expect(formatPercent(undefined)).toBe("—")
    expect(formatPercent(Number.NaN)).toBe("—")
  })
})

describe("formatSigned and formatMetric", () => {
  it("always shows the sign, with a true minus", () => {
    expect(formatSigned(0.421)).toBe("+0.42")
    expect(formatSigned(-0.1)).toBe("−0.10")
    expect(formatSigned(0.001)).toBe("0.00")
  })
  it("formats metrics to three decimals", () => {
    expect(formatMetric(0.83657)).toBe("0.837")
    expect(formatMetric(null)).toBe("—")
  })
})

describe("humanize", () => {
  it("turns names into words", () => {
    expect(humanize("pack_years")).toBe("Pack years")
    expect(humanize("")).toBe("")
  })
})
