import { describe, expect, it } from "vitest"

import { bandOf, DISAGREEMENT_RATIO, riskRatio } from "./risk"

// Arbitrary test cut-offs (no medical meaning).
const CUTOFFS = { low_below: 0.1, high_from: 0.3 }

describe("bandOf", () => {
  it.each([
    [0, "low"],
    [0.0999, "low"],
    [0.1, "intermediate"],
    [0.2999, "intermediate"],
    [0.3, "high"],
    [1, "high"],
  ] as const)("puts %s in the %s band, as the API does", (risk, band) => {
    expect(bandOf(risk, CUTOFFS)).toBe(band)
  })

  it("has no intermediate band when both cut-offs are equal", () => {
    const one = { low_below: 0.2, high_from: 0.2 }
    expect([bandOf(0.19, one), bandOf(0.2, one)]).toEqual(["low", "high"])
  })

  it("is unbanded without cut-offs or a number", () => {
    expect(bandOf(0.5, null)).toBe("unbanded")
    expect(bandOf(null, CUTOFFS)).toBe("unbanded")
    expect(bandOf(Number.NaN, CUTOFFS)).toBe("unbanded")
  })
})

describe("riskRatio", () => {
  it("is the larger over the smaller, either way round", () => {
    expect(riskRatio(0.02, 0.05)).toBeCloseTo(2.5)
    expect(riskRatio(0.05, 0.02)).toBeCloseTo(2.5)
    expect(riskRatio(0.03, 0.03)).toBe(1)
  })

  it("handles zeros and missing values", () => {
    expect(riskRatio(0, 0.1)).toBe(Infinity)
    expect(riskRatio(0, 0)).toBe(1)
    expect(riskRatio(0.1, null)).toBeNull()
    expect(riskRatio(undefined, 0.1)).toBeNull()
    expect(riskRatio(Number.NaN, 0.1)).toBeNull()
  })

  it("flags a disagreement above the ratio, not at it", () => {
    expect(DISAGREEMENT_RATIO).toBe(2)
    expect(riskRatio(0.05, 0.1)! > DISAGREEMENT_RATIO).toBe(false)
    expect(riskRatio(0.049, 0.1)! > DISAGREEMENT_RATIO).toBe(true)
  })
})
