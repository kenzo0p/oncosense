import { render, screen } from "@testing-library/react"
import { describe, expect, it } from "vitest"

import { RiskGauge } from "./risk-gauge"

// Arbitrary test cut-offs, standing for whatever the API serves (no medical meaning).
const CUTOFFS = { low_below: 0.25, high_from: 0.75, source: "TEST ONLY" }

function gauge(container: HTMLElement) {
  const meter = screen.getByRole("meter")
  const value = container.querySelector('[data-part="value"]') as SVGPathElement
  return { meter, value }
}

describe("RiskGauge colour thresholds", () => {
  it.each([
    [0, "low", "Low"],
    [0.2499, "low", "Low"],
    [0.25, "intermediate", "Intermediate"], // low_below itself is no longer low
    [0.5, "intermediate", "Intermediate"],
    [0.7499, "intermediate", "Intermediate"],
    [0.75, "high", "High"], // high from high_from on
    [1, "high", "High"],
  ] as const)("a risk of %s is in the %s band", (risk, band, label) => {
    const { container } = render(<RiskGauge risk={risk} cutoffs={CUTOFFS} />)
    const { meter, value } = gauge(container)
    expect(meter).toHaveAttribute("data-band", band)
    expect(value).toHaveAttribute("stroke", `var(--risk-${band})`)
    // Named with its label and the number too: colour is never the only signal.
    expect(screen.getByText(`${label} band`)).toBeInTheDocument()
    expect(meter).toHaveAttribute("aria-valuetext", expect.stringContaining(`${label} band`))
  })

  it("follows the cut-offs it is given, not fixed ones", () => {
    const other = { low_below: 0.1, high_from: 0.2, source: "TEST ONLY" }
    const { container } = render(<RiskGauge risk={0.2} cutoffs={other} />)
    expect(gauge(container).value).toHaveAttribute("stroke", "var(--risk-high)")
  })

  it("is grey and says No band without cut-offs or a band", () => {
    const { container } = render(<RiskGauge risk={0.6} cutoffs={null} band={null} />)
    const { meter, value } = gauge(container)
    expect(meter).toHaveAttribute("data-band", "unbanded")
    expect(value).toHaveAttribute("stroke", "var(--risk-none)")
    expect(screen.getByText("No band")).toBeInTheDocument()
  })

  it("uses the API's band when the cut-offs are not known", () => {
    const { container } = render(<RiskGauge risk={0.6} cutoffs={null} band="high" />)
    expect(gauge(container).value).toHaveAttribute("stroke", "var(--risk-high)")
  })
})

describe("RiskGauge", () => {
  it("shows the risk in percent and as the meter's value", () => {
    render(<RiskGauge risk={0.1234} cutoffs={CUTOFFS} label="Clinical model risk" />)
    const meter = screen.getByRole("meter", { name: "Clinical model risk" })
    expect(meter).toHaveAttribute("aria-valuenow", "12.3")
    expect(screen.getByText("12.3%")).toBeInTheDocument()
  })

  it("marks the cut-offs on the track", () => {
    const { container } = render(<RiskGauge risk={0.5} cutoffs={CUTOFFS} />)
    expect(container.querySelectorAll('[data-part="cutoff"]')).toHaveLength(2)
    expect(screen.getByText("25%")).toBeInTheDocument()
    expect(screen.getByText("75%")).toBeInTheDocument()
    expect(container.querySelectorAll('[data-part="track"]')).toHaveLength(3)
  })

  it("sweeps to the value, and not when the user prefers reduced motion", () => {
    const { container } = render(<RiskGauge risk={0.4} cutoffs={CUTOFFS} />)
    const { value } = gauge(container)
    expect(value.style.strokeDashoffset).toBe("60") // 40% of a path length of 100 shown
    expect(value).toHaveClass("animate-gauge-sweep", "motion-reduce:animate-none")
  })

  it("keeps out-of-range values on the dial", () => {
    const { container } = render(<RiskGauge risk={1.5} cutoffs={CUTOFFS} />)
    expect(gauge(container).value.style.strokeDashoffset).toBe("0")
  })
})
