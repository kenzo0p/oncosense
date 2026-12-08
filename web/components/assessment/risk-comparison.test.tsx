import { render, screen } from "@testing-library/react"
import { describe, expect, it } from "vitest"

import { RiskComparison } from "./risk-comparison"

const base = { plcoNote: null, horizonYears: 6, fused: false }

describe("RiskComparison", () => {
  it("shows both risks", () => {
    render(<RiskComparison {...base} clinical={0.031} plco={0.042} />)
    expect(screen.getByText("3.1%")).toBeInTheDocument()
    expect(screen.getByText("4.2%")).toBeInTheDocument()
    expect(screen.queryByRole("note")).not.toBeInTheDocument()
    expect(screen.getByText(/within 2× of each other/)).toBeInTheDocument()
  })

  it.each([
    [0.01, 0.025, "PLCOm2012's estimate is 2.5×"],
    [0.09, 0.03, "The clinical model's estimate is 3.0×"],
  ])("notes a disagreement of more than 2× (%s vs %s)", (clinical, plco, text) => {
    render(<RiskComparison {...base} clinical={clinical} plco={plco} />)
    expect(screen.getByRole("note")).toHaveTextContent(text)
  })

  it("does not note a ratio of exactly 2", () => {
    render(<RiskComparison {...base} clinical={0.02} plco={0.04} />)
    expect(screen.queryByRole("note")).not.toBeInTheDocument()
  })

  it("says why PLCOm2012 has no value", () => {
    render(
      <RiskComparison
        {...base}
        clinical={0.2}
        plco={null}
        plcoNote="PLCOm2012 applies to ever-smokers only."
      />
    )
    expect(screen.getByText("Not available")).toBeInTheDocument()
    expect(screen.getByTestId("plco-note")).toHaveTextContent("ever-smokers only")
  })

  it("uses association wording only", () => {
    const { container } = render(<RiskComparison {...base} fused clinical={0.01} plco={0.5} />)
    expect(container.textContent).not.toMatch(/\bcaus/i)
  })
})
