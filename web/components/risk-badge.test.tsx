import { render, screen } from "@testing-library/react"
import { describe, expect, it } from "vitest"

import { RiskBadge } from "./risk-badge"

describe("RiskBadge", () => {
  it.each([
    ["low", "Low", 0.12, "12.0%"],
    ["intermediate", "Intermediate", 0.4, "40.0%"],
    ["high", "High", 0.913, "91.3%"],
  ] as const)(
    "shows the %s band as a label and a number, not colour alone",
    (band, label, risk, pct) => {
      const { container } = render(<RiskBadge risk={risk} band={band} />)
      const badge = container.firstElementChild as HTMLElement
      expect(badge).toHaveAttribute("data-band", band)
      expect(screen.getByText(label)).toBeInTheDocument()
      expect(screen.getByText(pct)).toBeInTheDocument()
      expect(badge).toHaveTextContent(`${label}, predicted risk ${pct}`)
      expect(badge.querySelector("svg")).not.toBeNull() // a shape per band
    }
  )

  it('says "No band" when the API serves no cut-offs', () => {
    render(<RiskBadge risk={0.3} band={null} />)
    expect(screen.getByText("No band")).toBeInTheDocument()
    expect(screen.getByText("30.0%")).toBeInTheDocument()
  })

  it("leaves the number out when there is no risk", () => {
    const { container } = render(<RiskBadge risk={null} band="low" />)
    expect(container).toHaveTextContent(/^Low$/)
  })

  it("uses a different icon for each band", () => {
    const icons = (["low", "intermediate", "high", null] as const).map((band) => {
      const { container, unmount } = render(<RiskBadge risk={0.5} band={band} />)
      const html = container.querySelector("svg")?.outerHTML ?? ""
      unmount()
      return html
    })
    expect(new Set(icons).size).toBe(4)
  })
})
