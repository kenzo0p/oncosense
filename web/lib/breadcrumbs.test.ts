import { describe, expect, it } from "vitest"

import { crumbsFor } from "./breadcrumbs"

describe("crumbsFor", () => {
  it("names each top-level page", () => {
    expect(crumbsFor("/")).toEqual([{ label: "Dashboard" }])
    expect(crumbsFor("/assessments/new")).toEqual([{ label: "New assessment" }])
    expect(crumbsFor("/patients")).toEqual([{ label: "Patients" }])
    expect(crumbsFor("/model")).toEqual([{ label: "Model performance" }])
    expect(crumbsFor("/ct")).toEqual([{ label: "CT analysis" }])
    expect(crumbsFor("/about")).toEqual([{ label: "About" }])
  })

  it("links detail pages back to their section", () => {
    expect(crumbsFor("/patients/3")).toEqual([
      { label: "Patients", href: "/patients" },
      { label: "Patient #3" },
    ])
    expect(crumbsFor("/assessments/12").at(-1)).toEqual({ label: "Assessment #12" })
    expect(crumbsFor(`/ct/${"a".repeat(32)}`)).toEqual([
      { label: "CT analysis", href: "/ct" },
      { label: "Job aaaaaaaa" },
    ])
  })

  it("copes with no path, trailing slashes and unknown pages", () => {
    expect(crumbsFor(null)).toEqual([{ label: "Dashboard" }])
    expect(crumbsFor("/patients/")).toEqual([{ label: "Patients" }])
    expect(crumbsFor("/what%20ever")).toEqual([{ label: "what ever" }])
  })
})
