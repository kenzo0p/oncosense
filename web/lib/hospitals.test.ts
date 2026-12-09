import { describe, expect, it } from "vitest"

import { findHospital, HOSPITALS, searchHospitals } from "./hospitals"

describe("hospitals", () => {
  it("are all marked as placeholders with unique ids", () => {
    expect(HOSPITALS.every((h) => h.placeholder)).toBe(true)
    expect(new Set(HOSPITALS.map((h) => h.id)).size).toBe(HOSPITALS.length)
  })

  it("are found by id", () => {
    expect(findHospital(HOSPITALS[0].id)).toBe(HOSPITALS[0])
    expect(findHospital("nope")).toBeNull()
    expect(findHospital(null)).toBeNull()
  })

  it("are searched by name or location, case ignored", () => {
    expect(searchHospitals("")).toHaveLength(HOSPITALS.length)
    expect(searchHospitals("  cancer ").map((h) => h.id)).toEqual(["demo-cancer-centre"])
    expect(searchHospitals("PLACEHOLDER")).toHaveLength(HOSPITALS.length)
    expect(searchHospitals("zzz")).toEqual([])
  })

  it("does not change the list it searches", () => {
    const list = [...HOSPITALS]
    searchHospitals("demo", list)
    expect(list).toEqual([...HOSPITALS])
  })
})
