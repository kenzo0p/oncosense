import { describe, expect, it } from "vitest"

import { ariaSort, DEFAULT_SORT, nextSort } from "./patient-sort"

describe("nextSort", () => {
  it("starts text columns A to Z and numeric columns highest first", () => {
    expect(nextSort(DEFAULT_SORT, "code")).toEqual({ sort: "code", order: "asc" })
    expect(nextSort(DEFAULT_SORT, "last_risk")).toEqual({ sort: "last_risk", order: "desc" })
    expect(nextSort(DEFAULT_SORT, "last_assessment").order).toBe("desc")
  })

  it("flips the order of the current column", () => {
    const once = nextSort(DEFAULT_SORT, "age")
    expect(nextSort(once, "age")).toEqual({ sort: "age", order: "asc" })
    expect(nextSort(nextSort(once, "age"), "age")).toEqual(once)
  })

  it("does not change the state it is given", () => {
    const state = { sort: "code", order: "asc" } as const
    nextSort(state, "code")
    expect(state).toEqual({ sort: "code", order: "asc" })
  })
})

describe("ariaSort", () => {
  it("marks only the sorted column", () => {
    expect(ariaSort({ sort: "code", order: "asc" }, "code")).toBe("ascending")
    expect(ariaSort({ sort: "code", order: "desc" }, "code")).toBe("descending")
    expect(ariaSort({ sort: "code", order: "asc" }, "age")).toBe("none")
  })
})
