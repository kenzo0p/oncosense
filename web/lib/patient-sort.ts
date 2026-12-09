/** Sorting the patients table: which way a column sorts first, and toggling it. */
import type { PatientSort } from "@/lib/api/endpoints"

export type SortOrder = "asc" | "desc"
export interface SortState {
  sort: PatientSort
  order: SortOrder
}

/** The API's default: newest patients first. */
export const DEFAULT_SORT: SortState = { sort: "added", order: "desc" }

/** Text sorts A to Z first; numbers and dates highest or newest first. */
const FIRST_ORDER: Record<PatientSort, SortOrder> = {
  added: "desc",
  code: "asc",
  age: "desc",
  sex: "asc",
  last_assessment: "desc",
  last_risk: "desc",
  risk_band: "desc",
}

/** Clicking a column: its first order if it is a new column, else the other order. */
export function nextSort(current: SortState, column: PatientSort): SortState {
  if (current.sort !== column) return { sort: column, order: FIRST_ORDER[column] }
  return { sort: column, order: current.order === "asc" ? "desc" : "asc" }
}

/** The `aria-sort` value of a column header. */
export function ariaSort(current: SortState, column: PatientSort) {
  if (current.sort !== column) return "none" as const
  return current.order === "asc" ? ("ascending" as const) : ("descending" as const)
}
