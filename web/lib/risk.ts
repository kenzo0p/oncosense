/**
 * Risk bands for display. The cut-offs come from the API (`serving.risk_bands`, with
 * their cited source); the dashboard never sets or guesses them. Without cut-offs an
 * assessment has no band and is shown as "No band" with its probability.
 *
 * Colour is never the only signal: every band is shown with its label, an icon of
 * its own shape and the probability.
 */
import type { RiskBand } from "@/lib/api/endpoints"

export type BandKey = RiskBand | "unbanded"

export const BAND_KEYS: readonly BandKey[] = ["low", "intermediate", "high", "unbanded"]

export const BAND_LABEL: Record<BandKey, string> = {
  low: "Low",
  intermediate: "Intermediate",
  high: "High",
  unbanded: "No band",
}

/** CSS colour of a band's marks (chart fills, badge tint): see `app/globals.css`. */
export const BAND_COLOR: Record<BandKey, string> = {
  low: "var(--risk-low)",
  intermediate: "var(--risk-intermediate)",
  high: "var(--risk-high)",
  unbanded: "var(--risk-none)",
}

export function bandKey(band: RiskBand | null | undefined): BandKey {
  return band ?? "unbanded"
}

/**
 * The band of a probability under the API's cut-offs, by the API's own rule
 * (`lungrisk.serving.risk_bands.RiskBands.band`): low below `low_below`, high from
 * `high_from` on, intermediate between. No cut-offs (or no probability): "unbanded".
 */
export function bandOf(
  risk: number | null | undefined,
  cutoffs: { low_below: number; high_from: number } | null | undefined
): BandKey {
  if (!cutoffs || risk === null || risk === undefined || !Number.isFinite(risk)) return "unbanded"
  if (risk < cutoffs.low_below) return "low"
  if (risk >= cutoffs.high_from) return "high"
  return "intermediate"
}

export function bandDescription(
  band: BandKey,
  cutoffs?: { low_below: number; high_from: number } | null
): string {
  if (band === "unbanded" || !cutoffs) {
    return "No risk band: the served configuration sets no cited cut-offs, so only the probability is shown."
  }
  const low = `${(cutoffs.low_below * 100).toFixed(0)}%`
  const high = `${(cutoffs.high_from * 100).toFixed(0)}%`
  if (band === "low") return `Predicted risk below ${low}.`
  if (band === "high") return `Predicted risk of ${high} or more.`
  return `Predicted risk from ${low} to below ${high}.`
}

// The result page notes when the clinical model and PLCOm2012 differ by more than this
// factor. A display rule from the dashboard's specification, not a clinical threshold.
export const DISAGREEMENT_RATIO = 2

/**
 * How many times the larger probability is the smaller (1 or more): `null` when either
 * is missing, `Infinity` when only one of them is 0.
 */
export function riskRatio(
  a: number | null | undefined,
  b: number | null | undefined
): number | null {
  if (a === null || a === undefined || b === null || b === undefined) return null
  if (!Number.isFinite(a) || !Number.isFinite(b)) return null
  const low = Math.min(a, b)
  const high = Math.max(a, b)
  if (high <= 0) return 1
  if (low <= 0) return Infinity
  return high / low
}
